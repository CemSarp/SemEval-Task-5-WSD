"""Abuse protection for the public demo: per-IP token buckets, temporary bans and a body-size cap.

State lives in memory of the single server process.
# ponytail: in-memory state, move to Redis if the app ever runs more than one worker or replica.
"""

import math
import threading
import time

from fastapi import HTTPException

# kind -> (bucket capacity, refill per second)
LIMITS = {
    "api": (90, 1.5),      # any /api/ request: bursts of 90, then 90 per minute
    "model": (160, 1.0),   # model forward passes: one rating is 2-4 passes, an explained one up to 68
}
STRIKES, STRIKE_WINDOW = 40, 600   # this many rejected requests within 10 minutes ...
BAN_SECONDS = 3600                 # ... bans the IP for an hour
MAX_BODY = 20_000                  # bytes; the largest valid request is about 7 kB
MAX_TRACKED = 20_000               # prune idle entries beyond this many buckets


class Guard:
    def __init__(self, behind_proxy=False, clock=time.monotonic):
        self.behind_proxy, self.clock = behind_proxy, clock
        self.lock = threading.Lock()
        self.buckets, self.strikes, self.banned = {}, {}, {}

    def client_ip(self, request):
        if self.behind_proxy:
            # The proxy appends the address it saw, so the last hop is the only one a client cannot forge.
            hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
            if hops:
                return hops[-1]
        return request.client.host if request.client else "unknown"

    def check(self, ip, kind, cost=1):
        """Return None if allowed, else (status, message, retry_after_seconds)."""
        now = self.clock()
        with self.lock:
            until = self.banned.get(ip, 0)
            if until > now:
                return 403, "Too many requests from your address; it is blocked for a while.", math.ceil(until - now)
            capacity, rate = LIMITS[kind]
            tokens, last = self.buckets.get((ip, kind), (capacity, now))
            tokens = min(capacity, tokens + (now - last) * rate)
            if tokens >= cost:
                self.buckets[(ip, kind)] = (tokens - cost, now)
                self._prune(now)
                return None
            self.buckets[(ip, kind)] = (tokens, now)
            count, start = self.strikes.get(ip, (0, now))
            if now - start > STRIKE_WINDOW:
                count, start = 0, now
            self.strikes[ip] = (count + 1, start)
            if count + 1 >= STRIKES:
                self.banned[ip] = now + BAN_SECONDS
                return 403, "Too many requests from your address; it is blocked for an hour.", BAN_SECONDS
            wait = math.ceil((cost - tokens) / rate)
            return 429, f"Slow down a little: try again in {wait} s.", wait

    def charge(self, request, kind, cost=1):
        """Raise the matching HTTP error if this request is over the limit."""
        denied = self.check(self.client_ip(request), kind, cost)
        if denied:
            status, message, wait = denied
            raise HTTPException(status, message, headers={"Retry-After": str(wait)})

    def _prune(self, now):
        if len(self.buckets) > MAX_TRACKED:
            idle = [key for key, (_, last) in self.buckets.items() if now - last > 600]
            for key in idle:
                del self.buckets[key]
            self.banned = {ip: until for ip, until in self.banned.items() if until > now}
            self.strikes = {ip: v for ip, v in self.strikes.items() if now - v[1] <= STRIKE_WINDOW}


if __name__ == "__main__":  # self-check: python -m app.guard
    t = [0.0]
    g = Guard(clock=lambda: t[0])
    assert all(g.check("a", "model", 68) is None for _ in range(2))      # two explained ratings in a burst
    assert g.check("a", "model", 68)[0] == 429                            # the third is rate limited
    assert g.check("b", "model", 68) is None                              # other clients are unaffected
    t[0] += 60
    assert g.check("a", "model", 68) is None                              # refilled after a minute
    for _ in range(STRIKES):
        g.check("c", "model", 999)                                       # a flood of rejected requests ...
    assert g.check("c", "api")[0] == 403                                  # ... gets the IP banned
    t[0] += BAN_SECONDS + 1
    assert g.check("c", "api") is None                                    # the ban expires
    print("guard ok")
