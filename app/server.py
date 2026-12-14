"""FastAPI backend for the local demo: live scoring, dataset explorer and experiment results."""

import json
import re
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.guard import MAX_BODY, Guard
from app.model import build_inputs

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"
AMBISTORY_URL = "https://raw.githubusercontent.com/Janosch-Gehring/ambistory/main/{split}.json"
SPLITS = ("dev", "test")
# Held-out predictions shipped with the repo: dev from the selection runs (trained on train only),
# test from the locked train+dev refit (the one-shot test evaluation).
SAVED_PREDICTIONS = {
    "dev": (ROOT / "artifacts_ablation" / "dev_predictions.jsonl", "QuadPool + SemCor, mean of 3 seeds trained on train only"),
    "test": (ROOT / "artifacts" / "final_test_predictions.jsonl", "locked train+dev refit, scored once"),
}
LEADERBOARD = [  # Gehring et al. (2026), Table 2 — official test set: (team, Spearman, Acc@SD, published average, type)
    ("SRCB", 0.856, 0.933, 0.895, "LLM"), ("UAlberta", 0.840, 0.925, 0.882, "LLM + encoder"),
    ("Team p1", 0.838, 0.924, 0.881, "LLM"), ("COGNAC", 0.835, 0.884, 0.859, "LLM"),
    ("Sabanci_group4", 0.805, 0.900, 0.853, "LLM"), ("CiNet_Handai_Kyodai", 0.792, 0.901, 0.847, "LLM + encoder"),
    ("ChulaNLP", 0.719, 0.829, 0.774, "LLM"), ("JCT 2026", 0.712, 0.820, 0.766, "LLM + encoder"),
    ("NCL-UoR", 0.731, 0.794, 0.762, "LLM"), ("SwanNLP", 0.723, 0.797, 0.760, "LLM"),
    ("CUCLASIC", 0.727, 0.768, 0.747, "LLM"), ("ConText", 0.698, 0.776, 0.736, "encoder"),
    ("Guys_LLM", 0.679, 0.788, 0.734, "encoder"), ("SU NLP 29", 0.682, 0.784, 0.733, "encoder"),
]


# ---------------------------------------------------------------- data
def ensure_split(split):
    path = DATA_DIR / f"{split}.json"
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".json.part")
        urllib.request.urlretrieve(AMBISTORY_URL.format(split=split), partial)
        partial.replace(path)
    return path


def load_split(split):
    """Same row order and grouping keys as the notebook's prepare_ambistory()."""
    with open(ensure_split(split), encoding="utf-8") as file:
        raw = json.load(file)
    df = pd.DataFrame([{**sample, "id": key} for key, sample in raw.items()])
    for column in ("precontext", "sentence", "ending", "example_sentence"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    df["story"] = (df["precontext"] + " " + df["sentence"] + " " + df["ending"]).str.strip()
    df["setup_id"] = pd.factorize(df["precontext"] + "||" + df["homonym"])[0]
    df["story_id"] = pd.factorize(df["story"])[0]
    path, _ = SAVED_PREDICTIONS[split]
    if path.exists():
        with open(path, encoding="utf-8") as file:
            saved = {row["id"]: row["prediction"] for row in map(json.loads, file)}
        df["saved"] = df["id"].map(saved)
    else:
        df["saved"] = np.nan
    df["band"] = np.maximum(df["stdev"], 1.0)
    df["hit"] = (df["saved"] - df["average"]).abs() < df["band"]
    return df


def split_sentences(text):
    # ponytail: punctuation split; fine for AmbiStory's short plain sentences, use a real tokenizer if abbreviations matter
    return [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]


def split_metrics(df):
    """Official metrics of the saved predictions on a set of rows (Spearman via ranked Pearson, Acc@SD)."""
    rho = float(df["saved"].rank().corr(df["average"].rank()))
    acc = float(df["hit"].mean())
    return {"n": len(df), "spearman": rho, "acc_sd": acc, "official_average": (rho + acc) / 2,
            "mae": float((df["saved"] - df["average"]).abs().mean())}


def read_csv(path):
    return pd.read_csv(path).replace({np.nan: None}).to_dict(orient="records") if path.exists() else []


# ---------------------------------------------------------------- model lifecycle
class ModelHolder:
    def __init__(self, weights, device, enabled):
        self.weights, self.device, self.enabled = Path(weights), device, enabled
        self.model, self.error, self.stage = None, None, "not started"
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(8)  # requests allowed to wait for the model; more get a 503

    def start(self, wait=False):
        if not self.enabled:
            self.stage = "disabled (--no-model)"
            return
        if not self.weights.exists():
            self.error = f"Weights not found at {self.weights}. See README → Model weights."
            self.stage = "missing weights"
            return
        if wait:
            self._load()
        else:
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from app.model import PlausibilityModel

            self.model = PlausibilityModel(self.weights, self.device, progress=self._progress)
        except Exception as exc:  # surfaced to the UI through /api/status
            self.error, self.stage = f"{type(exc).__name__}: {exc}", "failed"

    def _progress(self, message):
        self.stage = message

    def require(self):
        if self.model is None:
            raise HTTPException(503, self.error or f"Model is still loading: {self.stage}")
        return self.model

    def score(self, narratives, senses):
        model = self.require()
        if not self.slots.acquire(blocking=False):
            raise HTTPException(503, "The model is busy right now; try again in a few seconds.", headers={"Retry-After": "5"})
        try:
            with self.lock:  # one forward pass at a time keeps memory predictable on laptops
                return model.score(narratives, senses)
        finally:
            self.slots.release()


# ---------------------------------------------------------------- API schemas
class SenseIn(BaseModel):
    meaning: str = Field(min_length=1, max_length=600)
    example: str = Field(default="", max_length=600)


class PredictIn(BaseModel):
    precontext: str = Field(default="", max_length=2000)
    sentence: str = Field(min_length=1, max_length=600)
    ending: str = Field(default="", max_length=1000)
    homonym: str = Field(min_length=1, max_length=60)
    senses: list[SenseIn] = Field(min_length=1, max_length=4)
    explain: bool = False


class ScoreSetupIn(BaseModel):
    split: str
    setup_id: int


# ---------------------------------------------------------------- app
def create_app(weights, device="auto", load_model=True, behind_proxy=False, wait_for_model=False):
    holder = ModelHolder(weights, device, load_model)
    guard = Guard(behind_proxy)
    frames = {split: load_split(split) for split in SPLITS}
    app = FastAPI(title="AmbiStory plausibility demo", docs_url="/api/docs", redoc_url=None)

    @app.middleware("http")
    async def no_stale_assets(request, call_next):
        if request.url.path.startswith("/api/"):
            if int(request.headers.get("content-length") or 0) > MAX_BODY:
                return JSONResponse({"detail": "Request too large."}, status_code=413)
            denied = guard.check(guard.client_ip(request), "api")
            if denied:
                status, message, wait = denied
                return JSONResponse({"detail": message}, status_code=status, headers={"Retry-After": str(wait)})
        # The page is tiny; always revalidating keeps it in sync after a git pull.
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.on_event("startup")
    def _start_model():
        holder.start(wait=wait_for_model)

    def frame(split):
        if split not in frames:
            raise HTTPException(404, f"unknown split {split!r}")
        return frames[split]

    @app.get("/api/status")
    def status():
        return {
            "ready": holder.model is not None,
            "stage": holder.stage,
            "error": holder.error,
            "weights": str(holder.weights.relative_to(ROOT)) if holder.weights.is_relative_to(ROOT) else str(holder.weights),
            "device": holder.model.meta["device"] if holder.model else None,
        }

    @app.get("/api/whoami", include_in_schema=False)
    def whoami(request: Request):
        return {"client": guard.client_ip(request)}  # the address the rate limiter sees (lets us check the proxy setup)

    @app.get("/api/meta")
    def meta():
        return {
            split: {
                "rows": len(df), "setups": int(df["setup_id"].nunique()),
                "has_saved": bool(df["saved"].notna().any()), "saved_source": SAVED_PREDICTIONS[split][1],
            }
            for split, df in frames.items()
        }

    @app.get("/api/setups")
    def setups(split: str = "test", q: str = ""):
        df = frame(split)
        if q.strip():
            needle = q.strip().lower()
            mask = df["homonym"].str.lower().str.contains(needle, regex=False) | df["judged_meaning"].str.lower().str.contains(needle, regex=False)
            df = df[df["setup_id"].isin(df.loc[mask, "setup_id"])]
        out = []
        for setup_id, group in df.groupby("setup_id", sort=True):
            error = (group["saved"] - group["average"]).abs()
            out.append({
                "setup_id": int(setup_id),
                "homonym": group["homonym"].iloc[0],
                "sentence": group["sentence"].iloc[0],
                "senses": list(dict.fromkeys(group["judged_meaning"])),
                "hits": int(group["hit"].sum()) if group["saved"].notna().all() else None,
                "mae": float(error.mean()) if group["saved"].notna().all() else None,
            })
        return out

    @app.get("/api/setup")
    def setup(split: str, setup_id: int):
        df = frame(split)
        group = df[df["setup_id"] == setup_id]
        if group.empty:
            raise HTTPException(404, "setup not found")
        stories = []
        for story_id, story in group.groupby("story_id", sort=False):
            stories.append({
                "story_id": int(story_id),
                "ending": story["ending"].iloc[0],
                "rows": [
                    {
                        "id": row.id, "meaning": row.judged_meaning, "example": row.example_sentence,
                        "average": float(row.average), "stdev": float(row.stdev), "band": float(row.band),
                        "choices": [int(c) for c in row.choices],
                        "saved": None if pd.isna(row.saved) else float(row.saved),
                        "hit": None if pd.isna(row.saved) else bool(row.hit),
                    }
                    for row in story.itertuples()
                ],
            })
        stories.sort(key=lambda s: (s["ending"] == "", s["story_id"]))  # ended stories first, open-ended last
        first = group.iloc[0]
        return {"split": split, "setup_id": setup_id, "homonym": first["homonym"], "precontext": first["precontext"],
                "sentence": first["sentence"], "stories": stories}

    @app.post("/api/score_setup")
    def score_setup(body: ScoreSetupIn, request: Request):
        df = frame(body.split)
        group = df[df["setup_id"] == body.setup_id]
        if group.empty:
            raise HTTPException(404, "setup not found")
        guard.charge(request, "model", len(group))
        built = [build_inputs(r.precontext, r.sentence, r.ending, r.homonym, r.judged_meaning, r.example_sentence) for r in group.itertuples()]
        scores = holder.score([n for n, _, _ in built], [s for _, s, _ in built])
        return {"rows": [{"id": row_id, "live": float(score)} for row_id, score in zip(group["id"], scores)]}

    @app.post("/api/predict")
    def predict(body: PredictIn, request: Request):
        n_parts = min(16, len(split_sentences(body.precontext)) + len(split_sentences(body.ending))) if body.explain else 0
        guard.charge(request, "model", len(body.senses) * (1 + n_parts))
        built = [build_inputs(body.precontext, body.sentence, body.ending, body.homonym, s.meaning, s.example) for s in body.senses]
        model = holder.require()
        scores = holder.score([n for n, _, _ in built], [s for _, s, _ in built])
        out = {
            "marker": built[0][2],
            "narrative": built[0][0],
            "results": [
                {"sense": sense, "score": float(score), "tokens": model.token_count(narrative, sense)}
                for (narrative, sense, _), score in zip(built, scores)
            ],
        }
        if body.explain:
            out["explanation"] = explain(body, scores)
        return out

    def explain(body, base):
        """Leave-one-sentence-out: effect = score with the sentence minus score without it, per sense."""
        parts = [("context", t) for t in split_sentences(body.precontext)] + [("ending", t) for t in split_sentences(body.ending)]
        parts = parts[:16]  # bounds the cost: at most 16 x 4 extra forward passes
        built = []
        for i in range(len(parts)):
            pre = " ".join(t for j, (k, t) in enumerate(parts) if k == "context" and j != i)
            end = " ".join(t for j, (k, t) in enumerate(parts) if k == "ending" and j != i)
            built += [build_inputs(pre, body.sentence, end, body.homonym, s.meaning, s.example) for s in body.senses]
        if not built:
            return []
        without = holder.score([n for n, _, _ in built], [s for _, s, _ in built]).reshape(len(parts), len(body.senses))
        return [{"part": kind, "text": text, "effect": [float(b - w) for b, w in zip(base, row)]}
                for (kind, text), row in zip(parts, without)]

    @app.get("/api/summary")
    def summary(split: str = "test"):
        """Whole-split view of the saved predictions: metrics, story-type breakdown, gold bins and every row."""
        df = frame(split)
        df = df[df["saved"].notna()]
        if df.empty:
            return {"metrics": None, "by_type": {}, "bins": [], "rows": []}
        df = df.assign(open=df["ending"] == "", gold_bin=df["average"].round().clip(1, 5).astype(int))
        bins = [{"gold": int(g), "n": len(d), "mean_pred": float(d["saved"].mean()), "mean_gold": float(d["average"].mean()),
                 "acc_sd": float(d["hit"].mean())} for g, d in df.groupby("gold_bin")]
        return {
            "metrics": split_metrics(df),
            "by_type": {"ended": split_metrics(df[~df["open"]]), "open-ended": split_metrics(df[df["open"]])},
            "bins": bins,
            "rows": [[r.id, int(r.setup_id), r.homonym, round(float(r.average), 3), round(float(r.stdev), 3), round(float(r.saved), 3), bool(r.hit), bool(r.open)]
                     for r in df.itertuples()],
        }

    @app.get("/api/example")
    def example(split: str = "test", seed: int | None = None):
        df = frame(split)
        rng = np.random.default_rng(seed)
        story_id = int(rng.choice(df["story_id"].unique()))
        story = df[df["story_id"] == story_id]
        first = story.iloc[0]
        return {
            "split": split, "setup_id": int(first["setup_id"]),
            "precontext": first["precontext"], "sentence": first["sentence"], "ending": first["ending"], "homonym": first["homonym"],
            "senses": [{"meaning": r.judged_meaning, "example": r.example_sentence, "average": float(r.average), "stdev": float(r.stdev)}
                       for r in story.itertuples()],
        }

    @app.get("/api/results")
    def results():
        tables_path = ROOT / "report" / "figures" / "tables.json"
        selection = ROOT / "artifacts" / "selection.json"
        return {
            "arms": read_csv(ROOT / "artifacts_ablation" / "comparison_arms.csv"),
            "runs": read_csv(ROOT / "artifacts_ablation" / "comparison_runs.csv"),
            "contrasts": read_csv(ROOT / "artifacts_ablation" / "comparison_contrasts.csv"),
            "history": read_csv(ROOT / "artifacts_ablation" / "comparison_history.csv"),
            "test": (read_csv(ROOT / "artifacts" / "final_test_results.csv") or [None])[0],
            "selection": json.loads(selection.read_text()) if selection.exists() else None,
            "tables": json.loads(tables_path.read_text()) if tables_path.exists() else None,
            "leaderboard": [
                {"team": team, "spearman": rho, "acc_sd": acc, "official_average": avg, "kind": kind}
                for team, rho, acc, avg, kind in LEADERBOARD
            ],
            "reference": {"human": 0.864, "gpt4o_zero_shot": 0.756},
        }

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    return app
