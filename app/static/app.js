"use strict";

// ---------------------------------------------------------------- helpers
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const SVG_NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  children.flat().forEach((child) => child && node.append(child));
  return node;
}

// "server": the Python app (python -m app) answers /api/...; "browser": static hosting, local.js answers instead.
let MODE = "server";
async function detectMode() {
  try {
    const r = await fetch("/api/status");
    if (r.ok && (r.headers.get("content-type") || "").includes("json")) return "server";
  } catch { /* no server */ }
  return "browser";
}

async function api(path, body) {
  if (MODE === "browser") return localApi(path, body);
  const response = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join("; ") : data.detail;
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return data;
}

const fmt = (value, digits = 3) => (value === null || value === undefined || Number.isNaN(value) ? "–" : Number(value).toFixed(digits));
const signed = (value, digits = 3) => (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(digits);
const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function highlight(text, word) {
  if (!word) return [text];
  const pattern = new RegExp(`\\b(${escapeRegExp(word)})\\b`, "gi");
  const out = [];
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    out.push(text.slice(last, match.index), el("mark", { class: "hom", text: match[0] }));
    last = match.index + match[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function markerText(text) {
  return text.split(/(\[PRE\]|\[HOM\]|\[END\])/g).filter(Boolean).map((part) => {
    const m = part.match(/^\[(PRE|HOM|END)\]$/);
    return m ? el("span", { class: `tok tok-${m[1]}`, text: part }) : document.createTextNode(part);
  });
}

// ---------------------------------------------------------------- tooltip
const tooltip = $("#tooltip");
function showTip(event, lines) {
  tooltip.replaceChildren(...lines.map((line, i) => (i ? el("div", {}, line) : el("div", {}, el("b", { text: line })))));
  tooltip.hidden = false;
  const pad = 14;
  const { innerWidth, innerHeight } = window;
  const rect = tooltip.getBoundingClientRect();
  let x = event.clientX + pad, y = event.clientY + pad;
  if (x + rect.width > innerWidth - 8) x = event.clientX - rect.width - pad;
  if (y + rect.height > innerHeight - 8) y = event.clientY - rect.height - pad;
  tooltip.style.left = `${Math.max(8, x)}px`;
  tooltip.style.top = `${Math.max(8, y)}px`;
}
const hideTip = () => { tooltip.hidden = true; };
window.addEventListener("scroll", hideTip, { passive: true });
function hoverable(node, lines) {
  node.addEventListener("mousemove", (e) => showTip(e, typeof lines === "function" ? lines(e) : lines));
  node.addEventListener("mouseleave", hideTip);
  return node;
}

// ---------------------------------------------------------------- small tools
let toastTimer = null;
function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.remove("show"), 2400);
}
async function copyText(text, done) {
  try { await navigator.clipboard.writeText(text); toast(done); } catch { prompt("Copy this link", text); }
}
const encodeStory = (form) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(
  [form.homonym, form.precontext, form.sentence, form.ending, form.senses.map((s) => [s.meaning, s.example])]))))
  .replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
function decodeStory(code) {
  const b64 = code.replace(/-/g, "+").replace(/_/g, "/");
  const [homonym, precontext, sentence, ending, senses] = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))));
  return { homonym, precontext, sentence, ending, senses: senses.map(([meaning, example]) => ({ meaning, example })) };
}
const storyLink = (form) => `${location.origin}${location.pathname}#try=${encodeStory(form)}`;

function downloadFile(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const csvCell = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));

const HISTORY_KEY = "sense-lab-history-v1";
function readHistory() { try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; } }
function saveHistory(form, scores) {
  const key = encodeStory(form);
  const items = [{ key, word: form.homonym, sentence: form.sentence, scores, at: Date.now() }, ...readHistory().filter((h) => h.key !== key)].slice(0, 8);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); } catch { /* storage full or blocked */ }
  renderHistory();
}
function renderHistory() {
  const items = readHistory();
  $("#history-card").hidden = !items.length;
  $("#history").replaceChildren(...items.map((h) => el("li", {}, el("button", {
    type: "button", onclick: () => { loadShared(h.key); window.scrollTo({ top: 0, behavior: "smooth" }); },
  }, el("span", {}, el("span", { class: "h-word", text: h.word }), el("span", { class: "h-text", text: h.sentence })),
    el("span", { class: "h-meta", text: h.scores.map((v, i) => `${"ABCD"[i]} ${v.toFixed(1)}`).join("  ") })))));
}
$("#btn-history-clear").addEventListener("click", () => { localStorage.removeItem(HISTORY_KEY); renderHistory(); });

// ---------------------------------------------------------------- 1–5 scale
const pos = (v) => `${((Math.min(5, Math.max(1, v)) - 1) / 4) * 100}%`;
function scale({ gold, band, pred, live, color }) {
  const box = el("div", { class: "scale" }, el("div", { class: "scale-track" }));
  if (gold !== undefined && gold !== null) {
    const lo = Math.max(1, gold - band), hi = Math.min(5, gold + band);
    box.append(el("div", { class: "scale-band", style: `left:${pos(lo)};width:calc(${pos(hi)} - ${pos(lo)})` }));
    box.append(el("div", { class: "scale-gold", style: `left:${pos(gold)}` }));
  }
  if (pred !== undefined && pred !== null) box.append(el("div", { class: "scale-pred", style: `left:${pos(pred)}${color ? `;background:${color}` : ""}` }));
  if (live !== undefined && live !== null) box.append(el("div", { class: "scale-live", style: `left:${pos(live)}` }));
  box.append(el("div", { class: "scale-ticks" }, [1, 2, 3, 4, 5].map((t) => el("span", { text: t }))));
  return box;
}

// ---------------------------------------------------------------- status
let modelReady = false;
async function pollStatus() {
  const box = $("#status");
  try {
    const s = await api("/api/status");
    modelReady = s.ready;
    if (modelReady && pendingSubmit) { pendingSubmit = false; setTimeout(() => $("#try-form").requestSubmit(), 0); }
    if (s.browser) {
      renderModelPanel(s);
      const idle = !s.ready && !s.loading && !s.error;
      box.className = `status ${s.ready ? "ready" : s.error ? "error" : idle ? "" : "loading"}`;
      $(".status-text", box).textContent = s.ready ? `Model ready in your browser · ${s.device}` : s.error ? "Model failed to load"
        : idle ? (s.cached ? "Model downloaded · not started" : "Model not downloaded") : s.stage;
      if (s.loading) setTimeout(pollStatus, 400);
      updateRateButton();
      return;
    }
    box.className = `status ${s.ready ? "ready" : s.error ? "error" : "loading"}`;
    $(".status-text", box).textContent = s.ready ? `Model ready · ${s.device}` : s.error ? s.error : `Loading model: ${s.stage}`;
    box.title = s.weights;
    if (!s.ready && !s.error) setTimeout(pollStatus, 1500);
  } catch {
    box.className = "status error";
    $(".status-text", box).textContent = "Server not reachable";
    setTimeout(pollStatus, 4000);
  }
  updateRateButton();
}

// ---------------------------------------------------------------- tabs
const TABS = ["try", "explore", "results", "guide"];
function showTab(name, anchor = null) {
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  $$(".panel").forEach((panel) => { panel.hidden = panel.id !== `tab-${name}`; });
  if (name === "explore" && !exploreLoaded) loadSetups();
  if (name === "results" && !resultsLoaded) loadResults();
  if (anchor) document.getElementById(anchor)?.scrollIntoView({ behavior: "smooth" });
  else window.scrollTo({ top: 0 });
}
function route() {
  const hash = decodeURIComponent(location.hash.slice(1));
  if (hash.startsWith("try=")) { showTab("try"); loadShared(hash.slice(4)); return; }
  const deep = hash.match(/^explore\/(dev|test)\/(\d+)$/);
  if (deep) { showTab("explore"); openDeepSetup(deep[1], Number(deep[2])); return; }
  if (TABS.includes(hash)) showTab(hash);
  else if (hash.startsWith("g-")) showTab("guide", hash); // in-page links of the guide
  else showTab("try");
}
$$(".tab").forEach((tab) => tab.addEventListener("click", () => { location.hash = tab.dataset.tab; }));
window.addEventListener("hashchange", route);

// Plain-words reading of a 1-5 score, matching the annotation scale.
const scoreWord = (v) => (v < 1.75 ? "does not fit" : v < 2.5 ? "unlikely" : v < 3.5 ? "possible" : v < 4.25 ? "likely" : "clearly meant");
const SENSE_COLORS = ["--series-1", "--series-2", "--series-3", "--ink-2"];

// ================================================================= TRY
const senseBox = $("#senses");
let exampleGold = null; // gold ratings when the form holds an unmodified dataset story

function addSense(meaning = "", example = "") {
  const index = senseBox.children.length;
  if (index >= 4) return;
  const letter = "ABCD"[index];
  const card = el("div", { class: "sense" },
    el("div", { class: "sense-title" },
      el("span", {}, el("span", { class: "tag", text: letter }), "Meaning"),
      index >= 1 ? el("button", { type: "button", class: "btn link", text: "remove", onclick: () => { card.remove(); relabelSenses(); invalidateGold(); } }) : null),
    el("label", { class: "field" }, el("span", { class: "label", text: "Definition" }),
      el("input", { class: "s-meaning", required: true, maxlength: 600, value: meaning, placeholder: "the inherent capacity for coming into being", oninput: invalidateGold })),
    el("label", { class: "field" }, el("span", { class: "label" }, "Example sentence ", el("em", { text: "(optional)" })),
      el("input", { class: "s-example", maxlength: 600, value: example, placeholder: "The project has great potential for success.", oninput: invalidateGold })),
  );
  senseBox.append(card);
  $("#btn-add-sense").hidden = senseBox.children.length >= 4;
}
function relabelSenses() {
  $$(".sense", senseBox).forEach((card, i) => { $(".tag", card).textContent = "ABCD"[i]; });
  $("#btn-add-sense").hidden = senseBox.children.length >= 4;
}
function invalidateGold() { exampleGold = null; }

function setForm({ homonym = "", precontext = "", sentence = "", ending = "", senses = [] }) {
  $("#f-homonym").value = homonym;
  $("#f-precontext").value = precontext;
  $("#f-sentence").value = sentence;
  $("#f-ending").value = ending;
  senseBox.replaceChildren();
  (senses.length ? senses : [{}, {}]).forEach((s) => addSense(s.meaning || "", s.example || ""));
  checkMarker();
}

function checkMarker() {
  const hint = $("#marker-hint");
  const word = $("#f-homonym").value.trim(), sentence = $("#f-sentence").value;
  if (!word || !sentence) { hint.textContent = ""; hint.className = "hint"; return; }
  const found = new RegExp(`\\b${escapeRegExp(word)}\\b`, "i").test(sentence);
  hint.className = `hint ${found ? "ok" : "warn"}`;
  hint.textContent = found ? `“${word}” found: it will be wrapped in [HOM] markers.`
    : `“${word}” is not in the sentence; the closest word will be marked instead (or none).`;
}
["#f-homonym", "#f-sentence"].forEach((id) => $(id).addEventListener("input", () => { checkMarker(); invalidateGold(); }));
["#f-precontext", "#f-ending"].forEach((id) => $(id).addEventListener("input", invalidateGold));

let pendingSubmit = false;
function loadShared(code) {
  try {
    const form = decodeStory(code);
    exampleGold = null;
    setForm(form);
    presetNote = "A shared story. Edit anything and rate again.";
    if (modelReady) $("#try-form").requestSubmit(); else pendingSubmit = true;
  } catch {
    toast("This link could not be read");
  }
}

function updateRateButton() {
  const button = $("#btn-rate");
  button.disabled = !modelReady;
  $("#rate-hint").textContent = modelReady ? "" : MODE === "browser" ? "Load the model first (box above)." : "Waiting for the model to load…";
}

// ---------------------------------------------------------------- in-browser model panel (static hosting only)
function renderModelPanel(s) {
  const panel = $("#model-panel");
  panel.hidden = false;
  const gpu = "gpu" in navigator;
  if (s.ready) {
    panel.className = "card model-panel ready";
    panel.replaceChildren(el("p", {}, el("b", { text: "The model runs in your browser" }),
      ` on ${s.device}. Nothing you type leaves this page.`,
      s.device.startsWith("CPU") ? " The CPU is slower: one rating takes a few seconds, the sentence explanation up to a minute." : ""),
      s.cached ? el("button", { type: "button", class: "btn ghost small", title: "Delete the stored copy; it stays loaded until you close the page",
        onclick: async () => { await removeStoredModel(); toast(`Removed the stored model (${s.size_mb} MB)`); pollStatus(); } }, `Stored on this device · ${s.size_mb} MB · remove`) : null);
    return;
  }
  const bar = s.loading ? el("div", { class: "progress" }, el("span", { style: `width:${Math.round((s.progress || 0) * 100)}%` })) : null;
  panel.className = "card model-panel";
  panel.replaceChildren(
    el("div", { class: "mp-text" },
      el("b", { text: "Try the model in your browser" }),
      el("p", {}, s.cached ? "The model is already saved in this browser, so starting it takes a few seconds. "
        : `This site has no server: the model (${s.size_mb} MB, 4-bit) is downloaded once from Hugging Face and runs on your own device. `,
        s.cached ? "" : "Your browser keeps it for the next visit. Browsing the data and results works without it."),
      el("p", { class: "caption", text: gpu ? "Your browser supports WebGPU, so the model will run on your GPU (fast)."
        : "No WebGPU in this browser: the model will run on the CPU (slower). Chrome, Edge or a recent Safari use the GPU." }),
      s.error ? el("p", { class: "error-box", text: s.error }) : null),
    s.loading ? el("div", { class: "mp-progress" }, bar, el("span", { class: "caption", text: s.stage }))
      : el("button", { type: "button", class: "btn primary", onclick: startBrowserModel }, s.cached ? "Start the model" : `Download the model (${s.size_mb} MB)`));
}

function startBrowserModel() {
  loadModel().then(() => { if (!gpuLike()) $("#f-explain").checked = false; }).catch(() => {}).finally(pollStatus);
  setTimeout(pollStatus, 50);
}
const gpuLike = () => (local.backend || "").startsWith("WebGPU");

const PRESETS = [
  {
    label: "bank", note: "The ending confirms the river meaning.",
    homonym: "bank",
    precontext: "Maya packed a picnic and her fishing rod. She walked along the quiet trail for an hour until she heard water.",
    sentence: "She finally sat down on the bank.",
    ending: "Dragonflies hovered over the reeds while she cast her line into the current.",
    senses: [
      { meaning: "sloping land beside a body of water", example: "They pulled the canoe up on the bank." },
      { meaning: "a financial institution that accepts deposits and lends money", example: "He cashed a cheque at the bank." },
    ],
    alternatives: ["She opened an account, signed the forms and left with a new debit card.", ""],
  },
  {
    label: "pitch", note: "No ending, so both meanings stay possible. Scroll down and compare the two endings.",
    homonym: "pitch",
    precontext: "Daniel had practised for this day all winter. He arrived early and stretched his arm. Everyone was watching him closely.",
    sentence: "Everyone waited for his pitch.",
    ending: "",
    senses: [
      { meaning: "the act of throwing a baseball to the batter", example: "The first pitch was a fastball." },
      { meaning: "a persuasive talk meant to sell an idea or product", example: "She gave a sales pitch to the investors." },
    ],
    alternatives: ["He wound up, and the ball smacked into the catcher's glove.", "He clicked to the first slide and explained why his app would make them money."],
  },
  {
    label: "tips", note: "A restaurant story, but the ending shows that advice was meant. Compare it with an ending about money.",
    homonym: "tips",
    precontext: "Lena had worked at the diner for ten years. A new waiter, Sam, kept mixing up orders on his first day. During the quiet hour after lunch, Lena sat down with him.",
    sentence: "She shared some valued tips with the waiter.",
    ending: "By dinner, Sam was writing every order down and carrying three plates at once.",
    senses: [
      { meaning: "useful pieces of practical advice", example: "Here are some tips for saving money." },
      { meaning: "money given to a server for good service", example: "He left a generous tip on the table." },
    ],
    alternatives: ["She slid the coins from the jar across the table and told him he had earned them.", ""],
  },
];
let presetNote = null;
$("#presets").append(...PRESETS.map((preset) => el("button", {
  type: "button", class: "chip-btn", title: preset.note,
  onclick: () => {
    exampleGold = null;
    setForm(preset);
    presetNote = preset.note;
    $("#alt-1").value = preset.alternatives[0] || "";
    $("#alt-2").value = preset.alternatives[1] || "";
    if (modelReady) $("#try-form").requestSubmit();
  },
}, preset.label)));

$("#btn-add-sense").addEventListener("click", () => addSense());
$("#btn-clear").addEventListener("click", () => { exampleGold = null; presetNote = null; setForm({}); $("#alt-1").value = ""; $("#alt-2").value = ""; });
$("#btn-example").addEventListener("click", async () => {
  try {
    const ex = await api("/api/example?split=test");
    setForm(ex);
    presetNote = null;
    exampleGold = ex.senses.map((s) => ({ average: s.average, stdev: s.stdev }));
    $("#alt-1").value = ""; $("#alt-2").value = "";
  } catch (error) {
    $("#try-output").replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
});

function readForm() {
  return {
    homonym: $("#f-homonym").value.trim(),
    precontext: $("#f-precontext").value.trim(),
    sentence: $("#f-sentence").value.trim(),
    ending: $("#f-ending").value.trim(),
    senses: $$(".sense", senseBox).map((card) => ({ meaning: $(".s-meaning", card).value.trim(), example: $(".s-example", card).value.trim() }))
      .filter((s) => s.meaning),
  };
}

$("#try-form").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); if (modelReady) $("#try-form").requestSubmit(); }
});

$("#try-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = readForm();
  body.explain = $("#f-explain").checked;
  const out = $("#try-output");
  if (!body.senses.length) { out.replaceChildren(el("div", { class: "error-box", text: "Add at least one meaning." })); return; }
  const gold = exampleGold;
  out.replaceChildren(el("p", {}, el("span", { class: "spinner" }), body.explain ? " Scoring, then removing one sentence at a time…" : " Scoring…"));
  $("#explain-card").hidden = true;
  try {
    const res = await api("/api/predict", body);
    renderPrediction(res, body, gold);
    renderExplanation(res, body);
    saveHistory(body, res.results.map((r) => r.score));
    $("#compare-card").hidden = false;
    $("#compare-out").replaceChildren();
  } catch (error) {
    out.replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
});

function renderPrediction(res, body, gold) {
  const out = $("#try-output");
  const parts = [el("h2", { text: "Plausibility ratings" })];
  if (presetNote) parts.push(el("p", { class: "note", text: presetNote }));
  const scores = res.results.map((r) => r.score);
  if (scores.length >= 2) {
    const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
    const gap = order[0][0] - order[1][0];
    const best = "ABCD"[order[0][1]];
    parts.push(el("p", { class: "verdict" }, gap < 0.3
      ? "The model finds these meanings about equally plausible: the story leaves the word open."
      : `Meaning ${best} fits the story better, by ${gap.toFixed(2)} points on the 1–5 scale.`));
  }
  if (res.marker !== "exact") {
    parts.push(el("p", { class: "note", text: res.marker === "fuzzy"
      ? "The word was not found exactly, so the closest word in the sentence was marked."
      : "The word was not found in the sentence, so no [HOM] marker was added; the score is less reliable." }));
  }
  res.results.forEach((r, i) => {
    const sense = body.senses[i];
    const g = gold && gold[i];
    parts.push(el("div", { class: "result" },
      el("div", { class: "result-head" },
        el("div", { class: "result-sense" }, el("span", { class: "tag", style: `background:${cssVar(SENSE_COLORS[i])}`, text: "ABCD"[i] }), sense.meaning,
          sense.example ? el("small", { text: `e.g. “${sense.example}”` }) : null),
        el("div", { class: "score" }, r.score.toFixed(2), el("small", { text: " / 5" }), el("span", { class: "score-word", text: scoreWord(r.score) }))),
      scale({ pred: r.score, gold: g ? g.average : null, band: g ? Math.max(g.stdev, 1) : 0, color: cssVar(SENSE_COLORS[i]) }),
      g ? el("p", { class: "nums" }, `Human average ${g.average.toFixed(2)} (SD ${g.stdev.toFixed(2)}) · `,
        Math.abs(r.score - g.average) < Math.max(g.stdev, 1) ? el("span", { class: "chip hit", text: "within SD" }) : el("span", { class: "chip miss", text: "outside SD" })) : null,
    ));
  });
  parts.push(el("div", { class: "legend" },
    el("span", {}, el("i", { class: "k-pred" }), "model score"),
    gold ? el("span", {}, el("i", { class: "k-gold" }), "human average") : null,
    gold ? el("span", {}, el("i", { class: "k-band" }), "Acc@SD tolerance (± max(SD, 1))") : null));
  parts.push(el("details", { class: "model-input" },
    el("summary", { text: "What the model reads" }),
    ...res.results.map((r) => el("pre", {}, ...markerText(res.narrative), "\n[SEP] ", r.sense, r.tokens ? `   (${r.tokens} tokens)` : ""))));
  parts.push(el("div", { class: "result-tools" },
    el("button", { type: "button", class: "btn small", onclick: () => copyText(storyLink(body), "Link copied: it opens this story and rates it") }, "Copy link to this story"),
    el("button", { type: "button", class: "btn ghost small", onclick: () => downloadFile(`ratings-${body.homonym || "story"}.csv`, [
      ["meaning", "definition", "example", "score", "reading", "human_average", "human_sd"].join(","),
      ...res.results.map((r, i) => [ "ABCD"[i], body.senses[i].meaning, body.senses[i].example, r.score.toFixed(3), scoreWord(r.score),
        gold && gold[i] ? gold[i].average : "", gold && gold[i] ? gold[i].stdev : ""].map(csvCell).join(",")),
    ].join("\n")) }, "Download CSV")));
  out.replaceChildren(...parts);
}

function renderExplanation(res, body) {
  const card = $("#explain-card");
  const rows = res.explanation || [];
  if (!body.explain) return;
  card.hidden = false;
  if (!rows.length) {
    card.replaceChildren(el("h2", { text: "Which sentences mattered?" }),
      el("p", { class: "chart-sub", text: "Add some context or an ending: the explanation removes those sentences one at a time." }));
    return;
  }
  const scores = res.results.map((r) => r.score);
  let pick = scores.indexOf(Math.max(...scores));
  const box = el("div");
  const draw = () => {
    const max = Math.max(0.15, ...rows.map((r) => Math.abs(r.effect[pick])));
    const tint = (v) => `color-mix(in srgb, var(${v >= 0 ? "--good" : "--bad"}) ${Math.round((Math.abs(v) / max) * 38)}%, transparent)`;
    const span = (r) => hoverable(el("span", { class: "occ", style: `background:${tint(r.effect[pick])}` }, r.text), [
      r.part === "ending" ? "Ending sentence" : "Context sentence",
      `Removing it changes meaning ${"ABCD"[pick]} by ${signed(-r.effect[pick], 2)}`,
      r.effect[pick] >= 0 ? "So it supports this meaning." : "So it argues against this meaning."]);
    const ctx = rows.filter((r) => r.part === "context"), end = rows.filter((r) => r.part === "ending");
    const top = [...rows].sort((a, b) => Math.abs(b.effect[pick]) - Math.abs(a.effect[pick]))[0];
    box.replaceChildren(
      el("p", { class: "story-occ" }, ...ctx.flatMap((r) => [span(r), " "]), ...highlight(body.sentence, body.homonym), " ",
        end.length ? el("span", { class: "end-sep", text: "▸" }) : null, " ", ...end.flatMap((r) => [span(r), " "])),
      el("div", { class: "occ-bars" }, rows.map((r) => {
        const v = r.effect[pick], w = (Math.abs(v) / max) * 50;
        return el("div", { class: "occ-row" },
          el("span", { class: "occ-text", title: r.text, text: (r.part === "ending" ? "Ending · " : "") + r.text }),
          el("span", { class: "occ-track" }, el("span", { class: `occ-bar ${v >= 0 ? "pos" : "neg"}`, style: v >= 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%` })),
          el("span", { class: "occ-val nums", text: signed(v, 2) }));
      })),
      el("p", { class: "caption" }, `Biggest influence: “${top.text}” (${signed(top.effect[pick], 2)} for meaning ${"ABCD"[pick]}). `,
        "Green sentences push this meaning up, red ones push it down. The number is the score with the sentence minus the score without it."));
  };
  const tabs = el("div", { class: "seg" }, body.senses.map((s, i) => el("button", {
    type: "button", class: "seg-btn", "aria-pressed": String(i === pick), title: s.meaning,
    onclick: (e) => { pick = i; $$(".seg-btn", tabs).forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); draw(); },
  }, `Meaning ${"ABCD"[i]}`)));
  card.replaceChildren(el("div", { class: "setup-head" }, el("h2", { text: "Which sentences mattered?" }), tabs),
    el("p", { class: "chart-sub", text: "We removed each context or ending sentence in turn and scored the story again. The sentence with the word itself is always kept." }), box);
  draw();
}

$("#btn-compare").addEventListener("click", async () => {
  const body = readForm();
  const out = $("#compare-out");
  if (!body.senses.length || !body.sentence || !body.homonym) { out.replaceChildren(el("div", { class: "error-box", text: "Fill in the story above first." })); return; }
  const seen = new Set();
  const variants = [[body.ending ? "Your ending" : "No ending (your story)", body.ending], ["No ending", ""],
    ["Other ending 1", $("#alt-1").value.trim()], ["Other ending 2", $("#alt-2").value.trim()]]
    .filter(([label, text]) => (label.startsWith("Other") ? text : true) && !seen.has(text) && seen.add(text));
  out.replaceChildren(el("p", {}, el("span", { class: "spinner" }), ` Scoring ${variants.length} versions…`));
  try {
    const results = [];
    for (const [label, ending] of variants) results.push([label, ending, await api("/api/predict", { ...body, ending })]);
    out.replaceChildren(
      el("div", { class: "legend" }, body.senses.map((s, i) => el("span", { title: s.meaning },
        el("i", { class: "k-dot", style: `background:${cssVar(SENSE_COLORS[i])}` }), `${"ABCD"[i]}. ${s.meaning.slice(0, 40)}${s.meaning.length > 40 ? "…" : ""}`))),
      ...results.map(([label, ending, res]) => {
        const sc = el("div", { class: "scale" }, el("div", { class: "scale-track" }),
          res.results.map((r, i) => el("div", { class: "scale-dot", style: `left:${pos(r.score)};background:${cssVar(SENSE_COLORS[i])}`, text: "ABCD"[i] })),
          el("div", { class: "scale-ticks" }, [1, 2, 3, 4, 5].map((t) => el("span", { text: t }))));
        return el("div", { class: "variant" },
          el("div", { class: "row-head" }, el("div", { class: "row-sense" }, label, el("small", { text: ending || "The story stops after the sentence with the word." })),
            el("div", { class: "nums", text: res.results.map((r, i) => `${"ABCD"[i]} ${r.score.toFixed(2)}`).join(" · ") })),
          hoverable(sc, [label, ...res.results.map((r, i) => `${"ABCD"[i]}: ${r.score.toFixed(2)} (${scoreWord(r.score)})`)]));
      }));
  } catch (error) {
    out.replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
});

// ================================================================= EXPLORE
let exploreLoaded = false, split = "test", currentSetup = null, searchTimer = null, meta = null, allSetups = [];

$$(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  split = b.dataset.split;
  $$(".seg-btn").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  currentSetup = null;
  loadSetups();
}));
$("#search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(loadSetups, 200); });
$("#sort").addEventListener("change", () => renderList());
$("#only-miss").addEventListener("change", () => renderList());
// ↑ / ↓ move through the list like a file browser.
$("#setup-list").addEventListener("keydown", (event) => {
  if (!["ArrowDown", "ArrowUp"].includes(event.key)) return;
  event.preventDefault();
  const items = $$("#setup-list .setup-item");
  const next = items[items.indexOf(document.activeElement) + (event.key === "ArrowDown" ? 1 : -1)];
  if (next) { next.focus(); next.click(); }
});

async function loadSetups() {
  exploreLoaded = true;
  const list = $("#setup-list");
  try {
    meta = meta || await api("/api/meta");
    const q = encodeURIComponent($("#search").value);
    const requested = split;
    loadOverview(requested);
    allSetups = await api(`/api/setups?split=${requested}&q=${q}`);
    renderList();
  } catch (error) {
    list.replaceChildren(el("li", { class: "error-box", text: error.message }));
  }
}

function renderList() {
  const info = meta[split];
  let setups = $("#only-miss").checked ? allSetups.filter((s) => s.hits !== null && s.hits < 6) : [...allSetups];
  const sort = $("#sort").value;
  if (sort === "worst") setups.sort((a, b) => (b.mae ?? -1) - (a.mae ?? -1));
  if (sort === "best") setups.sort((a, b) => (a.mae ?? 9) - (b.mae ?? 9));
  if (sort === "word") setups.sort((a, b) => a.homonym.localeCompare(b.homonym));
  $("#list-meta").textContent = `${setups.length} of ${info.setups} setups · ${info.rows} rows · saved predictions: ${info.saved_source}`;
  $("#setup-list").replaceChildren(...setups.map((s) => el("li", {},
    el("button", { class: "setup-item", "data-setup": s.setup_id, "aria-current": String(s.setup_id === currentSetup), onclick: () => openSetup(s.setup_id) },
      el("span", { class: "w", text: s.homonym }),
      s.hits !== null ? el("span", { class: `badge ${s.hits === 6 ? "full" : s.hits <= 3 ? "low" : ""}`, title: "rows within the Acc@SD tolerance", text: `${s.hits}/6` }) : null,
      s.mae !== null ? el("span", { class: "mae", title: "mean absolute error of the six saved predictions", text: `err ${s.mae.toFixed(2)}` }) : null,
      el("span", { class: "s", text: s.sentence })))));
  if (!currentSetup && setups.length) openSetup(setups[0].setup_id);
}

// ---------------------------------------------------------------- split overview
const overviewCache = {};
async function loadOverview(which) {
  try {
    const data = overviewCache[which] || (overviewCache[which] = await api(`/api/summary?split=${which}`));
    if (which !== split) return; // the user switched split while this was loading
    renderOverview(data);
  } catch (error) {
    $("#overview-kpis").replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
}

function renderOverview(data) {
  if (!data.metrics) {
    $("#overview-sub").textContent = "no saved predictions for this split";
    ["#overview-kpis", "#chart-scatter", "#chart-bins"].forEach((id) => $(id).replaceChildren());
    return;
  }
  const m = data.metrics, t = data.by_type;
  $("#overview-sub").textContent = `${split} · ${m.n} rows · saved predictions`;
  const tiles = [
    ["Spearman", fmt(m.spearman), "same order as people? 1 = perfect"],
    ["Acc@SD", fmt(m.acc_sd), "share of rows inside the band"],
    ["Official average", fmt(m.official_average), "mean of the two"],
    ["Ended vs open-ended", `${fmt(t.ended.spearman, 2)} / ${fmt(t["open-ended"].spearman, 2)}`, "Spearman by story type"],
  ];
  $("#overview-kpis").replaceChildren(...tiles.map(([label, value, note]) => el("div", { class: "mini-kpi" },
    el("div", { class: "k-label", text: label }), el("div", { class: "k-value", text: value }), el("div", { class: "k-note", text: note }))));
  chartScatter(data.rows);
  chartBins(data.bins);
}

function chartScatter(rows) {
  const W = 420, H = 330, m = { l: 40, r: 12, t: 10, b: 40 };
  const s = chartFrame(W, H);
  const x = (v) => m.l + ((v - 1) / 4) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (v - 1) / 4) * (H - m.t - m.b);
  [1, 2, 3, 4, 5].forEach((t) => s.append(
    svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: m.t, y2: H - m.b }), svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
    svg("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", text: t }), svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: t })));
  s.append(svg("line", { x1: x(1), y1: y(1), x2: x(5), y2: y(5), class: "axis", "stroke-dasharray": "4 3" }),
    svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", text: "human average" }),
    svg("text", { x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`, text: "prediction" }));
  const good = cssVar("--series-1"), bad = cssVar("--bad");
  rows.forEach(([id, setupId, word, gold, sd, pred, hit, open]) => {
    const dot = svg("circle", { class: "pt", cx: x(gold), cy: y(pred), r: 3.2, fill: hit ? good : bad, "fill-opacity": hit ? 0.35 : 0.75 });
    hoverable(dot, [`${word} · setup #${setupId}`, `Human ${gold.toFixed(2)} ± ${sd.toFixed(2)} · predicted ${pred.toFixed(2)}`,
      `${open ? "Open-ended story" : "Story with an ending"} · ${hit ? "within" : "outside"} the band`, "Click to open"]);
    dot.addEventListener("click", () => { hideTip(); openSetup(setupId); $("#setup-view").scrollIntoView({ behavior: "smooth" }); });
    s.append(dot);
  });
  $("#chart-scatter").replaceChildren(s);
}

function chartBins(bins) {
  const W = 420, H = 330, m = { l: 40, r: 12, t: 26, b: 40 };
  const s = chartFrame(W, H);
  const band = (W - m.l - m.r) / bins.length;
  const y = (v) => m.t + (1 - (v - 1) / 4) * (H - m.t - m.b);
  [1, 2, 3, 4, 5].forEach((t) => s.append(svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
    svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: t })));
  bins.forEach((b, i) => {
    const cx = m.l + band * i + band / 2;
    s.append(svg("rect", { x: cx - 16, y: y(b.mean_pred), width: 32, height: y(1) - y(b.mean_pred), rx: 4, fill: cssVar("--series-1") }),
      svg("line", { x1: cx - 24, x2: cx + 24, y1: y(b.mean_gold), y2: y(b.mean_gold), stroke: cssVar("--ink"), "stroke-width": 2 }),
      svg("text", { x: cx, y: y(Math.max(b.mean_pred, b.mean_gold)) - 8, "text-anchor": "middle", class: "strong", text: b.mean_pred.toFixed(2) }),
      svg("text", { x: cx, y: H - m.b + 16, "text-anchor": "middle", text: `≈${b.gold}` }),
      svg("text", { x: cx, y: H - m.b + 30, "text-anchor": "middle", class: "small", text: `${b.n} rows` }));
    const hit = svg("rect", { class: "hit", x: cx - band / 2, y: m.t, width: band, height: H - m.t - m.b });
    hoverable(hit, [`Rows that people rated about ${b.gold}`, `${b.n} rows · human mean ${b.mean_gold.toFixed(2)}`,
      `Model mean ${b.mean_pred.toFixed(2)}`, `Acc@SD in this group: ${fmt(b.acc_sd)}`]);
    s.append(hit);
  });
  s.append(legendSvg([["model mean", cssVar("--series-1"), "rect"], ["human mean", cssVar("--ink"), "line"]], m.l, 14));
  $("#chart-bins").replaceChildren(s);
}

async function openDeepSetup(which, setupId) {
  split = which;
  $$(".seg-btn").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.split === which)));
  currentSetup = setupId;
  await loadSetups();
  openSetup(setupId);
}

async function openSetup(setupId) {
  currentSetup = setupId;
  $$("#setup-list .setup-item").forEach((b) => b.setAttribute("aria-current", String(Number(b.dataset.setup) === setupId)));
  const view = $("#setup-view");
  view.replaceChildren(el("p", {}, el("span", { class: "spinner" }), " Loading…"));
  try {
    const data = await api(`/api/setup?split=${split}&setup_id=${setupId}`);
    renderSetup(data);
  } catch (error) {
    view.replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
}

function renderSetup(data, live = null) {
  const view = $("#setup-view");
  const liveButton = el("button", { class: "btn small", disabled: !modelReady, onclick: () => scoreLive(data) },
    live ? "Score again" : "Score live with the model");
  const rows = data.stories.flatMap((s) => s.rows);
  const hits = rows.filter((r) => r.hit).length;
  view.replaceChildren(
    el("div", { class: "setup-head" },
      el("div", {}, el("h2", { text: data.homonym }), el("p", { class: "nums", text: `${split} setup #${data.setup_id} · saved predictions within tolerance: ${hits}/${rows.length}` })),
      el("div", { class: "form-actions-top" },
        el("button", { class: "btn ghost small", title: "Copy a link that opens this setup",
          onclick: () => copyText(`${location.origin}${location.pathname}#explore/${split}/${data.setup_id}`, "Link to this setup copied") }, "Copy link"),
        liveButton)),
    el("p", { class: "context" }, data.precontext, " ", ...highlight(data.sentence, data.homonym)),
    split === "dev" ? el("p", { class: "note", text: "Saved dev predictions come from the three selection runs, which never saw dev. The live model was refit on train+dev, so its dev scores are in-sample and look better than they would on new data." })
      : el("p", { class: "note", text: "Saved test predictions are the locked one-shot test run (after setup-mean calibration). Live scores are raw model outputs, so they can differ by a small per-setup shift." }),
    el("div", { class: "legend" },
      el("span", {}, el("i", { class: "k-band" }), "human average ± max(SD, 1)"),
      el("span", {}, el("i", { class: "k-gold" }), "human average"),
      el("span", {}, el("i", { class: "k-pred" }), "saved prediction"),
      live ? el("span", {}, el("i", { class: "k-live" }), "live score") : null),
    el("div", { class: "stories" }, data.stories.map((story) => el("div", { class: "story" },
      el("div", { class: "story-top" },
        el("p", { class: "story-ending" },
          el("span", { class: "kind", text: story.ending ? "Ending" : "Open-ended" }),
          story.ending || "No ending: the story stops after the ambiguous sentence."),
        el("button", { class: "btn ghost small", title: "Load this story into the Try tab to edit it and see which sentences matter",
          onclick: () => openInTry(data, story) }, "Open in Try")),
      story.rows.map((r) => el("div", { class: "row" },
        el("div", { class: "row-head" },
          el("div", { class: "row-sense" }, r.meaning, r.example ? el("small", { text: `e.g. “${r.example}”` }) : null),
          el("div", { class: "nums" },
            `gold ${r.average.toFixed(2)} ± ${r.stdev.toFixed(2)}`,
            r.saved !== null ? ` · saved ${r.saved.toFixed(2)}` : "",
            live && live[r.id] !== undefined ? ` · live ${live[r.id].toFixed(2)}` : "",
            r.hit === null ? null : el("span", { class: `chip ${r.hit ? "hit" : "miss"}`, text: r.hit ? "within SD" : "outside SD" }))),
        hoverable(scale({ gold: r.average, band: r.band, pred: r.saved, live: live ? live[r.id] : null }), [
          r.meaning.slice(0, 80) + (r.meaning.length > 80 ? "…" : ""),
          `Human ratings: ${r.choices.join(", ")} → average ${r.average.toFixed(2)}, SD ${r.stdev.toFixed(2)}`,
          `Tolerance band: ${Math.max(1, r.average - r.band).toFixed(2)} – ${Math.min(5, r.average + r.band).toFixed(2)}`,
          r.saved !== null ? `Saved prediction: ${r.saved.toFixed(2)}` : "No saved prediction",
          live && live[r.id] !== undefined ? `Live score: ${live[r.id].toFixed(2)}` : "",
        ].filter(Boolean))))))),
  );
}

function openInTry(data, story) {
  setForm({ homonym: data.homonym, precontext: data.precontext, sentence: data.sentence, ending: story.ending,
    senses: story.rows.map((r) => ({ meaning: r.meaning, example: r.example })) });
  exampleGold = story.rows.map((r) => ({ average: r.average, stdev: r.stdev }));
  presetNote = `Loaded from ${split} setup #${data.setup_id}. Human ratings are shown on the scales.`;
  const other = data.stories.filter((s) => s !== story && s.ending).map((s) => s.ending);
  $("#alt-1").value = other[0] || ""; $("#alt-2").value = other[1] || "";
  location.hash = "try";
  if (modelReady) $("#try-form").requestSubmit();
}

async function scoreLive(data) {
  const button = $(".setup-head .btn");
  button.disabled = true;
  button.replaceChildren(el("span", { class: "spinner" }), " Scoring…");
  try {
    const res = await api("/api/score_setup", { split, setup_id: data.setup_id });
    renderSetup(data, Object.fromEntries(res.rows.map((r) => [r.id, r.live])));
  } catch (error) {
    button.disabled = false;
    button.textContent = error.message;
  }
}

// ================================================================= RESULTS
let resultsLoaded = false;
const ARM_LABEL = { cls_none: "CLS, no intermediate", cls_semcor: "CLS + SemCor", quad_none: "QuadPool, no intermediate", quad_semcor: "QuadPool + SemCor" };

async function loadResults() {
  resultsLoaded = true;
  try {
    const r = await api("/api/results");
    renderKpis(r);
    renderFindings(r);
    chartArms(r);
    chartCalibration(r);
    chartTypes(r);
    chartContrasts(r);
    chartCurves(r);
    chartLeaderboard(r);
    renderRunsTable(r);
  } catch (error) {
    $("#kpis").replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
}

function renderKpis(r) {
  const arm = Object.fromEntries(r.arms.map((a) => [a.arm, a]));
  const semcor = r.contrasts.find((c) => c.contrast === "quad_semcor - quad_none");
  const ours = r.test ? (r.test.spearman + r.test.acc_sd) / 2 : null;
  const rank = ours === null ? null : r.leaderboard.filter((t) => t.official_average > ours + 1e-9).length + 1;
  const tiles = [
    ["Test official average", fmt(ours), r.test ? `Spearman ${fmt(r.test.spearman)} · Acc@SD ${fmt(r.test.acc_sd)}` : "test not run"],
    ["Dev official average", fmt(arm.quad_semcor?.official_average), `QuadPool + SemCor, 3 seeds (± ${fmt(arm.quad_semcor?.official_average_sd)})`],
    ["Leaderboard position", rank ? `${rank}th` : "–", "of 27 teams with a system paper"],
    ["SemCor stage effect", semcor ? signed(semcor.official_average_delta) : "–", semcor ? `95% CI [${signed(semcor.official_average_ci_low)}, ${signed(semcor.official_average_ci_high)}] on dev` : ""],
  ];
  const why = [
    "Mean of Spearman and Acc@SD on the 930 official test rows, from one locked run.",
    "Same recipe trained on train only, three seeds. This is what every choice was based on.",
    "Ranked by the official average among teams with a system paper (Gehring et al., 2026).",
    "Paired setup bootstrap on dev: QuadPool + SemCor minus QuadPool without the SemCor stage.",
  ];
  $("#kpis").replaceChildren(...tiles.map(([label, value, note], i) => hoverable(el("div", { class: "card kpi" },
    el("div", { class: "k-label" }, label, el("span", { class: "info", "aria-hidden": "true", text: "?" })), el("div", { class: "k-value", text: value }), el("div", { class: "k-note", text: note })),
    [label, why[i]])));
}

function renderFindings(r) {
  const c = Object.fromEntries(r.contrasts.map((x) => [x.contrast, x]));
  const semcor = c["quad_semcor - quad_none"], quad = c["quad_semcor - cls_semcor"];
  const types = r.tables?.by_story_type?.test;
  const items = [
    semcor && ["The SemCor warm-up is the change that clearly helps.",
      ` It adds ${signed(semcor.official_average_delta)} to the dev score with QuadPool (95% CI ${signed(semcor.official_average_ci_low)} to ${signed(semcor.official_average_ci_high)}), and about the same with the CLS head.`],
    quad && ["QuadPool helps a little, but we cannot prove it.",
      ` The gain is ${signed(quad.official_average_delta)}, and its interval crosses zero.`],
    r.test && ["The locked model scored " + fmt((r.test.spearman + r.test.acc_sd) / 2) + " on the official test set.",
      ` That is lower than dev (0.810), as expected for new words, and ranks 10th of 27 teams. It is the best encoder-only system; every team above it used a large language model.`],
    types && ["Open-ended stories are the hardest.", ` Test Spearman is ${fmt(types.ended.spearman)} with an ending and ${fmt(types["open-ended"].spearman)} without one.`],
    ["The model avoids extreme scores.", " Rows that people rated 1 usually get about 2. See the overview in Explore the data."],
  ].filter(Boolean);
  $("#findings").replaceChildren(...items.map(([head, rest]) => el("li", {}, el("b", { text: head }), rest)));
}

function chartCalibration(r) {
  const raw = r.tables?.dev_arms_raw_seed_mean_predictions, cal = r.tables?.dev_arms_seed_mean_predictions;
  if (!raw || !cal) { $("#chart-calibration").replaceChildren(el("p", { class: "chart-sub", text: "Run scripts/make_report_figures.py to build tables.json." })); return; }
  const arms = Object.keys(ARM_LABEL);
  const W = 420, H = 300, m = { l: 178, r: 16, t: 30, b: 40 };
  const s = chartFrame(W, H);
  const x0 = 0.74, x1 = 0.83;
  const x = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const rowH = (H - m.t - m.b) / arms.length;
  [0.75, 0.77, 0.79, 0.81, 0.83].forEach((t) => s.append(svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: m.t, y2: H - m.b }),
    svg("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", text: t.toFixed(2) })));
  arms.forEach((arm, i) => {
    const cy = m.t + rowH * i + rowH / 2, a = raw[arm].official_average, b = cal[arm].official_average;
    s.append(svg("text", { x: m.l - 10, y: cy + 4, "text-anchor": "end", class: "strong", text: ARM_LABEL[arm] }),
      svg("line", { x1: x(a), x2: x(b), y1: cy, y2: cy, stroke: cssVar("--muted"), "stroke-width": 2 }),
      svg("circle", { cx: x(a), cy, r: 5.5, fill: cssVar("--series-1") }),
      svg("circle", { cx: x(b), cy, r: 5.5, fill: cssVar("--surface"), stroke: cssVar("--series-2"), "stroke-width": 2.5 }));
    const hit = svg("rect", { class: "hit", x: 0, y: cy - rowH / 2, width: W, height: rowH });
    hoverable(hit, [ARM_LABEL[arm], `Raw ${fmt(a)} → calibrated ${fmt(b)} (${signed(b - a)})`,
      `Spearman ${fmt(raw[arm].spearman)} → ${fmt(cal[arm].spearman)}`, `Acc@SD ${fmt(raw[arm].acc_sd)} → ${fmt(cal[arm].acc_sd)}`]);
    s.append(hit);
  });
  s.append(legendSvg([["raw", cssVar("--series-1"), "rect"], ["calibrated", cssVar("--series-2"), "dot"]], m.l, 14));
  $("#chart-calibration").replaceChildren(s);
}

function chartTypes(r) {
  const t = r.tables?.by_story_type;
  if (!t) return;
  const W = 420, H = 300, m = { l: 44, r: 12, t: 30, b: 40 };
  const s = chartFrame(W, H);
  const y0 = 0.5, y1 = 0.85;
  const y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  for (let v = 0.5; v <= 0.8501; v += 0.05) s.append(svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }),
    svg("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end", text: v.toFixed(2) }));
  const inner = (W - m.l - m.r) / 2;
  const colors = { ended: cssVar("--series-1"), "open-ended": cssVar("--series-3") };
  ["dev", "test"].forEach((sp, gi) => {
    const cx = m.l + inner * gi + inner / 2;
    s.append(svg("text", { x: cx, y: H - m.b + 22, "text-anchor": "middle", class: "strong", text: sp === "dev" ? "Dev (3 selection seeds)" : "Test (locked model)" }));
    ["ended", "open-ended"].forEach((kind, k) => {
      const v = t[sp][kind], bw = 34, x = cx + (k === 0 ? -bw - 6 : 6);
      s.append(svg("rect", { x, y: y(v.spearman), width: bw, height: y(y0) - y(v.spearman), rx: 4, fill: colors[kind] }),
        svg("text", { x: x + bw / 2, y: y(v.spearman) - 7, "text-anchor": "middle", class: "strong", text: fmt(v.spearman) }));
      const hit = svg("rect", { class: "hit", x, y: m.t, width: bw, height: y(y0) - m.t });
      hoverable(hit, [`${sp} · ${kind}`, `${v.n} rows`, `Spearman ${fmt(v.spearman)} · Acc@SD ${fmt(v.acc_sd)}`, `Mean absolute error ${fmt(v.mae)}`]);
      s.append(hit);
    });
  });
  s.append(legendSvg([["with an ending", colors.ended, "rect"], ["open-ended", colors["open-ended"], "rect"]], m.l, 14));
  $("#chart-types").replaceChildren(s);
}

function chartFrame(width, height) {
  return svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" });
}

function chartArms(r) {
  const W = 420, H = 300, m = { l: 44, r: 12, t: 36, b: 40 };
  const s = chartFrame(W, H);
  const y0 = 0.70, y1 = 0.84;
  const y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  for (let t = 0.70; t <= 0.8401; t += 0.02) {
    s.append(svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
      svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: t.toFixed(2) }));
  }
  const groups = [["cls", "CLS head"], ["quad", "QuadPool head"]];
  const inner = (W - m.l - m.r) / 2;
  const colors = { none: cssVar("--series-1"), semcor: cssVar("--series-2") };
  groups.forEach(([pooling, label], gi) => {
    const cx = m.l + inner * gi + inner / 2;
    s.append(svg("text", { x: cx, y: H - m.b + 22, "text-anchor": "middle", class: "strong", text: label }));
    ["none", "semcor"].forEach((intermediate, k) => {
      const armName = `${pooling}_${intermediate}`;
      const arm = r.arms.find((a) => a.arm === armName);
      const seeds = r.runs.filter((x) => x.arm === armName);
      const bw = 24, x = cx + (k === 0 ? -bw - 8 : 8);
      const top = y(arm.official_average), base = y(y0);
      const bar = svg("path", { d: `M${x},${base} V${top + 4} q0,-4 4,-4 h${bw - 8} q4,0 4,4 V${base} Z`, fill: colors[intermediate] });
      s.append(bar);
      seeds.forEach((run, j) => s.append(svg("circle", { cx: x + bw / 2 + (j - 1) * 5, cy: y(run.official_average), r: 3.5, fill: cssVar("--surface"), stroke: cssVar("--ink"), "stroke-width": 1.2 })));
      const labelY = Math.min(top, ...seeds.map((run) => y(run.official_average))) - 9;
      s.append(svg("text", { x: x + bw / 2, y: labelY, "text-anchor": "middle", class: "strong", text: fmt(arm.official_average) }));
      const hit = svg("rect", { class: "hit", x: x - 6, y: m.t, width: bw + 12, height: base - m.t });
      hoverable(hit, [ARM_LABEL[armName], `Official avg ${fmt(arm.official_average)} ± ${fmt(arm.official_average_sd)}`,
        `Spearman ${fmt(arm.spearman)} · Acc@SD ${fmt(arm.acc_sd)}`, `Seeds: ${seeds.map((x) => fmt(x.official_average)).join(", ")}`,
        `Median best epoch ${arm.best_epoch}`]);
      s.append(hit);
    });
  });
  s.append(legendSvg([["no intermediate", colors.none, "rect"], ["+ SemCor stage", colors.semcor, "rect"], ["single seed", cssVar("--ink"), "dot"]], m.l, 14));
  $("#chart-arms").replaceChildren(s);
}

function legendSvg(items, x, y) {
  const g = svg("g");
  let cx = x;
  items.forEach(([label, color, kind]) => {
    if (kind === "dot") g.append(svg("circle", { cx: cx + 5, cy: y - 4, r: 3.5, fill: cssVar("--surface"), stroke: color, "stroke-width": 1.2 }));
    else if (kind === "line") g.append(svg("line", { x1: cx, x2: cx + 16, y1: y - 4, y2: y - 4, stroke: color, "stroke-width": 2 }));
    else if (kind === "dash") g.append(svg("line", { x1: cx, x2: cx + 16, y1: y - 4, y2: y - 4, stroke: color, "stroke-width": 2, "stroke-dasharray": "4 3" }));
    else g.append(svg("rect", { x: cx, y: y - 9, width: 12, height: 10, rx: 2, fill: color }));
    const text = svg("text", { x: cx + (kind === "line" || kind === "dash" ? 22 : 17), y, text: label });
    g.append(text);
    cx += (kind === "line" || kind === "dash" ? 30 : 24) + label.length * 6.3;
  });
  return g;
}

function chartContrasts(r) {
  const order = [
    ["cls_semcor - cls_none", "SemCor effect, CLS"], ["quad_semcor - quad_none", "SemCor effect, QuadPool"],
    ["quad_none - cls_none", "QuadPool effect, no intermediate"], ["quad_semcor - cls_semcor", "QuadPool effect, with SemCor"],
  ];
  const W = 420, H = 300, m = { l: 12, r: 112, t: 14, b: 40 };
  const s = chartFrame(W, H);
  const x0 = -0.02, x1 = 0.10;
  const x = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const rowH = (H - m.t - m.b) / order.length;
  [-0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10].forEach((t) => {
    if (t === 0.10) return;
    s.append(svg("line", { class: t === 0 ? "axis" : "gridline", x1: x(t), x2: x(t), y1: m.t, y2: H - m.b }),
      svg("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", text: t === 0 ? "0" : signed(t, 2) }));
  });
  order.forEach(([key, label], i) => {
    const c = r.contrasts.find((row) => row.contrast === key);
    if (!c) return;
    const cy = m.t + rowH * i + rowH / 2 + 8;
    const color = cssVar(label.startsWith("SemCor") ? "--series-2" : "--series-3");
    s.append(svg("text", { x: m.l, y: cy - 13, class: "strong halo", text: label }),
      svg("text", { x: W - m.r + 8, y: cy + 4, text: signed(c.official_average_delta) }),
      svg("line", { x1: x(c.official_average_ci_low), x2: x(c.official_average_ci_high), y1: cy, y2: cy, stroke: color, "stroke-width": 2.5, "stroke-linecap": "round" }),
      svg("circle", { cx: x(c.official_average_delta), cy, r: 5, fill: color, stroke: cssVar("--surface"), "stroke-width": 2 }));
    const hit = svg("rect", { class: "hit", x: 0, y: cy - rowH / 2 - 8, width: W, height: rowH });
    hoverable(hit, [label,
      `Official avg ${signed(c.official_average_delta)} [${signed(c.official_average_ci_low)}, ${signed(c.official_average_ci_high)}]`,
      `Spearman ${signed(c.spearman_delta)} [${signed(c.spearman_ci_low)}, ${signed(c.spearman_ci_high)}]`,
      `Acc@SD ${signed(c.acc_sd_delta)} [${signed(c.acc_sd_ci_low)}, ${signed(c.acc_sd_ci_high)}]`,
      c.official_average_ci_low > 0 ? "Interval above zero: a real gain" : "Interval crosses zero: not proven"]);
    s.append(hit);
  });
  s.append(svg("text", { x: x(0.04), y: H - 6, "text-anchor": "middle", text: "Δ dev official average" }));
  $("#chart-contrasts").replaceChildren(s);
}

function chartCurves(r) {
  const W = 1000, H = 330, m = { l: 52, r: 240, t: 36, b: 40 };
  const s = chartFrame(W, H);
  const y0 = 0.25, y1 = 0.85, epochs = 20;
  const x = (e) => m.l + ((e - 1) / (epochs - 1)) * (W - m.l - m.r);
  const y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  for (let t = 0.3; t <= 0.8001; t += 0.1) {
    s.append(svg("line", { class: "gridline", x1: m.l, x2: W - m.r, y1: y(t), y2: y(t) }),
      svg("text", { x: m.l - 8, y: y(t) + 4, "text-anchor": "end", text: t.toFixed(1) }));
  }
  [1, 5, 10, 15, 20].forEach((e) => s.append(svg("text", { x: x(e), y: H - m.b + 18, "text-anchor": "middle", text: e })));
  s.append(svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", text: "AmbiStory epoch" }));
  const series = {};
  Object.keys(ARM_LABEL).forEach((arm) => {
    const pts = [];
    for (let e = 1; e <= epochs; e++) {
      const vals = r.history.filter((h) => h.run.startsWith(arm + "_s") && h.epoch === e).map((h) => h.official_average);
      if (vals.length) pts.push([e, vals.reduce((a, b) => a + b, 0) / vals.length, vals.length]);
    }
    series[arm] = pts;
  });
  const color = (arm) => cssVar(arm.endsWith("semcor") ? "--series-2" : "--series-1");
  Object.entries(series).forEach(([arm, pts]) => {
    const d = pts.map(([e, v], i) => `${i ? "L" : "M"}${x(e)},${y(v)}`).join(" ");
    s.append(svg("path", { d, fill: "none", stroke: color(arm), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": arm.startsWith("cls") ? "6 4" : null }));
    const [le, lv] = pts[pts.length - 1];
    s.append(svg("circle", { cx: x(le), cy: y(lv), r: 4, fill: color(arm), stroke: cssVar("--surface"), "stroke-width": 2 }));
  });
  // Direct end labels with leader lines, spread so they never overlap.
  const ends = Object.entries(series).map(([arm, pts]) => ({ arm, v: pts[pts.length - 1][1], e: pts[pts.length - 1][0] })).sort((a, b) => b.v - a.v);
  let lastY = -Infinity;
  ends.forEach((end) => {
    const target = Math.max(y(end.v), lastY + 16);
    lastY = target;
    s.append(svg("line", { x1: x(end.e) + 6, x2: W - m.r + 10, y1: y(end.v), y2: target, stroke: cssVar("--muted"), "stroke-width": 1 }),
      svg("text", { x: W - m.r + 14, y: target + 4, class: "strong", text: `${ARM_LABEL[end.arm]} ${fmt(end.v)}` }));
  });
  // Crosshair + tooltip
  const cross = svg("line", { x1: 0, x2: 0, y1: m.t, y2: H - m.b, stroke: cssVar("--muted"), "stroke-width": 1, visibility: "hidden" });
  s.append(cross);
  const hit = svg("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
  hit.addEventListener("mousemove", (event) => {
    const box = s.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * W;
    const e = Math.min(epochs, Math.max(1, Math.round(1 + ((px - m.l) / (W - m.l - m.r)) * (epochs - 1))));
    cross.setAttribute("x1", x(e)); cross.setAttribute("x2", x(e)); cross.setAttribute("visibility", "visible");
    const lines = [`Epoch ${e}`, ...Object.entries(series).map(([arm, pts]) => {
      const p = pts.find(([pe]) => pe === e);
      return `${ARM_LABEL[arm]}: ${p ? fmt(p[1]) : "stopped"}${p && p[2] < 3 ? ` (${p[2]} seeds)` : ""}`;
    })];
    showTip(event, lines);
  });
  hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  s.append(hit);
  s.append(legendSvg([["+ SemCor", cssVar("--series-2"), "line"], ["no intermediate", cssVar("--series-1"), "line"], ["CLS head", cssVar("--ink-2"), "dash"]], m.l, 16));
  $("#chart-curves").replaceChildren(s);
}

function chartLeaderboard(r) {
  const ours = r.test ? { team: "Ours (Group 20, post-competition)", spearman: r.test.spearman, acc_sd: r.test.acc_sd, official_average: (r.test.spearman + r.test.acc_sd) / 2, kind: "encoder", ours: true } : null;
  const rows = [...r.leaderboard, ...(ours ? [ours] : [])].sort((a, b) => b.official_average - a.official_average);
  const W = 1000, rowH = 22, m = { l: 230, r: 150, t: 26, b: 34 };
  const H = m.t + m.b + rows.length * rowH;
  const s = chartFrame(W, H);
  const x0 = 0.6, x1 = 0.95;
  const x = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95].forEach((t) => s.append(
    svg("line", { class: "gridline", x1: x(t), x2: x(t), y1: m.t - 6, y2: H - m.b }),
    svg("text", { x: x(t), y: H - m.b + 16, "text-anchor": "middle", text: t.toFixed(2) })));
  rows.forEach((row, i) => {
    const cy = m.t + i * rowH + rowH / 2;
    const fill = row.ours ? cssVar("--series-2") : row.kind === "encoder" ? cssVar("--muted") : cssVar("--band");
    s.append(svg("text", { x: m.l - 10, y: cy + 4, "text-anchor": "end", class: row.ours ? "strong" : null, text: row.team }),
      svg("rect", { x: x(x0), y: cy - 7, width: x(row.official_average) - x(x0), height: 14, rx: 3, fill }),
      svg("text", { x: x(row.official_average) + 6, y: cy + 4, class: row.ours ? "strong" : null, text: `${fmt(row.official_average)} · ${row.kind}` }));
    const hit = svg("rect", { class: "hit", x: 0, y: cy - rowH / 2, width: W, height: rowH });
    hoverable(hit, [row.team, `Official average ${fmt(row.official_average)}`, `Spearman ${fmt(row.spearman)} · Acc@SD ${fmt(row.acc_sd)}`, `System type: ${row.kind}`]);
    s.append(hit);
  });
  [["human", "Human performance"], ["gpt4o_zero_shot", "GPT-4o zero-shot"]].forEach(([key, label]) => {
    const v = r.reference[key];
    s.append(svg("line", { x1: x(v), x2: x(v), y1: m.t - 6, y2: H - m.b, stroke: cssVar("--ink-2"), "stroke-width": 1, "stroke-dasharray": "3 3" }),
      svg("text", { x: x(v), y: m.t - 10, "text-anchor": "middle", text: `${label} ${fmt(v)}` }));
  });
  $("#chart-leaderboard").replaceChildren(s);
}

function renderRunsTable(r) {
  const cols = [["run", "Run"], ["best_epoch", "Best epoch"], ["spearman", "Spearman"], ["acc_sd", "Acc@SD"], ["official_average", "Official avg."], ["raw_spearman", "Raw Spearman"], ["runtime_seconds", "Minutes"]];
  $("#runs-table").replaceChildren(
    el("thead", {}, el("tr", {}, cols.map(([, label]) => el("th", { text: label })))),
    el("tbody", {}, r.runs.map((run) => el("tr", {}, cols.map(([key]) => el("td", {
      text: key === "run" ? run.run : key === "best_epoch" ? run.best_epoch : key === "runtime_seconds" ? Math.round(run.runtime_seconds / 60) : fmt(run[key]),
    }))))));
}

// ================================================================= GUIDE
function playground() {
  const gold = +$("#pg-gold").value, sd = +$("#pg-sd").value, pred = +$("#pg-pred").value;
  const band = Math.max(sd, 1);
  $("#pg-gold-v").textContent = gold.toFixed(1);
  $("#pg-sd-v").textContent = sd.toFixed(2);
  $("#pg-pred-v").textContent = pred.toFixed(2);
  $("#pg-scale").replaceChildren(scale({ gold, band, pred }),
    el("div", { class: "legend" }, el("span", {}, el("i", { class: "k-band" }), "tolerance band"), el("span", {}, el("i", { class: "k-gold" }), "human average"), el("span", {}, el("i", { class: "k-pred" }), "prediction")));
  const off = Math.abs(pred - gold), ok = off < band;
  $("#pg-verdict").replaceChildren(el("span", { class: `chip ${ok ? "hit" : "miss"}`, text: ok ? "counts as correct" : "counts as wrong" }),
    ` The prediction is ${off.toFixed(2)} away from the average; the band is ±${band.toFixed(2)}`,
    sd < 1 ? " (SD is below 1, so the band is widened to ±1)." : " (one SD).");
}
["#pg-gold", "#pg-sd", "#pg-pred"].forEach((id) => $(id).addEventListener("input", playground));
playground();

// ---------------------------------------------------------------- boot
setForm({});
renderHistory();
detectMode().then((mode) => {
  MODE = mode;
  document.body.dataset.mode = mode;
  route();
  pollStatus();
});
function redrawCharts() {
  if (resultsLoaded) { resultsLoaded = false; if (!$("#tab-results").hidden) loadResults(); }
  const view = overviewCache[split];
  if (view) renderOverview(view);
}
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawCharts);
const THEMES = ["auto", "light", "dark"];
function applyTheme(theme) {
  if (theme === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = theme;
  $("#btn-theme").textContent = theme[0].toUpperCase() + theme.slice(1);
  try { theme === "auto" ? localStorage.removeItem("sense-lab-theme") : localStorage.setItem("sense-lab-theme", theme); } catch { /* blocked */ }
  redrawCharts();
}
$("#btn-theme").addEventListener("click", () => applyTheme(THEMES[(THEMES.indexOf(document.documentElement.dataset.theme || "auto") + 1) % 3]));
$("#btn-theme").textContent = (document.documentElement.dataset.theme || "auto").replace(/^./, (c) => c.toUpperCase());
