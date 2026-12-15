"use strict";
// Browser-only backend, used when the page is served without the Python server (e.g. GitHub Pages).
// It answers the same /api/... calls as app/server.py: the data comes from the AmbiStory GitHub repository and the
// saved predictions next to this page, and the model runs in the browser with ONNX Runtime Web (WebGPU or WASM).

const HF_REPO = "CemSarp/sense-plausibility-onnx";
const HF_REVISION = "b5f75f478435bccd25465f8374fb068ca7f8f9d8"; // pinned, so the cached copy never goes stale
const MODEL_URL = `https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}/model_q4.onnx`;
const MODEL_MB = 433;
const ORT_VERSION = "1.31.1";
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.min.mjs`;
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm";
const AMBISTORY_URL = "https://raw.githubusercontent.com/Janosch-Gehring/ambistory/main/";
const MAX_LENGTH = 144;
const CACHE_NAME = "sense-lab-model-v1";

const local = {
  splits: {}, results: null,
  session: null, tokenizer: null, ort: null, backend: null,
  stage: "not downloaded", error: null, loading: null, progress: 0,
  cached: null, // whether the model file is already in the browser cache
};

// ---------------------------------------------------------------- input template (same as app/model.py)
const escapeRe = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function seqRatio(a, b) { // difflib.SequenceMatcher(None, a, b).ratio()
  const matched = (x, y) => {
    let best = 0, bi = 0, bj = 0;
    for (let i = 0; i < x.length; i++) for (let j = 0; j < y.length; j++) {
      let k = 0;
      while (i + k < x.length && j + k < y.length && x[i + k] === y[j + k]) k++;
      if (k > best) { best = k; bi = i; bj = j; }
    }
    return best ? best + matched(x.slice(0, bi), y.slice(0, bj)) + matched(x.slice(bi + best), y.slice(bj + best)) : 0;
  };
  return a.length + b.length ? (2 * matched(a, b)) / (a.length + b.length) : 0;
}

function markHomonym(sentence, homonym) {
  if (new RegExp(`\\b(${escapeRe(homonym)})\\b`, "i").test(sentence)) {
    return [sentence.replace(new RegExp(`\\b(${escapeRe(homonym)})\\b`, "gi"), "[HOM] $1 [HOM]"), "exact"];
  }
  const words = sentence.match(/[\w'-]+/g) || [];
  let best = null, bestRatio = -1;
  for (const w of words) { const r = seqRatio(w.toLowerCase(), homonym.toLowerCase()); if (r > bestRatio) { best = w; bestRatio = r; } }
  if (best !== null && bestRatio >= 0.6) return [sentence.replace(new RegExp(`\\b(${escapeRe(best)})\\b`), "[HOM] $1 [HOM]"), "fuzzy"];
  return [sentence, "none"];
}

function buildInputs(precontext, sentence, ending, homonym, meaning, example = "") {
  const [marked, how] = markHomonym(sentence.trim(), homonym.trim());
  const narrative = ["[PRE]", precontext.trim(), marked, "[END]", ending.trim()].filter(Boolean).join(" ");
  let sense = `${homonym.trim()}: ${meaning.trim()}`;
  if (example.trim() && example.trim().toLowerCase() !== "nan") sense += `. Example: ${example.trim()}`;
  return [narrative, sense, how];
}

const splitSentences = (text) => text.trim().split(/(?<=[.!?])\s+/).filter(Boolean);

// ---------------------------------------------------------------- model
// The model is stored in the Origin Private File System (made for large files); Cache Storage is the fallback.
const MODEL_FILE = `model_q4-${HF_REVISION.slice(0, 12)}.onnx`;

async function storedModel() {
  try {
    const file = await (await (await navigator.storage.getDirectory()).getFileHandle(MODEL_FILE)).getFile();
    if (file.size > MODEL_MB * 0.9e6) return new Uint8Array(await file.arrayBuffer());
  } catch { /* not stored, or no OPFS */ }
  try {
    const hit = await (await caches.open(CACHE_NAME)).match(MODEL_URL);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch { /* no Cache Storage */ }
  return null;
}

async function storeModel(bytes) {
  try {
    const dir = await navigator.storage.getDirectory();
    for await (const name of dir.keys()) if (name.startsWith("model_q4-") && name !== MODEL_FILE) await dir.removeEntry(name); // old versions
    const writable = await (await dir.getFileHandle(MODEL_FILE, { create: true })).createWritable();
    await writable.write(bytes);
    await writable.close();
    navigator.storage.persist?.().catch(() => {});
    return true;
  } catch { /* fall through */ }
  try { await (await caches.open(CACHE_NAME)).put(MODEL_URL, new Response(bytes)); return true; } catch { return false; }
}

async function removeStoredModel() {
  try {
    const dir = await navigator.storage.getDirectory();
    for await (const name of dir.keys()) if (name.startsWith("model_q4-")) await dir.removeEntry(name);
  } catch { /* no OPFS */ }
  try { await caches.delete(CACHE_NAME); } catch { /* no Cache Storage */ }
  local.cached = false;
}

async function modelIsCached() {
  if (local.cached !== null) return local.cached;
  try {
    const file = await (await (await navigator.storage.getDirectory()).getFileHandle(MODEL_FILE)).getFile();
    local.cached = file.size > MODEL_MB * 0.9e6;
  } catch {
    try { local.cached = !!(await (await caches.open(CACHE_NAME)).match(MODEL_URL)); } catch { local.cached = false; }
  }
  return local.cached;
}

async function fetchModel() {
  const stored = await storedModel();
  if (stored) { local.progress = 1; return stored; }
  const response = await fetch(MODEL_URL);
  if (!response.ok) throw new Error(`model download failed (${response.status})`);
  const total = Number(response.headers.get("content-length")) || MODEL_MB * 1e6;
  const bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  let offset = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes.set(value, offset);
    offset += value.length;
    local.progress = offset / total;
    local.stage = `Downloading the model: ${Math.round(offset / 1e6)} / ${Math.round(total / 1e6)} MB`;
  }
  if (offset !== total) throw new Error("the download was interrupted; please try again");
  local.stage = "Saving the model in your browser";
  local.cached = await storeModel(bytes);
  return bytes;
}

function loadModel() {
  if (local.session) return Promise.resolve();
  if (local.loading) return local.loading;
  local.error = null;
  local.loading = (async () => {
    local.stage = "Loading the tokenizer";
    const { AutoTokenizer, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;
    local.tokenizer = await AutoTokenizer.from_pretrained(HF_REPO, { revision: HF_REVISION });
    const ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    const bytes = await fetchModel();
    const gpu = "gpu" in navigator && await navigator.gpu.requestAdapter().catch(() => null);
    local.stage = gpu ? "Starting the model on the GPU (WebGPU)" : "Starting the model on the CPU";
    try {
      local.session = await ort.InferenceSession.create(bytes, { executionProviders: gpu ? ["webgpu", "wasm"] : ["wasm"] });
      local.backend = gpu ? "WebGPU" : "CPU (WebAssembly)";
    } catch (error) {
      if (!gpu) throw error;
      local.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }); // GPU path failed: fall back
      local.backend = "CPU (WebAssembly)";
    }
    local.ort = ort;
    local.stage = "Ready";
  })().catch((error) => {
    local.error = `Could not load the model: ${error.message || error}`;
    local.stage = "failed";
    local.loading = null;
    throw error;
  });
  return local.loading;
}

async function scoreLocal(narratives, senses, onBatch = () => {}) {
  if (!local.session) throw new Error("Download the model first (button above the form).");
  const { ort, tokenizer, session } = local;
  const out = [];
  const batch = local.backend === "WebGPU" ? 16 : 4;
  for (let i = 0; i < narratives.length; i += batch) {
    const enc = await tokenizer(narratives.slice(i, i + batch), {
      text_pair: senses.slice(i, i + batch), padding: true, truncation: true, max_length: MAX_LENGTH,
    });
    const feeds = {
      input_ids: new ort.Tensor("int64", enc.input_ids.data, enc.input_ids.dims),
      attention_mask: new ort.Tensor("int64", enc.attention_mask.data, enc.attention_mask.dims),
    };
    const result = await session.run(feeds);
    out.push(...Array.from(result.score.data, (v) => Math.min(5, Math.max(1, v))));
    onBatch(Math.min(i + batch, narratives.length), narratives.length);
  }
  return out;
}

// ---------------------------------------------------------------- data (same grouping as app/server.py)
async function splitRows(split) {
  if (local.splits[split]) return local.splits[split];
  const [raw, savedText] = await Promise.all([
    fetch(`${AMBISTORY_URL}${split}.json`).then((r) => { if (!r.ok) throw new Error(`could not load AmbiStory ${split}`); return r.json(); }),
    fetch(`data/${split}_predictions.jsonl`).then((r) => (r.ok ? r.text() : "")).catch(() => ""),
  ]);
  const saved = new Map(savedText.split("\n").filter(Boolean).map((line) => { const o = JSON.parse(line); return [o.id, o.prediction]; }));
  const setups = new Map(), stories = new Map();
  const clean = (v) => (v ?? "").toString().trim();
  const rows = Object.entries(raw).map(([id, s]) => {
    const r = { id, homonym: s.homonym, meaning: s.judged_meaning, precontext: clean(s.precontext), sentence: clean(s.sentence),
      ending: clean(s.ending), example: clean(s.example_sentence), choices: s.choices, average: s.average, stdev: s.stdev };
    const setupKey = `${r.precontext}||${r.homonym}`, storyKey = `${r.precontext} ${r.sentence} ${r.ending}`.trim();
    if (!setups.has(setupKey)) setups.set(setupKey, setups.size);
    if (!stories.has(storyKey)) stories.set(storyKey, stories.size);
    r.setup_id = setups.get(setupKey);
    r.story_id = stories.get(storyKey);
    r.saved = saved.has(id) ? saved.get(id) : null;
    r.band = Math.max(r.stdev, 1);
    r.hit = r.saved === null ? null : Math.abs(r.saved - r.average) < r.band;
    return r;
  });
  return (local.splits[split] = rows);
}

const groupBy = (rows, key) => rows.reduce((m, r) => m.set(r[key], [...(m.get(r[key]) || []), r]), new Map());
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

function ranks(xs) { // average ranks for ties, like pandas .rank()
  const order = xs.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const out = new Array(xs.length);
  for (let i = 0; i < order.length;) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    for (let k = i; k <= j; k++) out[order[k][1]] = (i + j) / 2 + 1;
    i = j + 1;
  }
  return out;
}

function pearson(a, b) {
  const ma = mean(a), mb = mean(b);
  let num = 0, da = 0, db = 0;
  a.forEach((x, i) => { num += (x - ma) * (b[i] - mb); da += (x - ma) ** 2; db += (b[i] - mb) ** 2; });
  return num / Math.sqrt(da * db);
}

function metrics(rows) {
  const rho = pearson(ranks(rows.map((r) => r.saved)), ranks(rows.map((r) => r.average)));
  const acc = mean(rows.map((r) => (r.hit ? 1 : 0)));
  return { n: rows.length, spearman: rho, acc_sd: acc, official_average: (rho + acc) / 2, mae: mean(rows.map((r) => Math.abs(r.saved - r.average))) };
}

// ---------------------------------------------------------------- the /api/... routes
const LOCAL_SOURCES = { dev: "QuadPool + SemCor, mean of 3 seeds trained on train only", test: "locked train+dev refit, scored once" };

async function localApi(path, body) {
  const url = new URL(path, location.href);
  const q = Object.fromEntries(url.searchParams);
  switch (url.pathname.replace(/^.*\/api\//, "")) {
    case "status": {
      const cached = await modelIsCached();
      return { ready: !!local.session, stage: local.session ? "Ready" : local.stage, error: local.error, device: local.backend,
        browser: true, cached, progress: local.progress, size_mb: MODEL_MB, loading: !!local.loading && !local.session };
    }
    case "meta": {
      const out = {};
      for (const split of ["test", "dev"]) {
        const rows = await splitRows(split);
        out[split] = { rows: rows.length, setups: new Set(rows.map((r) => r.setup_id)).size,
          has_saved: rows.some((r) => r.saved !== null), saved_source: LOCAL_SOURCES[split] };
      }
      return out;
    }
    case "setups": {
      let rows = await splitRows(q.split || "test");
      const needle = (q.q || "").trim().toLowerCase();
      if (needle) {
        const keep = new Set(rows.filter((r) => r.homonym.toLowerCase().includes(needle) || r.meaning.toLowerCase().includes(needle)).map((r) => r.setup_id));
        rows = rows.filter((r) => keep.has(r.setup_id));
      }
      return [...groupBy(rows, "setup_id")].sort((a, b) => a[0] - b[0]).map(([setupId, g]) => {
        const all = g.every((r) => r.saved !== null);
        return { setup_id: setupId, homonym: g[0].homonym, sentence: g[0].sentence, senses: [...new Set(g.map((r) => r.meaning))],
          hits: all ? g.filter((r) => r.hit).length : null, mae: all ? mean(g.map((r) => Math.abs(r.saved - r.average))) : null };
      });
    }
    case "setup": {
      const g = (await splitRows(q.split)).filter((r) => r.setup_id === Number(q.setup_id));
      if (!g.length) throw new Error("setup not found");
      const stories = [...groupBy(g, "story_id")].map(([storyId, s]) => ({
        story_id: storyId, ending: s[0].ending,
        rows: s.map((r) => ({ id: r.id, meaning: r.meaning, example: r.example, average: r.average, stdev: r.stdev, band: r.band,
          choices: r.choices, saved: r.saved, hit: r.hit })),
      })).sort((a, b) => (a.ending === "") - (b.ending === "") || a.story_id - b.story_id);
      return { split: q.split, setup_id: Number(q.setup_id), homonym: g[0].homonym, precontext: g[0].precontext, sentence: g[0].sentence, stories };
    }
    case "summary": {
      const rows = (await splitRows(q.split || "test")).filter((r) => r.saved !== null);
      if (!rows.length) return { metrics: null, by_type: {}, bins: [], rows: [] };
      const bins = [...groupBy(rows.map((r) => ({ ...r, gold: Math.min(5, Math.max(1, Math.round(r.average))) })), "gold")]
        .sort((a, b) => a[0] - b[0])
        .map(([gold, g]) => ({ gold, n: g.length, mean_pred: mean(g.map((r) => r.saved)), mean_gold: mean(g.map((r) => r.average)), acc_sd: mean(g.map((r) => (r.hit ? 1 : 0))) }));
      return {
        metrics: metrics(rows),
        by_type: { ended: metrics(rows.filter((r) => r.ending)), "open-ended": metrics(rows.filter((r) => !r.ending)) },
        bins,
        rows: rows.map((r) => [r.id, r.setup_id, r.homonym, r.average, r.stdev, r.saved, r.hit, !r.ending]),
      };
    }
    case "example": {
      const rows = await splitRows(q.split || "test");
      const ids = [...new Set(rows.map((r) => r.story_id))];
      const story = rows.filter((r) => r.story_id === ids[Math.floor(Math.random() * ids.length)]);
      const f = story[0];
      return { split: q.split || "test", setup_id: f.setup_id, precontext: f.precontext, sentence: f.sentence, ending: f.ending, homonym: f.homonym,
        senses: story.map((r) => ({ meaning: r.meaning, example: r.example, average: r.average, stdev: r.stdev })) };
    }
    case "results":
      if (!local.results) {
        const r = await fetch("data/results.json");
        if (!r.ok) throw new Error("results.json is missing (run scripts/build_site.py)");
        local.results = await r.json();
      }
      return local.results;
    case "score_setup": {
      const g = (await splitRows(body.split)).filter((r) => r.setup_id === body.setup_id);
      const built = g.map((r) => buildInputs(r.precontext, r.sentence, r.ending, r.homonym, r.meaning, r.example));
      const scores = await scoreLocal(built.map((b) => b[0]), built.map((b) => b[1]));
      return { rows: g.map((r, i) => ({ id: r.id, live: scores[i] })) };
    }
    case "predict": {
      const built = body.senses.map((s) => buildInputs(body.precontext, body.sentence, body.ending, body.homonym, s.meaning, s.example));
      const scores = await scoreLocal(built.map((b) => b[0]), built.map((b) => b[1]));
      const out = { marker: built[0][2], narrative: built[0][0], results: built.map(([n, s], i) => ({ sense: s, score: scores[i], tokens: null })) };
      if (body.explain) {
        const parts = [...splitSentences(body.precontext).map((t) => ["context", t]), ...splitSentences(body.ending).map((t) => ["ending", t])].slice(0, 16);
        const variants = [];
        parts.forEach((_, i) => {
          const keep = (kind) => parts.filter(([k], j) => k === kind && j !== i).map(([, t]) => t).join(" ");
          body.senses.forEach((s) => variants.push(buildInputs(keep("context"), body.sentence, keep("ending"), body.homonym, s.meaning, s.example)));
        });
        const without = variants.length ? await scoreLocal(variants.map((b) => b[0]), variants.map((b) => b[1]),
          (done, total) => { local.stage = `Explaining: ${done} / ${total} variants`; }) : [];
        const n = body.senses.length;
        out.explanation = parts.map(([kind, text], i) => ({ part: kind, text, effect: scores.map((b, j) => b - without[i * n + j]) }));
      }
      return out;
    }
    default:
      throw new Error(`unknown route ${url.pathname}`);
  }
}
