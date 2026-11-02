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

async function api(path, body) {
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

// ---------------------------------------------------------------- 1–5 scale
const pos = (v) => `${((Math.min(5, Math.max(1, v)) - 1) / 4) * 100}%`;
function scale({ gold, band, pred, live }) {
  const box = el("div", { class: "scale" }, el("div", { class: "scale-track" }));
  if (gold !== undefined && gold !== null) {
    const lo = Math.max(1, gold - band), hi = Math.min(5, gold + band);
    box.append(el("div", { class: "scale-band", style: `left:${pos(lo)};width:calc(${pos(hi)} - ${pos(lo)})` }));
    box.append(el("div", { class: "scale-gold", style: `left:${pos(gold)}` }));
  }
  if (pred !== undefined && pred !== null) box.append(el("div", { class: "scale-pred", style: `left:${pos(pred)}` }));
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
$$(".tab").forEach((tab) => tab.addEventListener("click", () => {
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
  $$(".panel").forEach((panel) => { panel.hidden = panel.id !== `tab-${tab.dataset.tab}`; });
  if (tab.dataset.tab === "explore" && !exploreLoaded) loadSetups();
  if (tab.dataset.tab === "results" && !resultsLoaded) loadResults();
}));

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

function updateRateButton() {
  const button = $("#btn-rate");
  button.disabled = !modelReady;
  $("#rate-hint").textContent = modelReady ? "" : "Waiting for the model to load…";
}

$("#btn-add-sense").addEventListener("click", () => addSense());
$("#btn-clear").addEventListener("click", () => { exampleGold = null; setForm({}); });
$("#btn-example").addEventListener("click", async () => {
  try {
    const ex = await api("/api/example?split=test");
    setForm(ex);
    exampleGold = ex.senses.map((s) => ({ average: s.average, stdev: s.stdev }));
  } catch (error) {
    $("#try-output").replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
});

$("#try-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = {
    homonym: $("#f-homonym").value.trim(),
    precontext: $("#f-precontext").value.trim(),
    sentence: $("#f-sentence").value.trim(),
    ending: $("#f-ending").value.trim(),
    senses: $$(".sense", senseBox).map((card) => ({ meaning: $(".s-meaning", card).value.trim(), example: $(".s-example", card).value.trim() }))
      .filter((s) => s.meaning),
  };
  const out = $("#try-output");
  if (!body.senses.length) { out.replaceChildren(el("div", { class: "error-box", text: "Add at least one meaning." })); return; }
  const gold = exampleGold;
  out.replaceChildren(el("p", {}, el("span", { class: "spinner" }), " Scoring…"));
  try {
    const res = await api("/api/predict", body);
    renderPrediction(res, body, gold);
  } catch (error) {
    out.replaceChildren(el("div", { class: "error-box", text: error.message }));
  }
});

function renderPrediction(res, body, gold) {
  const out = $("#try-output");
  const parts = [el("h2", { text: "Plausibility ratings" })];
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
        el("div", { class: "result-sense" }, `${"ABCD"[i]}. ${sense.meaning}`, sense.example ? el("small", { text: `e.g. “${sense.example}”` }) : null),
        el("div", { class: "score" }, r.score.toFixed(2), el("small", { text: " / 5" }))),
      scale({ pred: r.score, gold: g ? g.average : null, band: g ? Math.max(g.stdev, 1) : 0 }),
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
    ...res.results.map((r) => el("pre", {}, ...markerText(res.narrative), "\n[SEP] ", r.sense, `   (${r.tokens} tokens)`))));
  out.replaceChildren(...parts);
}

// ================================================================= EXPLORE
let exploreLoaded = false, split = "test", currentSetup = null, searchTimer = null, meta = null;

$$(".seg-btn").forEach((b) => b.addEventListener("click", () => {
  split = b.dataset.split;
  $$(".seg-btn").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  currentSetup = null;
  loadSetups();
}));
$("#search").addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(loadSetups, 200); });

async function loadSetups() {
  exploreLoaded = true;
  const list = $("#setup-list");
  try {
    meta = meta || await api("/api/meta");
    const q = encodeURIComponent($("#search").value);
    const setups = await api(`/api/setups?split=${split}&q=${q}`);
    const info = meta[split];
    $("#list-meta").textContent = `${setups.length} of ${info.setups} setups · ${info.rows} rows · saved predictions: ${info.saved_source}`;
    list.replaceChildren(...setups.map((s) => el("li", {},
      el("button", { class: "setup-item", "data-setup": s.setup_id, "aria-current": String(s.setup_id === currentSetup), onclick: () => openSetup(s.setup_id) },
        el("span", { class: "w", text: s.homonym }),
        s.hits !== null ? el("span", { class: "badge", title: "rows within the Acc@SD tolerance", text: `${s.hits}/6` }) : null,
        el("span", { class: "s", text: s.sentence })))));
    if (!currentSetup && setups.length) openSetup(setups[0].setup_id);
  } catch (error) {
    list.replaceChildren(el("li", { class: "error-box", text: error.message }));
  }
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
      liveButton),
    el("p", { class: "context" }, data.precontext, " ", ...highlight(data.sentence, data.homonym)),
    split === "dev" ? el("p", { class: "note", text: "Saved dev predictions come from the three selection runs, which never saw dev. The live model was refit on train+dev, so its dev scores are in-sample and look better than they would on new data." })
      : el("p", { class: "note", text: "Saved test predictions are the locked one-shot test run (after setup-mean calibration). Live scores are raw model outputs, so they can differ by a small per-setup shift." }),
    el("div", { class: "legend" },
      el("span", {}, el("i", { class: "k-band" }), "human average ± max(SD, 1)"),
      el("span", {}, el("i", { class: "k-gold" }), "human average"),
      el("span", {}, el("i", { class: "k-pred" }), "saved prediction"),
      live ? el("span", {}, el("i", { class: "k-live" }), "live score") : null),
    el("div", { class: "stories" }, data.stories.map((story) => el("div", { class: "story" },
      el("p", { class: "story-ending" },
        el("span", { class: "kind", text: story.ending ? "Ending" : "Open-ended" }),
        story.ending || "No ending: the story stops after the ambiguous sentence."),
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
    chartArms(r);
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
  $("#kpis").replaceChildren(...tiles.map(([label, value, note]) => el("div", { class: "card kpi" },
    el("div", { class: "k-label", text: label }), el("div", { class: "k-value", text: value }), el("div", { class: "k-note", text: note }))));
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

// ---------------------------------------------------------------- boot
setForm({});
pollStatus();
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (resultsLoaded) { resultsLoaded = false; loadResults(); } });
