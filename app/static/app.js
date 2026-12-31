"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const pct = (v, digits = 0) => v == null ? "none" : `${(100 * v).toFixed(digits)} %`;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const [INK, GRAPHITE, PEN_A, PEN_B, RULE, PAPER] = ["--ink", "--graphite", "--pen-a", "--pen-b", "--rule", "--paper"].map(css);
const FIGURE = css("--figure"), TEXT = css("--text");
const SIZE = 8192; // samples kept for drawing

let ws, options, ready = null, playing = false, finished = false, voice = false, live = false;
let shown = [], ring = [], newest = 0, oldest = 0, edge = 0, sfreq = 128, marks = [], evidence = [], decisions = [], onsets = [];
let latency = [], part = 0;

const send = (command, more = {}) => ws && ws.readyState === 1 && ws.send(JSON.stringify({ command, ...more }));
function fail(text) { $("error").textContent = text; $("error").hidden = !text; }

/* ---------- connection ---------- */
async function start() {
  options = await (await fetch("/api/options")).json();
  $("banner").textContent = options.banner;
  $("condition").append(...Object.entries(options.conditions).map(([v, t]) => new Option(t, v)), new Option("Live LSL stream (signal only)", "lsl"));
  $("setup").append(...Object.entries(options.setups).map(([v, t]) => new Option(t, v)));
  $("speed").append(...options.speeds.map((s) => new Option(`${s}×`, s)));
  $("nf-condition").append(...Object.entries(options.nf_conditions).map(([v, t]) => new Option(t, v)));
  $("sham-note").textContent = options.sham_note;
  fillSubjects();
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = open;
  ws.onmessage = (e) => { const m = JSON.parse(e.data); (handlers[m.type] || (() => {}))(m); };
  ws.onclose = () => { setPlaying(false); $("play").disabled = true; fail("The local server has stopped. Start it with “uv run python -m app”, then reload this page."); };
}
function fillSubjects() {
  $("subject").replaceChildren(...(options.subjects[$("condition").value] || []).map((s) => new Option(s, s)));
}
function settings() {
  return { condition: $("condition").value, subject: +$("subject").value, setup: $("setup").value, session: +$("session").value || null,
           threshold: $("threshold").value, speed: +$("speed").value };
}
function open() {
  fail(""); setPlaying(false); $("play").disabled = $("restart").disabled = true;
  live = $("condition").value === "lsl";
  $("lsl-label").hidden = !live;
  for (const id of ["subject", "session", "setup", "threshold", "speed"]) $(id).disabled = live;
  if (live) { send("lsl_list"); $("source-line").textContent = "Looking for LSL streams on this network."; return; }
  $("source-line").textContent = "Filtering the recording and training the decoder.";
  send("open", { ...settings(), shown: $("setup").value === "shown" ? shown : [] });
}

/* ---------- messages ---------- */
const handlers = {
  ready(m) {
    ready = m; part = 0; shown = m.shown; sfreq = m.sfreq;
    const s = $("session").value;
    $("session").replaceChildren(...m.sessions.map((v) => new Option(v, v)));
    if (m.sessions.includes(+s)) $("session").value = s;
    $("caution").hidden = !m.total.near_chance;
    $("caution").textContent = `This decoder is not clearly better than guessing for participant ${m.subject}: ${pct(m.total.held_out)} on held-out trials, chance ${pct(m.total.chance)}. `
      + "The certainty values do not mean that a word is correct.";
    drawHead(); drawCalibration(); reliability(0);
  },
  started(m) {
    onsets = m.trials.filter((t) => t.index != null).map((t) => t.index);
    resetSession();
    const r = ready;
    $("source-line").textContent = r.epochs
      ? `Released as separate epochs in shuffled order, so this plays one epoch after another. It is not a continuous recording, and times and rates are those of this playback. ${r.recorded_hz} Hz, causal filter.`
      : `Continuous recording, ${r.recorded_hz} Hz, causal filter 0.5–40 Hz. Session ${m.session} has ${m.rows_expected} trials for this decoder. Other words pass without a prediction.`;
    $("play").disabled = $("restart").disabled = false;
  },
  eeg(m) {
    if (m.reset || ring.length !== shown.length) { ring = shown.map(() => new Float32Array(SIZE).fill(NaN)); oldest = m.first; if (m.reset) newest = m.first; }
    if (m.x.length !== ring.length) return;
    const n = m.x[0]?.length || 0;
    m.x.forEach((row, c) => row.forEach((v, i) => { ring[c][(m.first + i) % SIZE] = v; }));
    newest = Math.max(newest, m.first + n);
    oldest = Math.max(oldest, newest - SIZE);
    if (m.reset) { edge = newest; autoGain(); }
    else latency.push(Date.now() - m.sent_ms), latency = latency.slice(-100);
  },
  shown(m) { shown = m.shown; drawHead(); },
  observation(m) {
    evidence.push({ ...m, at: m.span[1] }); evidence = evidence.slice(-400);
    if (m.count === 1) $("truth").textContent = "";
    setWord(`Look ${m.count} of up to ${m.maximum}`, "waiting");
    bars(m.words, m.posterior); reliability(m.fold);
    if (m.fold !== part) { part = m.fold; drawHead(); }
  },
  decision(m) {
    decisions.push(m);
    const last = evidence.at(-1);
    const first = evidence.findLast((o) => o.sequence === m.sequence && o.count === 1) || last;
    marks.push({ ...m, from: first.span[0], to: last.span[1] }); marks = marks.slice(-60);
    const [a] = m.words.split("/");
    if (m.prediction) {
      setWord(m.prediction, m.prediction === a ? "first" : "second");
      if (voice) say(m.prediction);
    } else setWord("Not sure", "unsure");
    $("truth").textContent = `True word: ${m.truth}. ` + (m.prediction ? (m.correct ? "Correct." : "Wrong.") : "No word was accepted.");
    $("announce").textContent = `${m.prediction || "Not sure"}. ${$("truth").textContent}`;
    drawRows();
  },
  status(m) { totals(m); },
  finished() { finished = true; setPlaying(false); $("source-line").textContent = "End of the recorded trials. Start again, or choose another recording."; },
  lsl_list(m) {
    $("lsl").replaceChildren(...m.names.map((n) => new Option(n, n)));
    $("source-line").textContent = m.names.length ? "Choose a stream." : "No LSL stream found. Start one, then choose this source again.";
    if (m.names.length) send("lsl", { name: $("lsl").value });
  },
  lsl(m) {
    ready = null; shown = m.shown; sfreq = m.sfreq; ring = []; newest = oldest = edge = 0; onsets = []; resetSession(); setPlaying(true);
    ring = shown.map(() => new Float32Array(SIZE).fill(NaN));
    $("caution").hidden = false;
    $("caution").textContent = "LSL input shows signals only. A live stream has no trial times here, so nothing is decoded. This input was tested with a loopback stream, not with an EEG amplifier.";
    $("source-line").textContent = `LSL stream “${m.name}”, ${m.recorded_hz} Hz, ${m.channels.length} channels, causal filter.`;
    $("head").replaceChildren(); $("electrode-line").textContent = ""; $("reliability").textContent = "No decoder is loaded.";
    setWord("No decoding", "waiting"); $("truth").textContent = "";
  },
  export(m) {
    const a = el("a", { href: URL.createObjectURL(new Blob([m.text], { type: m.name.endsWith("csv") ? "text/csv" : "application/json" })), download: m.name });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  },
  error(m) { fail(m.text); if (!ready) $("source-line").textContent = "Nothing is loaded."; },
};

function resetSession() {
  marks = []; evidence = []; decisions = []; finished = false; latency = [];
  setWord("Press play", "waiting"); $("truth").textContent = "The true word shows after each prediction.";
  $("bars").replaceChildren(); drawRows(); totals(null);
}
function setPlaying(v) { playing = v; $("play").textContent = v ? "Pause" : "Play"; }
function setWord(text, state) { $("word").textContent = text; $("word").dataset.state = state; }
function reliability(fold) {
  const p = ready.parts[fold];
  $("reliability").textContent = `This decoder: ${pct(p.held_out)} correct on ${p.n_trials} held-out trials. All parts of this recording: ${pct(ready.total.held_out)}. Chance: ${pct(p.chance)}.`
    + (ready.total.near_chance ? " Certainty does not mean correct." : "");
}
function bars(words, p) {
  $("bars").replaceChildren(...words.map((w, i) => {
    const fill = el("i"); fill.style.width = `${100 * p[i]}%`;
    return el("div", { className: i ? "bar second" : "bar" }, el("b", { textContent: w }), el("span", { className: "track" }, fill), el("output", { textContent: pct(p[i], 1) }));
  }));
}
function fillList(node, rows) { node.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", { textContent: v })])); }
function totals(m) {
  const n = (v, d = 1) => v == null ? "none" : v.toFixed(d);
  const ship = latency.length ? [...latency].sort((a, b) => a - b)[latency.length >> 1] : null;
  fillList($("totals"), [
    ["Recording time", m ? `${n(m.minutes)} min` : "0 min"],
    ["Correct per minute", n(m?.correct_per_min, 2)], ["Wrong per minute", n(m?.wrong_per_min, 2)],
    ["Accepted (coverage)", m && m.finished ? `${m.accepted} of ${m.finished}, ${pct(m.coverage)}` : "none"],
    ["Correct / wrong", m ? `${m.correct} / ${m.wrong}` : "0 / 0"],
    ["Trial start to decision", m?.delay_s ? `${n(m.delay_s, 2)} s` : "none"],
    ["Computing, per chunk", m?.compute_ms ? `${n(m.compute_ms)} ms` : "none"],
    ["Server to page", ship == null ? "none" : `${Math.max(0, ship).toFixed(0)} ms`],
    ["Speed", `${$("speed").value || 1}× recorded time`],
  ]);
}
function drawRows() {
  const keep = decisions.filter((d) => d.prediction || $("show-unsure").checked);
  $("rows").replaceChildren(...(keep.length ? keep.toReversed().map((d) => {
    const time = `${Math.floor(d.at_s / 60)}:${String(Math.floor(d.at_s % 60)).padStart(2, "0")}`;
    const td = (t, c = "") => el("td", { textContent: t, className: c });
    return el("tr", { className: d.prediction ? "" : "unsure" }, td(time, "number"), td(d.prediction || "not sure"), td(d.truth),
      td(d.prediction ? (d.correct ? "correct" : "wrong") : "not accepted", d.prediction ? (d.correct ? "right" : "wrong") : ""),
      td(pct(d.confidence, 1), "number"), td(d.observations, "number"), td(`${pct(d.decoder_held_out)}, chance ${pct(d.chance)}`, "number"));
  }) : [el("tr", { className: "empty" }, el("td", { colSpan: 7, textContent: "No predictions yet. Press play." }))]));
}
function say(word) {
  const u = new SpeechSynthesisUtterance(word);
  u.lang = $("condition").value === "bcic" ? "en-US" : "es-ES";
  speechSynthesis.speak(u);
}

/* ---------- electrode map ---------- */
function drawHead() {
  if (!ready) return;
  const used = new Set(ready.parts[part].channels), current = document.activeElement?.dataset?.site;
  const head = $("head"), stop = current || shown[0] || ready.channels[0];
  head.replaceChildren(...ready.channels.map((c, i) => {
    const [x, y] = ready.positions[i], b = el("button", { type: "button", className: used.has(c) ? "site used" : "site", title: c });
    b.dataset.site = c; b.tabIndex = c === stop ? 0 : -1;
    b.setAttribute("aria-label", used.has(c) ? `${c}, used by the decoder` : c);
    b.setAttribute("aria-pressed", shown.includes(c));
    b.style.left = `${50 + 37 * x}%`; b.style.top = `${50 - 37 * y}%`;
    return b;
  }));
  if (current) head.querySelector(`[data-site="${CSS.escape(current)}"]`)?.focus();
  $("electrode-line").textContent = `On the chart: ${shown.join(", ")}. Up to ${options.max_shown}.`;
}
$("head").addEventListener("click", (e) => {
  const c = e.target.dataset.site; if (!c) return;
  const next = shown.includes(c) ? shown.filter((s) => s !== c) : [...shown, c];
  if (next.length < 1) return;
  if (next.length > options.max_shown) return fail(`The chart shows up to ${options.max_shown} electrodes. Hide one first.`);
  fail(""); send("show", { channels: next });
});
$("head").addEventListener("keydown", (e) => {
  const c = e.target.dataset.site, dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
  if (!c || !dir) return;
  e.preventDefault();
  const at = ready.positions[ready.channels.indexOf(c)];
  let best = null, cost = Infinity;
  ready.positions.forEach((p, i) => {
    const dx = p[0] - at[0], dy = p[1] - at[1], along = dx * dir[0] + dy * dir[1], across = Math.abs(dx * dir[1]) + Math.abs(dy * dir[0]);
    if (along > 0.01 && along + 2 * across < cost) { cost = along + 2 * across; best = ready.channels[i]; }
  });
  if (best) { const b = $("head").querySelector(`[data-site="${CSS.escape(best)}"]`); e.target.tabIndex = -1; b.tabIndex = 0; b.focus(); }
});

/* ---------- chart ---------- */
function fit(canvas) {
  const ratio = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
  const g = canvas.getContext("2d"); g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
}
function autoGain() {
  const sd = ring.map((r) => { const v = r.filter(Number.isFinite); const m = v.reduce((a, b) => a + b, 0) / (v.length || 1); return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length || 1)); }).sort((a, b) => a - b);
  const want = 5 * (sd[sd.length >> 1] || 10);
  $("gain").value = [20, 50, 100, 200, 500].find((g) => g >= want) || 500;
}
function draw() {
  requestAnimationFrame(draw);
  if ($("view-replay").hidden || !ring.length) return;
  const [g, w, h] = fit($("chart"));
  const seconds = (w < 600 ? 5 : 10) * (+$("speed").value >= 4 && !live ? 2 : 1), span = seconds * sfreq;
  edge += (newest - edge) * 0.3;
  // Reduced motion: the pen writes across a still page, and the page changes when it is full.
  const right = calm.matches ? Math.ceil(newest / span) * span : edge;
  const left = right - span, gutter = w < 600 ? 44 : 60, X = (i) => gutter + (i - left) / span * (w - gutter - 8);
  const lane = h * 0.27, top = 26, eegH = h - lane - top - 10, rowH = eegH / shown.length, gain = +$("gain").value;

  g.strokeStyle = RULE; g.lineWidth = 1; g.beginPath();
  for (let s = Math.ceil(left / sfreq * 5); s <= right / sfreq * 5; s++) { const x = Math.round(X(s * sfreq / 5)) + .5; if (x < gutter) continue; g.moveTo(x, s % 5 ? h - lane + 4 : 0); g.lineTo(x, s % 5 ? h - lane + 8 : h); }
  g.stroke();

  g.save(); g.beginPath(); g.rect(gutter, 0, w - gutter, h); g.clip();
  for (const m of marks) {
    if (m.to < left || m.from > right) continue;
    const x0 = X(m.from), x1 = X(m.to), [a] = m.words.split("/");
    g.fillStyle = m.prediction ? (m.prediction === a ? PEN_A : PEN_B) : GRAPHITE;
    g.globalAlpha = .07; g.fillRect(x0, 0, x1 - x0, h); g.globalAlpha = 1;
    g.fillRect(x0, 0, x1 - x0, 3);
  }
  if (!live) { g.strokeStyle = GRAPHITE; g.setLineDash([3, 3]); g.beginPath(); for (const o of onsets) if (o > left && o <= newest) { g.moveTo(X(o), top); g.lineTo(X(o), h - lane); } g.stroke(); g.setLineDash([]); }
  g.strokeStyle = INK; g.lineWidth = 1.1; g.lineJoin = "round";
  const from = Math.max(oldest, Math.floor(left) - 1, newest - SIZE + 1);
  ring.forEach((r, c) => {
    const mid = top + rowH * (c + .5); g.beginPath(); let pen = false;
    for (let i = from; i < newest; i++) { const v = r[((i % SIZE) + SIZE) % SIZE]; if (!Number.isFinite(v)) { pen = false; continue; } const y = mid - v / gain * rowH; pen ? g.lineTo(X(i), y) : g.moveTo(X(i), y); pen = true; }
    g.stroke();
  });
  g.font = `600 14px ${TEXT}`; g.textAlign = "left"; g.textBaseline = "middle";
  for (const m of marks) { // on top of the traces, with paper behind the text
    if (m.to < left || m.from > right) continue;
    const text = m.prediction ? `${m.prediction} ${m.correct ? "✓" : `✗ was ${m.truth}`}` : `not sure, was ${m.truth}`, x = X(m.from) + 1;
    g.fillStyle = PAPER; g.fillRect(x, 5, g.measureText(text).width + 8, 20);
    g.fillStyle = m.prediction ? (m.prediction === m.words.split("/")[0] ? PEN_A : PEN_B) : GRAPHITE; g.fillText(text, x + 4, 15);
  }
  g.restore();

  g.fillStyle = INK; g.font = `12px ${TEXT}`; g.textAlign = "right"; g.textBaseline = "middle";
  shown.forEach((c, i) => g.fillText(c, gutter - 8, top + rowH * (i + .5)));
  if (!live) drawEvidence(g, X, left, right, gutter, w, h - lane + 14, h - 8);
}
function drawEvidence(g, X, left, right, gutter, w, y0, y1) {
  const last = evidence.at(-1); // one part at a time: words and thresholds differ between parts
  const seen = evidence.filter((o) => o.at > left - 5 * sfreq && o.span[0] <= right && o.fold === last.fold);
  const fold = ready?.parts[last?.fold ?? 0]; if (!fold) return;
  const limit = last ? last.threshold : ($("threshold").value === "trained" ? fold.threshold : +$("threshold").value), words = last ? last.words : fold.words;
  const half = Math.min(.5, 1.5 * Math.max(limit - .5, .0005, ...seen.map((o) => Math.abs(o.posterior[0] - .5))));
  const Y = (p) => (y0 + y1) / 2 - (p - .5) / half * (y1 - y0) / 2, digits = half < .02 ? 2 : half < .1 ? 1 : 0;
  g.strokeStyle = GRAPHITE; g.lineWidth = 1; g.beginPath(); g.moveTo(0, y0 - 8.5); g.lineTo(w, y0 - 8.5); g.moveTo(gutter, Y(.5)); g.lineTo(w, Y(.5)); g.stroke();
  g.font = `12px ${TEXT}`; g.textBaseline = "middle"; g.textAlign = "right"; g.fillStyle = GRAPHITE; if (Y(.5) - Y(limit) > 15) g.fillText("50 %", gutter - 4, Y(.5));
  for (const [p, color, word] of [[limit, PEN_A, words[0]], [1 - limit, PEN_B, words[1]]]) {
    g.strokeStyle = g.fillStyle = color; g.setLineDash([7, 4]); g.beginPath(); g.moveTo(gutter, Y(p)); g.lineTo(w, Y(p)); g.stroke(); g.setLineDash([]);
    g.textAlign = "right"; g.fillText(pct(limit, digits), gutter - 4, Y(p));
    g.textAlign = "left"; g.textBaseline = p > .5 ? "bottom" : "top"; g.fillText(`accept “${word}”`, gutter + 6, Y(p) + (p > .5 ? -2 : 3)); g.textBaseline = "middle";
  }
  g.save(); g.beginPath(); g.rect(gutter, y0 - 8, w - gutter, y1 - y0 + 16); g.clip();
  let path = null; g.strokeStyle = g.fillStyle = INK; g.lineWidth = 2;
  for (const o of seen) {
    const x = X(o.at), y = Y(o.posterior[0]);
    const begin = path && path.sequence === o.sequence ? path : { x: X(o.span[0]), y: Y(.5) };
    g.beginPath(); g.moveTo(begin.x, begin.y); g.lineTo(x, y); g.stroke();
    g.beginPath(); g.arc(x, y, 3.5, 0, 7); g.fill();
    path = { sequence: o.sequence, x, y };
  }
  g.restore();
}

/* ---------- calibration view ---------- */
function drawCalibration() {
  const m = ready, person = m.parts[0].origin;
  $("cal-title").textContent = `Participant ${m.subject}, ${options.conditions[m.condition]}`;
  $("cal-text").textContent = `Held-out score, mean of all parts: ${pct(m.total.held_out, 1)}. Chance: ${pct(m.total.chance)}. `
    + (m.total.near_chance ? `A score up to ${pct(m.total.limit)} can come from guessing with ${m.total.n_cues} independent cues.` : `Guessing gives up to ${pct(m.total.limit)} in 95 of 100 tests with ${m.total.n_cues} independent cues.`)
    + ` Decoder: ${person}.`;
  $("cal-note").textContent = "The inner score comes from training trials only. It chooses and calibrates the decoder, so it can be too high. The held-out score comes from trials that the decoder never used. "
    + "Training and replay both use the causal filter. "
    + (m.setup === "shown" ? "You chose these electrodes. If you try several sets and keep the best, its held-out score is too high." : "");
  $("cal-rows").replaceChildren(...m.parts.map((p, i) => {
    const td = (t, c = "") => el("td", { textContent: t, className: c });
    return el("tr", {}, td(i + 1, "number"), td(p.words.join(" / ")), td(p.band === "broad" ? "4–40 Hz" : p.band), td(p.channels.length > 20 ? `${p.channels.length} electrodes` : p.channels.join(", "), "sites"),
      td(`${pct(p.inner, 1)} (SD ${(100 * p.inner_sd).toFixed(1)})`, "number"), td(pct(p.held_out, 1), "number"), td(p.n_trials, "number"));
  }));
  drawScores();
}
function drawScores() {
  if (!ready || $("view-calibration").hidden) return;
  const [g, w, h] = fit($("cal-chart")), n = ready.parts.length, left = 64, top = 34, bottom = h - 34;
  const Y = (p) => bottom - (p - .2) / .8 * (bottom - top), X = (i) => left + (i + .5) * (w - left - 16) / n;
  g.font = `13px ${TEXT}`; g.textBaseline = "middle"; g.lineWidth = 1;
  for (const p of [.25, .5, .75, 1]) { g.strokeStyle = p === .5 ? INK : RULE; g.fillStyle = GRAPHITE; g.textAlign = "right"; g.fillText(pct(p), left - 10, Y(p)); g.beginPath(); g.moveTo(left, Y(p)); g.lineTo(w - 8, Y(p)); g.stroke(); }
  g.textAlign = "left"; g.fillStyle = INK; g.fillText("chance", left + 4, Y(.5) - 9);
  ready.parts.forEach((p, i) => {
    g.strokeStyle = GRAPHITE; g.beginPath(); g.moveTo(X(i), Y(p.inner)); g.lineTo(X(i), Y(p.held_out)); g.stroke();
    g.fillStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc(X(i), Y(p.inner), 6, 0, 7); g.fill(); g.stroke(); g.lineWidth = 1;
    g.fillStyle = PEN_A; g.beginPath(); g.arc(X(i), Y(p.held_out), 6, 0, 7); g.fill();
    g.fillStyle = INK; g.textAlign = "center"; g.fillText(`Part ${i + 1}`, X(i), h - 14);
  });
  g.strokeStyle = GRAPHITE; g.lineWidth = 2; g.beginPath(); g.arc(left + 6, 14, 6, 0, 7); g.stroke();
  g.textAlign = "left"; g.fillText("inner score", left + 20, 14); g.fillStyle = PEN_A; g.beginPath(); g.arc(left + 116, 14, 6, 0, 7); g.fill(); g.fillStyle = INK; g.fillText("held-out score", left + 130, 14);
}

/* ---------- practice view ---------- */
const poly = (n, turn = -90, r = 40) => Array.from({ length: n }, (_, i) => { const a = (turn + 360 * i / n) * Math.PI / 180; return `${50 + r * Math.cos(a)},${50 + r * Math.sin(a)}`; }).join(" ");
const star = Array.from({ length: 10 }, (_, i) => { const a = (-90 + 36 * i) * Math.PI / 180, r = i % 2 ? 18 : 42; return `${50 + r * Math.cos(a)},${50 + r * Math.sin(a)}`; }).join(" ");
const SHAPES = {
  circle: `<circle cx="50" cy="50" r="36"/>`, square: `<rect x="18" y="18" width="64" height="64"/>`, triangle: `<polygon points="${poly(3, -90, 46)}"/>`,
  diamond: `<polygon points="${poly(4, -90, 45)}"/>`, star: `<polygon points="${star}"/>`, cross: `<path d="M38 12h24v26h26v24H62v26H38V62H12V38h26z"/>`,
  pentagon: `<polygon points="${poly(5)}"/>`, hexagon: `<polygon points="${poly(6)}"/>`, ring: `<circle cx="50" cy="50" r="30" fill="none" stroke="#fff" stroke-width="14"/>`,
};
const svg = (inside) => `<svg viewBox="0 0 100 100" fill="#fff" aria-hidden="true">${inside}</svg>`;
const goRing = (v) => svg(`<circle cx="50" cy="50" r="42" fill="none" stroke="#fff" stroke-width="3"/>` + (v == null ? "" :
  `<circle cx="50" cy="50" r="${(38 * v).toFixed(1)}" fill="#f3c64b"/><circle cx="50" cy="50" r="19" fill="none" stroke="#14222b" stroke-width="1.5" stroke-dasharray="3 3"/>`));
let blocks = [];
Object.assign(handlers, {
  nf_ready(m) {
    blocks = []; for (const r of m.schedule) { (blocks[r.block - 1] ??= { phase: r.phase, right: 0, n: 0 }); }
    $("nf-file").textContent = `Decoder channels: ${m.decoder_channels.join(", ")}. Recorded as controls only: ${m.channels.filter((c) => !m.decoder_channels.includes(c)).join(", ")}.`;
    fillList($("nf-totals"), [["Symbol predicts word", `${pct(m.balance.symbol)} above chance`], ["Delay predicts word", `${pct(m.balance.delay_s)} above chance`]]);
    drawBlocks(0);
  },
  nf_block(m) {
    drawBlocks(m.block); $("nf-status").textContent = `Simulation. Block ${m.block} of ${m.of}, ${m.phase}, ${m.trials} trials.`;
    $("stage").innerHTML = `<div><p>In this block</p><div class="map">${m.mapping.split(" ").map((p) => { const [s, word] = p.split("="); return `<div>${svg(SHAPES[s])}${word}</div>`; }).join("")}</div></div>`;
  },
  nf_cue(m) { $("stage").innerHTML = svg(SHAPES[m.symbol]); },
  nf_wait() { $("stage").innerHTML = svg(`<path d="M50 42v16M42 50h16" stroke="#fff" stroke-width="2"/>`); },
  nf_go() { $("stage").innerHTML = goRing(null); },
  nf_feedback(m) { $("stage").innerHTML = goRing(m.value); },
  nf_trial(m) {
    const r = m.row, b = blocks[r.block - 1]; $("stage").innerHTML = "";
    if (r.kind === "imagery" && r.correct != null) { b.n++; b.right += r.correct; }
    drawBlocks(r.block);
  },
  nf_end(m) {
    const s = m.summary, line = (v) => v.accuracy == null ? "none" : `${pct(v.accuracy)} of ${v.n}`;
    $("stage").innerHTML = "<p>End of the simulated session.</p>"; $("nf-status").textContent = "Simulation. The session has ended.";
    fillList($("nf-totals"), [["Training trials", line(s.training)], ["New symbols (test)", line(s.held_out_mapping)], ["Cue only, no imagery", line(s.cue_only)],
      ["Eye and muscle channels only", line(s.eye_and_muscle_only)], ["Chance", pct(s.chance)], ["Classifier updates", s.updates]]);
  },
  nf_saved(m) { $("nf-file").textContent = `Log saved: data/derived/neurofeedback/${m.file}`; },
});
function drawBlocks(now) {
  $("blocks").replaceChildren(...blocks.map((b, i) => { const li = el("li", {}, el("strong", { textContent: b.n ? `${b.right} of ${b.n}` : `Block ${i + 1}` }), b.phase); if (i + 1 === now) li.setAttribute("aria-current", "true"); return li; }));
}

/* ---------- controls ---------- */
function view(name) {
  for (const v of ["replay", "calibration", "practice"]) {
    const on = v === name; $(`view-${v}`).hidden = !on;
    $(`tab-${v}`).setAttribute("aria-selected", on); $(`tab-${v}`).tabIndex = on ? 0 : -1;
  }
  if (name !== "replay" && playing && !live) togglePlay();
  drawScores();
}
const tabs = [...document.querySelectorAll("[role=tab]")];
tabs.forEach((t, i) => {
  t.onclick = () => view(t.id.slice(4));
  t.onkeydown = (e) => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { const n = tabs[(i + d + tabs.length) % tabs.length]; n.focus(); n.click(); } };
});
function togglePlay() {
  if ($("play").disabled || live) return;
  if (finished) { send("restart", settings()); setPlaying(false); return; }
  setPlaying(!playing); send("pause", { value: !playing });
  if (playing && !decisions.length) setWord("Listening", "waiting");
}
$("play").onclick = togglePlay;
$("restart").onclick = () => { setPlaying(false); send("restart", settings()); };
$("condition").onchange = () => { fillSubjects(); if ($("setup").value === "shown") $("setup").value = "personal"; $("session").replaceChildren(); open(); };
$("subject").onchange = open;
$("setup").onchange = open;
$("session").onchange = () => { setPlaying(false); send("restart", settings()); };
$("lsl").onchange = () => send("lsl", { name: $("lsl").value });
$("threshold").onchange = () => send("threshold", { value: $("threshold").value });
$("speed").onchange = () => { send("speed", { value: +$("speed").value }); };
$("decode-shown").onclick = () => { $("setup").value = "shown"; open(); };
$("show-unsure").onchange = drawRows;
$("speak").onclick = () => { voice = !voice; $("speak").textContent = voice ? "Voice on" : "Voice off"; $("speak").setAttribute("aria-pressed", voice); if (!voice) speechSynthesis.cancel(); };
document.querySelectorAll("[data-export]").forEach((b) => { b.onclick = () => send("export", { kind: b.dataset.export, what: b.dataset.what }); });
document.addEventListener("keydown", (e) => { if (e.key === " " && e.target === document.body && !$("view-replay").hidden) { e.preventDefault(); togglePlay(); } });
$("controls").onsubmit = (e) => e.preventDefault();
$("nf-condition").onchange = () => { const sham = $("nf-condition").value === "sham"; $("sham-note").hidden = $("sham-check").hidden = !sham; };
$("nf-form").onsubmit = (e) => {
  e.preventDefault(); fail("");
  const data = Object.fromEntries([...new FormData(e.target)].filter(([, v]) => v !== "").map(([k, v]) => [k, v === "on" ? true : isNaN(v) ? v : +v]));
  $("play").disabled = true; ready = null; // the practice session replaces the replay on this connection
  send("practice", data);
};
$("nf-stop").onclick = () => { send("stop"); $("nf-status").textContent = "Stopped."; };
$("tab-replay").addEventListener("click", () => { if (!ready && !live) open(); });
addEventListener("resize", drawScores);
start().catch((e) => fail(`The page could not start: ${e.message}`));
draw();
