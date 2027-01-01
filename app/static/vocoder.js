"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter((k) => k != null)); return e; };
const svg = (tag, attrs = {}, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text != null) e.textContent = text; return e; };
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const [INK, SOFT, RULE, A, B, GREY] = ["--ink", "--soft", "--rule", "--a", "--b", "--grey"].map(css);
const pct = (v, d = 0) => (v == null ? "none" : `${(100 * v).toFixed(d)}\u00a0%`);
const num = (v, d = 1) => (v == null ? "none" : v.toFixed(d));
const cap = (s) => s[0].toUpperCase() + s.slice(1);

const MODE_TEXT = {
  simulated: "Signals come from a random generator, not from a person. Results show only that the software runs.",
  prerecorded: "Playback of EEG recorded from people in a public data set. Nothing is recorded now.",
  live: "Signals come from a connected amplifier through LSL. No amplifier has been validated with this software.",
};
let C = null, S = null, ws, rec = null, com = null, streams = null, muted = false, log = [], now = {};
const approval = { ethics_reference: "", consent: false, hardware_review: false };  // for the selected participant only
const send = (command, more = {}) => { fail(""); ws.send(JSON.stringify({ command, ...more })); };
function fail(text) { $("error").textContent = text; $("error").hidden = !text; }

/* ---------- connection ---------- */
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws/researcher`);
  ws.onmessage = (e) => { const m = JSON.parse(e.data); (on[m.type] || (() => {}))(m); };
  ws.onclose = () => fail("This page lost its connection. If the local server has stopped, start it with “uv run python -m app”. Then reload this page.");
}
const on = {
  constants(m) { C = m; $("notice").textContent = m.notice; },
  state(m) { S = m; render(); if (m.decoder_error) fail(m.decoder_error); },
  error(m) { fail(m.text); },
  progress(m) { activity(`${m.text}.`); },
  streams(m) { streams = m.streams; render(); },
  recording(m) { rec = { ...m, done: 0, counts: {}, rejected: 0, windows: 0 }; signals.reset(); activity(""); buildStage(); },
  screen(m) { now = m; if (rec) drawStage(); },
  samples(m) { signals.add(m); },
  window(m) { if (rec) { rec.windows += 1; rec.rejected += m.rejected; if (m.rejected) signals.mark(); rec.target = m.target; drawStage(); } },
  trial(m) { if (rec) { rec.done = m.done; rec.counts[m.kind] ??= {}; rec.counts[m.kind][m.word] = (rec.counts[m.kind][m.word] || 0) + 1; rec.last = m; drawStage(); } },
  saved(m) { rec = null; activity(m.complete ? `Session complete: ${m.trials} trials stored.` : `Recording stopped after ${m.trials} trials. It is kept apart and is not used.`, true); },
  communicating(m) { com = m; log = []; signals.reset(); activity(""); drawLog(); buildWords(); drawDecode(null); },
  decode(m) { if (m.rejected) signals.mark(); drawDecode(m); },
  attempt(m) { log.unshift({ ...m, output: m.word ? "waiting" : null }); drawLog(); },
  speak(m) { speak(m); },
  spoken(m) { const r = log.find((x) => x.number === m.number); if (r) { r.output = m.state; drawLog(); } },
};
function activity(text, keep = false) { $("activity").textContent = text; $("activity").hidden = !text; activity.keep = keep; }

/* ---------- speech output ---------- */
function speak(m) {
  const report = (state) => ws.send(JSON.stringify({ command: "spoken", number: m.number, state }));
  if (muted) return report("muted");
  if (!("speechSynthesis" in window)) return report("not available");
  const u = new SpeechSynthesisUtterance(m.word);
  if (S.mode === "prerecorded") u.lang = "es-ES";
  u.onstart = () => report("speaking");
  u.onend = () => report("spoken");
  u.onerror = (e) => report(e.error === "not-allowed" ? "blocked" : "failed");
  speechSynthesis.speak(u);
}

/* ---------- signals ---------- */
const signals = {
  size: 250 * 8, data: [], newest: 0, marks: [],
  reset() { this.data = Array.from({ length: 12 }, () => new Float32Array(this.size).fill(NaN)); this.newest = 0; this.marks = []; },
  add(m) {
    [...m.eeg, ...m.aux].forEach((row, c) => row.forEach((v, i) => { this.data[c][(m.first + i) % this.size] = v; }));
    this.newest = m.first + m.eeg[0].length;
  },
  mark() { this.marks.push(this.newest); this.marks = this.marks.slice(-40); },
  draw(canvas, rows, names, height, limits) {
    const r = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w) return;
    if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) { canvas.width = Math.round(w * r); canvas.height = Math.round(h * r); }
    const g = canvas.getContext("2d"), left = 50, bottom = 20, wide = w - left, row = (h - bottom) / rows.length;
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h); g.font = `12px ${css("--text")}`;
    const end = this.newest, start = end - this.size, x = (s) => left + ((s - start) / this.size) * wide;
    g.fillStyle = GREY;
    for (const m of this.marks) if (m > start) { const a = Math.max(left, x(m - 250)); g.fillRect(a, 0, x(m) - a, h - bottom); }
    g.strokeStyle = RULE; g.fillStyle = SOFT; g.lineWidth = 1; g.textAlign = "center";
    for (let s = Math.ceil(Math.max(start, 0) / 250) * 250; s <= end; s += 250) { g.beginPath(); g.moveTo(x(s), 0); g.lineTo(x(s), h - bottom); g.stroke(); if (x(s) < w - 12 && x(s) > left + 8) g.fillText(`${s / 250} s`, x(s), h - 5); }
    g.textAlign = "left";
    rows.forEach((c, k) => {
      const y0 = row * (k + .5), scale = row / height[k];
      g.fillStyle = INK; g.fillText(names[k], 0, y0 + 4);
      g.save(); g.beginPath(); g.rect(left, row * k - 2, wide, row + 4); g.clip();
      g.strokeStyle = INK; g.lineWidth = 1; g.beginPath();
      let pen = false;
      for (let s = Math.max(start, 0); s < end; s++) { const v = this.data[c]?.[s % this.size]; if (Number.isNaN(v) || v == null) { pen = false; continue; } const y = y0 - v * scale; pen ? g.lineTo(x(s), y) : g.moveTo(x(s), y); pen = true; }
      g.stroke(); g.restore();
    });
  },
};
signals.reset();
function frame() {
  for (const [id, aux] of [["com-eeg", false], ["com-aux", true], ["rec-eeg", false], ["rec-aux", true]]) {
    const c = $(id);
    if (C && c && c.offsetParent) aux ? signals.draw(c, [8, 9, 10, 11], C.aux, [300, 300, 120, 120]) : signals.draw(c, [0, 1, 2, 3, 4, 5, 6, 7], C.channels, Array(8).fill(60));
  }
  requestAnimationFrame(frame);
}

/* ---------- pages ---------- */
function page() {
  const name = location.hash.slice(1) || "overview";
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== name;
  for (const a of document.querySelectorAll("#nav a")) a.getAttribute("href") === `#${name}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
}
addEventListener("hashchange", () => { page(); scrollTo(0, 0); });

const person = () => S.participants.find((p) => p.id === S.participant);
const list = (rows) => rows.flatMap(([k, v]) => [el("dt", { textContent: k }), el("dd", {}, v)]);
const table = (head, rows, cls = "") => el("div", { className: "scroll" }, el("table", { className: cls }, el("thead", {}, el("tr", {}, ...head.map((h) => el("th", typeof h === "string" ? { textContent: h } : { textContent: h[0], className: "n" })))), el("tbody", {}, ...rows)));
const row = (cells, cls = "") => el("tr", { className: cls }, ...cells.map((c) => (Array.isArray(c) ? el("td", { className: "n" }, c[0]) : el("td", {}, c))));
const button = (text, onclick, props = {}) => el("button", { type: "button", textContent: text, onclick, ...props });
const select = (options, value, onchange) => { const s = el("select", { onchange: () => onchange?.(s.value) }, ...options.map(([v, t]) => new Option(t, v))); if (value != null) s.value = value; return s; };

function render() {
  const strip = $("mode-strip");
  strip.dataset.mode = S.mode;
  strip.replaceChildren(el("b", { textContent: S.modes[S.mode] }), MODE_TEXT[S.mode]);
  $("mode").replaceChildren(...Object.entries(S.modes).map(([v, t]) => new Option(t, v))); $("mode").value = S.mode;
  $("participant").replaceChildren(...S.participants.map((p) => new Option(p.id, p.id))); $("participant").value = S.participant ?? "";
  $("mode").disabled = $("participant").disabled = !!S.busy;
  if (!S.busy) { rec = null; com = null; }
  if (S.busy && !rec && !com) { activity(`Running: ${S.busy}.`); if (/recording|decoding/.test(S.busy)) $("activity").append(" ", button("Stop", () => send("stop"))); } else if (!activity.keep) activity("");
  activity.keep = false;
  overview(); calibration(); training(); evaluation(); communication(); artifacts();
  for (const d of document.querySelectorAll("[data-record]")) if (!rec) recordForm(d, d.dataset.record);
}

function overview() {
  const p = S.protocol, head = ["Participant", "Group"];
  if (!S.exists) $("study").replaceChildren(el("p", { className: "prose", textContent: S.mode === "prerecorded" ? "No prerecorded data is imported. Run “uv run python -m src.vocoder.recorded” in the project folder." : "No study exists in this mode. Set the candidate words below, then create the study." }));
  else {
    const phases = [["calibration", "Calibration"], ["training", "Training"], ["evaluation", "Evaluation"]].filter(([k]) => p[`${k}_sessions`]);
    const cells = (x, k) => el("span", { title: `${x.done[k]} of ${p[`${k}_sessions`]} complete` }, ...Array.from({ length: p[`${k}_sessions`] }, (_, i) => [el("span", { className: `cell ${i < x.done[k] ? "done" : ""}` }), " "]).flat(), el("span", { className: "soft", textContent: ` ${x.done[k]}/${p[`${k}_sessions`]}` }));
    $("study").replaceChildren(
      table([...head, ...phases.map(([, t]) => t), "Decoder", "Result"], S.participants.map((x) => row([
        button(x.id, () => choose(S.mode, x.id), { disabled: !!S.busy }), x.group ? cap(x.group) : "None", ...phases.map(([k]) => cells(x, k)), x.decoder ? "Ready" : "None", x.evaluated ? "Ready" : "None"], x.id === S.participant ? "current" : "")), "study"),
      el("p", { className: "key", textContent: "Each box is one session. A filled box is a complete session." }));
  }
  const fields = [["trials_per_word", "Trials per word and session"], ["cue_only_per_word", "Cue-only trials per word"], ["cue_s", "Word on screen (s)"], ["imagery_s", "Imagined speech (s)"], ["rest_s", "Rest (s)"], ["participants", "Participants"]];
  const started = S.participants.some((x) => x.done.calibration);
  const locked = started || S.mode === "prerecorded";
  const words = p.words.map((w, i) => el("input", { value: w, required: true, disabled: locked, ariaLabel: `Candidate word ${i + 1}`, size: 9 }));
  const inputs = fields.map(([k, t]) => [k, el("input", { type: "number", step: "any", value: p[k], required: true, disabled: locked }), t]);
  $("setup-form").replaceChildren(
    el("p", { className: "soft", textContent: locked ? (S.mode === "prerecorded" ? "These settings come from the data set." : "The settings are fixed, because the study has recordings.") : "These settings are fixed after the first recording." }),
    el("div", { className: "toolbar" }, el("label", {}, "Candidate words", el("span", { className: "toolbar", style: "margin:0;gap:.5rem" }, ...words))),
    el("div", { className: "toolbar" }, ...inputs.map(([, i, t]) => { i.style.width = "8rem"; return el("label", {}, t, i); })),
    el("p", { className: "soft", textContent: `Neutral screen: ${p.blank_s[0]} to ${p.blank_s[1]} s, random in each trial. ${p.calibration_sessions} calibration and ${p.training_sessions} training sessions. The groups are equal and random.${S.mode === "simulated" ? " In a simulated study you can change them before the training." : " They cannot be changed."}` }),
    el("button", { className: "primary", textContent: S.exists ? "Save settings" : "Create study", disabled: locked || !!S.busy }),
    S.mode === "simulated" && started ? button("Start a new simulated study", () => send("new_simulation"), { disabled: !!S.busy, title: "The present simulated study is kept in its own folder" }) : "");
  $("setup-form").onsubmit = (e) => { e.preventDefault(); send("create", { protocol: { ...p, words: words.map((w) => w.value.trim()), ...Object.fromEntries(inputs.map(([k, i]) => [k, +i.value])) } }); };
  $("setup").open ||= !S.exists && S.mode !== "prerecorded";

  const d = S.decoder, voices = "speechSynthesis" in window ? speechSynthesis.getVoices().length : 0;
  $("status").replaceChildren(...list([
    ["EEG amplifier", streams == null ? "Not checked" : streams.length ? streams.map((s) => `${s.name} (${s.channels} channels, ${s.sfreq} Hz)`).join("; ") : "No stream found"],
    ["Vocoder 8-channel board", "Design only. It has not been built or measured."],
    ["EEG channels", C.channels.join(", ")],
    ["Artifact channels", C.aux.join(", ")],
    ["Signal path", `${C.sfreq} Hz, causal Butterworth 1–45 Hz, 1 s windows each 250 ms`],
    ["Decoder", d ? `${S.participant}: ${d.words.join(" and ")}, version ${d.version}` : `None for ${S.participant ?? "this mode"}`],
    ["Speech output", voices ? `Ready, ${voices} voices on this computer` : "No voice found in this browser"],
    ["Current activity", S.busy ? cap(S.busy) : "None"],
  ]));
  $("modes").replaceChildren(...list(Object.entries(S.modes).map(([k, t]) => [t, MODE_TEXT[k]])), el("dt", { textContent: "Archive replay" }), el("dd", {}, "Four public data sets with the earlier decoders of this project. ", el("a", { href: "/archive", textContent: "Open archive replay" })));
}
$("find-streams").onclick = () => { streams = null; $("status").children[1].textContent = "Searching"; send("streams"); };

/* ---------- recording ---------- */
const PHASE = { calibration: "calibration", training: "training", evaluation: "evaluation" };
function recordForm(box, phase) {
  const p = S.protocol, total = p[`${phase}_sessions`], x = person();
  if (S.mode === "prerecorded") { box.replaceChildren(el("p", { className: "soft prose", textContent: phase === "training" ? "The prerecorded data set has no training sessions." : "The sessions of this mode come from the data set. Nothing can be recorded here." })); return; }
  if (!x) { box.replaceChildren(el("p", { textContent: "Create the study on the Overview page first." })); return; }
  const done = x.done[phase];
  if (done >= total) { box.replaceChildren(timeline()); return; }
  const live = S.mode === "live", speed = select([...C.speeds.map((s) => [s, `${s}×`]), ["max", "As fast as possible"]], 1);
  const stream = select((streams || []).map((s) => [s.name, s.name]), null);
  const strategy = select(C.strategies.map((s) => [s, s]), "Natural");
  box.replaceChildren(
    el("div", { className: "toolbar" },
      live ? el("label", {}, "EEG stream", stream) : el("label", {}, "Simulation speed", speed),
      live ? button("Search for streams", () => send("streams")) : null,
      phase === "training" ? el("label", {}, "Way of imagining in block 1", strategy) : null,
      live ? approvals() : null,
      button(`Record ${PHASE[phase]} session ${done + 1} of ${total}`, () => send("record", { phase, speed: speed.value === "max" ? "max" : +speed.value, stream: stream.value, strategy: strategy.value,
        approval: live ? approval : null }), { className: "primary", disabled: !!S.busy })),
    timeline());
}
function approvals() {
  const tick = (key, text) => el("label", { className: "check" }, el("input", { type: "checkbox", checked: approval[key], onchange: (e) => { approval[key] = e.target.checked; } }), text);
  return el("fieldset", { className: "approval" }, el("label", {}, "Ethics approval reference", el("input", { size: 22, value: approval.ethics_reference, oninput: (e) => { approval.ethics_reference = e.target.value.trim(); } })),
    tick("consent", "The participant gave written consent"), tick("hardware_review", "A qualified person reviewed the hardware for safety"));
}
function timeline() {
  const p = S.protocol, parts = [["word", "Word", `${p.cue_s} s, large text`, p.cue_s], ["blank", "Neutral screen", `${p.blank_s[0]}–${p.blank_s[1]} s, random`, (p.blank_s[0] + p.blank_s[1]) / 2], ["cross", "+ Imagined speech", `${p.imagery_s} s, decoded`, p.imagery_s], ["rest", "Rest", `${p.rest_s} s`, p.rest_s]];
  if (S.mode === "prerecorded") return el("span");
  return el("div", { className: "timeline" }, ...parts.map(([k, t, d, s]) => { const e = el("div", {}, el("strong", { textContent: t }), d); e.dataset.screen = k; e.style.flex = `${s} 1 0`; return e; }));
}
function buildStage() {
  location.hash = `#${rec.phase}`;
  const box = document.querySelector(`[data-record=${rec.phase}]`);
  const strategy = rec.phase === "training" ? el("label", {}, "Way of imagining in the next block", select(C.strategies.map((s) => [s, s]), "Natural", (value) => send("strategy", { value }))) : null;
  box.replaceChildren(
    timeline(),
    el("div", { className: "stage" },
      el("figure", {}, el("iframe", { src: "/participant", title: "Participant screen", tabIndex: -1 }), el("figcaption", { id: "rec-caption" })),
      el("figure", {}, el("canvas", { id: "rec-eeg", className: "eeg", role: "img", ariaLabel: "Eight EEG channels" }), el("canvas", { id: "rec-aux", className: "aux", role: "img", ariaLabel: "EOG and EMG channels" }), el("figcaption", { textContent: "EEG, row height 60 µV. Below: EOG (300 µV) and EMG (120 µV), for artifact monitoring only. Grey: window rejected." }))),
    el("div", { className: "split" }, el("div", {}, el("div", { className: "progress", id: "rec-progress" }),
      el("div", { className: "toolbar", style: "margin-top:1rem" }, strategy, S.mode === "live" ? button("Continue after the instruction", () => send("continue")) : null, button("Stop recording", () => send("stop")))), el("dl", { id: "rec-values" })));
  drawStage();
}
function drawStage() {
  if (!$("rec-progress")) return;
  for (const d of document.querySelectorAll(`[data-record=${rec.phase}] .timeline div`)) d.setAttribute("aria-current", d.dataset.screen === now.screen);
  const sum = (kind) => rec.blocks.filter((b) => b.kind === kind).reduce((n, b) => n + b.trials, 0) / rec.words.length;
  const bar = (name, n, of) => { const i = el("i"); i.style.width = `${(100 * n) / of}%`; return [el("span", { textContent: name }), el("div", { className: "track" }, i), el("span", { textContent: `${n} of ${of}` })]; };
  $("rec-progress").replaceChildren(...rec.words.flatMap((w) => bar(w, rec.counts.imagery?.[w] || 0, sum("imagery"))),
    ...(sum("cue_only") ? bar("Cue only", Object.values(rec.counts.cue_only || {}).reduce((a, b) => a + b, 0), sum("cue_only") * rec.words.length) : []));
  if (now.block) rec.block = now.block;
  const b = rec.blocks[(rec.block || 1) - 1], split = { train: "trains the decoder", validation: "validation only", test: "held out for the evaluation" }[b.split];
  $("rec-caption").textContent = `Participant screen. ${cap(rec.phase)} session ${rec.index}.`;
  const rows = [["Block", `${b.block} of ${rec.blocks.length}: ${b.kind === "imagery" ? "imagined speech" : "cue only, no imagined speech"}, ${split}`], ["Trials", `${rec.done} of ${rec.trials}`]];
  if (rec.last) rows.push(["Last trial", `neutral screen ${num(rec.last.blank_s, 2)} s, imagined speech ${num(rec.last.imagery_s, 2)} s`]);
  if (rec.phase !== "calibration") rows.push(["Rejected windows", `${rec.rejected} of ${rec.windows}`]);
  if (rec.phase === "training") rows.push(["Feedback", rec.group !== "neurofeedback" ? "None: control group" : b.split === "validation" ? "None: validation block" : "Progress bar, each 250 ms"], ["Probability of the target word", rec.target == null ? "none" : pct(rec.target)]);
  if (rec.phase === "evaluation") rows.push(["Feedback", "None"]);
  if (rec.missing.length) rows.push(["Missing channels", rec.missing.join(", ")]);
  $("rec-values").replaceChildren(...list(rows));
}

/* ---------- calibration ---------- */
function steps(box, parts) { $(box).replaceChildren(...parts); }
function sessionsLine(phase) {
  const s = (S.sessions || []).filter((x) => x.phase === phase);
  return s.length ? `Complete: ${s.map((x) => `session ${x.index} (${x.date}, ${x.trials} trials)`).join(", ")}.` : `No ${phase} session is complete.`;
}
function calibration() {
  const d = S.decoder, x = person();
  steps("cal-steps", [el("p", { textContent: x ? `${S.participant}. ${sessionsLine("calibration")}` : "No participant." }),
    x && x.done.calibration >= S.protocol.calibration_sessions && !x.done.training && S.mode !== "prerecorded" ? button(d ? "Calibrate again" : "Calibrate decoder", () => send("calibrate"), { disabled: !!S.busy, className: d ? "" : "primary" }) : null].filter(Boolean));
  if (!d) {
    $("candidates").replaceChildren(el("p", { className: "soft prose", textContent: `Candidates: ${S.protocol.words.join(", ")}. Their results show after two calibration sessions.` }));
    $("decoder").replaceChildren(el("p", { className: "soft prose", textContent: "No decoder. Record the calibration sessions, then select “Calibrate decoder”." }));
    return;
  }
  const same = (a, b) => a.join() === b.join();
  $("candidates").replaceChildren(
    table(["Word pair", "", ["Worse direction"], ["Mean"]], d.pairs.map((p) => row([p.words.join(" and "), dot(p.worse, p.mean), [pct(p.worse)], [pct(p.mean)]], same(p.words, d.words) ? "chosen" : ""))),
    table(["Word", ["Mean over its pairs"]], Object.entries(d.candidates).map(([w, v]) => row([w, [pct(v)]], d.words.includes(w) ? "chosen" : ""))),
    el("p", { className: "key prose", textContent: "Balanced accuracy when one calibration session trains a simple classifier for the other session, in both directions. Chance is 50 %. The pair with the best worse direction is selected (bold). These scores are too high by selection and are not results." }));
  const acc = d.validation;
  $("decoder").replaceChildren(headMap(d.channels), el("dl", {}, ...list([
    ["Selected words", el("strong", { textContent: d.words.join(" and ") })], ["Electrodes", d.channels.join(", ")], ["Frequency band", d.band], ["Classifier", `EEGNet, version ${d.version}`],
    ["Training trials", String(d.n_train)], ["Validation", `${pct(acc.balanced_accuracy)} balanced accuracy, ${acc.n} trials, chance 50 %`],
    ["Confidence threshold", d.threshold == null ? "None passed validation, so the decoder will not speak" : pct(d.threshold)],
    ["Speech intention", d.intent_threshold == null ? "No threshold passed validation" : `threshold ${pct(d.intent_threshold)}: finds ${pct(d.intent_validation.found)} of imagined trials, ${pct(d.intent_validation.rest)} of rest trials${d.intent_validation.cue_only == null ? "" : ` and ${pct(d.intent_validation.cue_only)} of cue-only trials`}`]])),
    el("p", { className: "key prose", textContent: `A confidence threshold must give ${pct(C.rule.precision)} correct spoken words on validation trials, be better than guessing (p < ${C.rule.alpha}), and speak in at most ${pct(C.rule.false_alarms)} of the rest trials and of the cue-only trials. The same validation trials also chose the network, so these scores are somewhat too high and are not results.` }));
}
function dot(worse, mean) {
  const s = svg("svg", { viewBox: "0 0 160 18", width: 160, height: 18, role: "img", "aria-label": `${pct(worse)} and ${pct(mean)}` }), x = (v) => 4 + 152 * v;
  s.append(svg("line", { x1: 4, x2: 156, y1: 9, y2: 9, stroke: RULE }), svg("line", { x1: x(.5), x2: x(.5), y1: 1, y2: 17, stroke: SOFT, "stroke-dasharray": "2 2" }),
    svg("line", { x1: x(worse), x2: x(Math.min(1, 2 * mean - worse)), y1: 9, y2: 9, stroke: A, "stroke-width": 2 }), svg("circle", { cx: x(mean), cy: 9, r: 4.5, fill: A }));
  return s;
}
const SITES = { F7: [-.81, .59], FC5: [-.62, .3], T7: [-.98, 0], CP5: [-.62, -.3], Fz: [0, .5], Cz: [0, 0], FC6: [.62, .3], CP6: [.62, -.3] };
function headMap(used) {
  const s = svg("svg", { viewBox: "-1.25 -1.3 2.5 2.5", class: "head-map", role: "img", "aria-label": `Electrodes used: ${used.join(", ")}` });
  s.append(svg("path", { d: "M-.12 -1.04 L0 -1.2 L.12 -1.04", fill: "none", stroke: SOFT, "stroke-width": .02 }), svg("circle", { r: 1.05, fill: "none", stroke: SOFT, "stroke-width": .02 }));
  for (const [n, [x, y]] of Object.entries(SITES)) { const u = used.includes(n); s.append(svg("circle", { cx: x * .88, cy: -y * .95, r: .17, fill: u ? INK : "#fff", stroke: INK, "stroke-width": .02 }), svg("text", { x: x * .88, y: -y * .95 + .045, "text-anchor": "middle", "font-size": .13, fill: u ? "#fff" : INK }, n)); }
  return s;
}

/* ---------- artifacts ---------- */
function artifacts() {
  const d = S.decoder;
  for (const box of document.querySelectorAll("[data-artifacts]")) {
    if (!d) { box.replaceChildren(el("p", { className: "soft", textContent: "The limits come from the calibration sessions." })); continue; }
    const a = d.artifacts, unit = (n) => (n.startsWith("EMG") ? "RMS" : "peak to peak");
    box.replaceChildren(el("div", { className: "split" },
      el("div", {}, table(["Signal", "Measure in 1 s", ["Limit"], ...a.sessions.map((s, i) => [`Above limit, session ${i + 1}`])], C.sizes.map((n, i) => row([n, unit(n), [d.limits[i] == null ? "not connected" : `${d.limits[i].toFixed(0)} µV`], ...a.sessions.map((s) => [String(s.reasons[n])])]))),
        el("p", { className: "key", textContent: `Rejected windows in calibration: ${a.sessions.map((s) => `${s.rejected} of ${s.windows} (${pct(s.rejected / s.windows)})`).join("; ")}.` }),
        el("p", { className: "key", textContent: S.result ? `Words from EOG and EMG alone, evaluation session: ${pct(S.result.artifact_only_accuracy)} (chance 50 %).` : "Words from EOG and EMG alone: known after the evaluation." })),
      el("div", {}, table(["EEG channel", ["Variance from EOG, before"], ["After regression"]], C.channels.map((c, i) => row([c, [pct(a.eog_share_before[i], 1)], [pct(a.eog_share_after[i], 1)]]))))));
  }
}

/* ---------- training ---------- */
function training() {
  const x = person(), d = S.decoder;
  if (!x || S.mode === "prerecorded") { steps("train-steps", []); $("strategies").replaceChildren(el("p", { className: "soft", textContent: "No training sessions." })); $("updates").replaceChildren(el("p", { className: "soft", textContent: "No updates." })); return; }
  const group = select([["neurofeedback", "Neurofeedback"], ["control", "Control, no feedback"]], x.group, (g) => send("group", { group: g })); group.disabled = !!S.busy || x.done.training > 0 || S.mode !== "simulated";  // people keep their random group
  const due = d && x.done.training > d.updates.length;
  steps("train-steps", [el("p", { textContent: `${S.participant}. ${sessionsLine("training")}` }), el("label", {}, "Group", group), due ? button(`Update the network with session ${d.updates.length + 1}`, () => send("update"), { className: "primary", disabled: !!S.busy || x.done.evaluation > 0 }) : null].filter(Boolean));
  const t = (S.sessions || []).filter((s) => s.phase === "training"), rows = [];
  for (const s of C.strategies) {
    const v = t.flatMap((x) => x.targets.filter((k) => k.strategy === s).map((k) => k.value));
    if (v.length) { const m = v.reduce((a, b) => a + b, 0) / v.length; rows.push(row([s, dot(m, m), [pct(m)], [String(v.length)]])); }
  }
  const per = t.map((s) => { const v = s.targets.map((k) => k.value), m = v.reduce((a, b) => a + b, 0) / v.length; return row([`Session ${s.index}`, dot(m, m), [pct(m)], [String(v.length)]]); });
  $("strategies").replaceChildren(rows.length ? table(["Way of imagining", "", ["Target probability"], ["Trials"]], rows) : el("p", { className: "soft prose", textContent: "The results show after the first training session. The researcher sets the way of imagining for each block: natural, slower, stressed first syllable or steady rhythm." }), per.length ? table(["Session", "", ["Target probability"], ["Trials"]], per) : "",
    rows.length ? el("p", { className: "key prose", textContent: "Mean decoder probability of the target word. Blocks are not randomised over ways of imagining, so a difference can also come from time." }) : "");
  $("updates").replaceChildren(d?.updates.length ? table(["After", ["Current"], ["Candidate"], ["Log loss"], "Decision"], d.updates.map((u) => row([`Session ${u.after.split("-").at(-1)}`, [pct(u.before.balanced_accuracy, 1)], [pct(u.candidate.balanced_accuracy, 1)], [`${num(u.before.log_loss, 3)} to ${num(u.candidate.log_loss, 3)}`], u.accepted ? `Accepted, version ${u.version}` : "Refused"]))) : el("p", { className: "soft prose", textContent: "No update yet." }),
    el("p", { className: "key prose", textContent: "Each candidate continues from the current network with all earlier training blocks and the new ones. It is accepted only if the log loss falls and the balanced accuracy does not, on validation blocks that trained neither network." }));
}

/* ---------- evaluation ---------- */
const METRIC = [["interval_accuracy", "Balanced accuracy, all windows", 0, 1, (v) => `${Math.round(100 * v)} %`, .5], ["decision_accuracy", "Balanced accuracy, at the decision", 0, 1, (v) => `${Math.round(100 * v)} %`, .5], ["latency_s", "Decoding latency", 0, 5, (v) => `${v} s`], ["rejection_rate", "Rejection rate", 0, 1, (v) => `${Math.round(100 * v)} %`], ["correct_per_min", "Correct words per minute", 0, null, (v) => `${v}`], ["rest_activations_per_min", "Unintended speech in rest, per minute", 0, null, (v) => `${v}`]];
const SHORT = { current: ["Personalized EEGNet, updated", "adaptive stopping"], fixed_network: ["Personalized EEGNet, fixed", "adaptive stopping"], fixed_duration: ["Personalized EEGNet, updated", "fixed duration"], standard: ["Standard EEGNet", "8 electrodes, 1–45 Hz"], fbcsp: ["FBCSP", "8 electrodes, 4–40 Hz"] };
function evaluation() {
  const x = person(), e = S.evaluation;
  steps("eval-steps", [el("p", { textContent: x ? `${S.participant}. ${sessionsLine("evaluation")} ${x.evaluated ? "The result is stored and does not change." : ""}` : "No participant." }),
    x && x.done.evaluation >= S.protocol.evaluation_sessions && !x.evaluated ? button("Evaluate on the held-out session", () => send("evaluate"), { className: "primary", disabled: !!S.busy || !S.decoder }) : null].filter(Boolean));
  if (!e) { $("results").replaceChildren(el("p", { className: "soft prose", textContent: "No result in this mode. Results show after the evaluation session of the first participant." })); return; }
  const label = { simulated: "Simulated EEG, not from people", prerecorded: "Prerecorded real EEG", live: "Live recordings" }[S.mode];
  const moved = e.comparisons.map((c) => row([c.title, [c.p == null && e.n > 2 ? "same" : points(c.difference)], [c.ci && c.p != null ? `${points(c.ci[0])} to ${points(c.ci[1])}` : "none"], [c.p == null ? "none" : num(c.p, 3)]]));
  if (e.groups) moved.push(row(["Neurofeedback and no feedback", [points(e.groups.difference)], ["none"], [num(e.groups.p, 3)]]));
  $("results").replaceChildren(
    el("p", { className: "figure-title", textContent: `Held-out evaluation session, ${e.n} ${e.n === 1 ? "participant" : "participants"}. ${label}.` }),
    matrix(e), el("p", { className: "key prose", textContent: "Small circles: participants. Large circle: mean. Line: 95 % bootstrap interval over participants, which is too narrow with so few. Dashed line: chance. Balanced accuracy counts withheld trials with their best word. The score from all windows compares the networks, because a score at the decision also depends on how early a method stops. Latency is from the start of imagined speech to the accepted word." }),
    el("div", { className: "split" },
      el("div", {}, el("h3", { textContent: "Differences in balanced accuracy" }), table(["Comparison (first minus second)", ["Points"], ["95 % interval"], ["p"]], moved), el("p", { className: "key prose", textContent: "The comparison of adaptive and fixed-duration decoding uses the score at the decision. The others use all windows. p: two-sided Wilcoxon signed-rank test over participants; for the two groups, exact permutation test. No correction for the number of comparisons." }), button("Export CSV", () => exportCsv(e))),
      el("div", {}, el("h3", { textContent: "Neurofeedback and control groups" }), e.groups ? el("div", {}, groups(e.groups), table(["Mean, updated EEGNet", ["Neurofeedback"], ["Control"]], METRIC.map(([k, title, , , show]) => { const m = e.groups.metrics[k], f = (v) => [v == null ? "none" : show(+v.toFixed(2))]; return row([title, f(m.neurofeedback), f(m.control)]); }))) : el("p", { className: "soft", textContent: S.mode === "prerecorded" ? "The data set has no neurofeedback." : "Both groups need at least two evaluated participants." }),
        el("h3", { textContent: "Controls" }), el("dl", {}, ...list([["Words from EOG and EMG alone", `${pct(e.artifact_only_accuracy.mean)} (chance 50 %)`], ["Words in cue-only trials", e.cue_only_accuracy.mean == null ? "No cue-only trials in this data set" : `${pct(e.cue_only_accuracy.mean)} (chance 50 %)`],
          ["Speech in cue-only trials", e.cue_only_speech.mean == null ? "No cue-only trials in this data set" : `${pct(e.cue_only_speech.mean)} of the trials`], ["Speech intention from EEG", `${pct(e.intention_accuracy.mean)} (chance 50 %)`], ["Speech intention from EOG and EMG alone", `${pct(e.artifact_only_intention.mean)} (chance 50 %)`], ["Rejected windows", pct(e.rejected_windows.mean)]])))));
}
const points = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(100 * v).toFixed(1)}`;
function matrix(e) {
  const W = 1180, left = 210, gap = 26, col = (W - left) / METRIC.length, high = 46, top = 44, names = Object.keys(SHORT), H = top + names.length * high + 26;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Performance measures for five decoding methods" });
  names.forEach((m, r) => { const y = top + r * high + high / 2; s.append(svg("text", { x: 0, y: y - 2, "font-weight": 600 }, SHORT[m][0]), svg("text", { x: 0, y: y + 14, class: "soft" }, SHORT[m][1]), svg("line", { x1: left, x2: W, y1: y, y2: y, stroke: RULE })); });
  METRIC.forEach(([k, title, lo, hi, show, chance], c) => {
    const all = names.flatMap((m) => e.methods[m][k].people.filter((v) => v != null)), top_ = Math.max(...all, .1);
    const step = [.1, .2, .5, 1, 2, 5, 10].find((t) => top_ / t <= 4) || 20; hi ??= Math.ceil(top_ / step) * step;
    const x0 = left + c * col + 8, w = col - gap, x = (v) => x0 + ((v - lo) / (hi - lo)) * w, bottom = top + names.length * high;
    s.append(svg("text", { x: x0, y: 16, "font-weight": 600 }, title.split(", ")[0]));
    if (title.includes(", ")) s.append(svg("text", { x: x0, y: 31, class: "soft" }, title.split(", ")[1]));
    for (const [t, anchor] of [[lo, "start"], [(lo + hi) / 2, "middle"], [hi, "end"]]) s.append(svg("line", { x1: x(t), x2: x(t), y1: top, y2: bottom, stroke: RULE }), svg("text", { x: x(t), y: bottom + 18, class: "soft", "text-anchor": anchor }, show(+t.toFixed(2))));
    if (chance) s.append(svg("line", { x1: x(chance), x2: x(chance), y1: top, y2: bottom, stroke: INK, "stroke-dasharray": "4 3" }));
    names.forEach((m, r) => {
      const q = e.methods[m][k], y = top + r * high + high / 2;
      q.people.forEach((v, i) => { if (v != null) { const o = svg("circle", { cx: x(v), cy: y + 9, r: 3, fill: "none", stroke: SOFT }); o.append(svg("title", {}, `${e.people[i].participant}: ${show(+v.toFixed(3))}`)); s.append(o); } });
      if (q.mean == null) { s.append(svg("text", { x: x0 + 4, y: y - 5, class: "soft" }, "no word spoken")); return; }
      if (q.ci) s.append(svg("line", { x1: x(q.ci[0]), x2: x(q.ci[1]), y1: y - 6, y2: y - 6, stroke: A, "stroke-width": 2.5 }));
      const d = svg("circle", { cx: x(q.mean), cy: y - 6, r: 5.5, fill: A, stroke: "#fff", "stroke-width": 1.5 }); d.append(svg("title", {}, `Mean ${show(+q.mean.toFixed(3))}`)); s.append(d);
    });
  });
  return s;
}
function groups(g) {
  const s = svg("svg", { viewBox: "0 0 520 96", class: "chart", role: "img", "aria-label": "Balanced accuracy of each participant in both groups" }), x = (v) => 130 + 370 * v;
  for (const t of [0, .25, .5, .75, 1]) s.append(svg("line", { x1: x(t), x2: x(t), y1: 6, y2: 72, stroke: t === .5 ? INK : RULE, "stroke-dasharray": t === .5 ? "4 3" : "" }), svg("text", { x: x(t), y: 90, class: "soft", "text-anchor": "middle" }, pct(t)));
  [["neurofeedback", "Neurofeedback"], ["control", "Control"]].forEach(([k, t], r) => {
    const y = 24 + r * 30, m = g[k].reduce((a, b) => a + b, 0) / g[k].length;
    s.append(svg("text", { x: 0, y: y + 4, "font-weight": 600 }, t), svg("line", { x1: x(m), x2: x(m), y1: y - 9, y2: y + 9, stroke: A, "stroke-width": 3 }));
    for (const v of g[k]) s.append(svg("circle", { cx: x(v), cy: y, r: 4, fill: "none", stroke: INK }));
  });
  return s;
}
function exportCsv(e) {
  const lines = [["notice", "recording_mode", "participant", "group", "method", ...METRIC.map((m) => m[0])].join()];
  for (const m of Object.keys(SHORT)) e.people.forEach((p, i) => lines.push([C.notice, S.mode, p.participant, p.group ?? "", m, ...METRIC.map(([k]) => e.methods[m][k].people[i] ?? "")].join()));
  const a = el("a", { href: URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" })), download: `vocoder_${S.mode}_evaluation.csv` }); a.click(); URL.revokeObjectURL(a.href);
}

/* ---------- real-time communication ---------- */
function communication() {
  if (com) return;
  const live = S.mode === "live", speed = select(C.speeds.map((s) => [s, `${s}×`]), 1), stream = select((streams || []).map((s) => [s.name, s.name]), null);
  const voice = el("input", { type: "checkbox", checked: !muted, onchange: () => { muted = !voice.checked; if (muted) speechSynthesis.cancel(); } });
  $("com-toolbar").replaceChildren(
    live ? el("label", {}, "EEG stream", stream) : el("label", {}, "Playback speed", speed), live ? button("Search for streams", () => send("streams")) : "", live ? approvals() : "",
    button("Start decoding", () => send("communicate", { speed: +speed.value, stream: stream.value, approval: live ? approval : null }), { className: "primary", disabled: !!S.busy || !S.decoder }),
    el("label", { className: "check", style: "min-height:2.375rem" }, voice, "Speak accepted words"),
    el("p", { className: "soft", style: "flex-basis:100%", textContent: S.decoder ? `${S.participant}: ${S.decoder.words.join(" and ")}, decoder version ${S.decoder.version}.${S.decoder.threshold == null ? " No confidence threshold passed validation, so this decoder withholds every word." : ""}` : "Calibrate the decoder of this participant first." }));
  if (S.decoder && !log.length) { com = { words: S.decoder.words, threshold: S.decoder.threshold, intent_threshold: S.decoder.intent_threshold, imagery_s: S.protocol.imagery_s }; buildWords(); drawDecode(null); com = null; drawLog(); }
}
function buildWords() {
  $("com-words").replaceChildren(...com.words.map((w, i) => {
    const limit = el("span", { className: "limit" }); limit.hidden = com.threshold == null; limit.style.left = `${100 * (com.threshold ?? 0)}%`;
    return el("div", { className: `evidence ${i ? "second" : ""}` }, el("div", { className: "head" }, el("span", { textContent: w }), el("span", { id: `mean-${i}` })), el("div", { className: "track" }, el("i", { id: `bar-${i}` }), limit), el("div", { className: "track now", title: "Newest window" }, el("i", { id: `now-${i}` })));
  }), el("p", { className: "key", textContent: "Thick bar: mean of the windows of this word. Thin bar: newest window. Line: confidence threshold." }));
  if (S.busy) $("com-toolbar").replaceChildren(button("Stop decoding", () => send("stop")), el("p", { className: "soft", textContent: S.mode === "simulated" ? "The simulated person rests 5 to 9 s, then imagines one word for 5 s." : S.mode === "prerecorded" ? "Playback of the evaluation session. The recording also has other tasks and words, which the decoder does not know." : "Live stream." }));
}
function drawDecode(m) {
  const state = m?.state ?? "resting", source = com ?? {};
  $("com-state").textContent = cap(state); $("com-state").dataset.state = state;
  (com?.words ?? []).forEach((w, i) => {
    const mean = m?.evidence?.[i]; $(`mean-${i}`).textContent = mean == null ? "" : pct(mean); $(`bar-${i}`).style.width = `${100 * (mean ?? 0)}%`; $(`now-${i}`).style.width = `${100 * (m ? m.p[i] : 0)}%`;
  });
  const best = m?.evidence ? Math.max(...m.evidence) : null;
  $("com-values").replaceChildren(...list([["Accumulated confidence", best == null ? "none" : pct(best, 1)], ["Confidence threshold", source.threshold == null ? "none passed validation" : pct(source.threshold)],
    ["Decoding time", `${num(m?.elapsed_s ?? 0, 2)} s of ${source.imagery_s ?? 5} s`], ["Windows used", m ? `${m.accepted} of ${m.count}` : "0"], ["Speech intention", `${m ? pct(m.intention) : "none"}, threshold ${source.intent_threshold == null ? "none" : pct(source.intent_threshold)}`],
    ["Rejected windows", m ? `${m.rejected_total} of ${m.windows}${m.over.length ? `, now: ${m.over.join(", ")}` : ""}` : "0"],
    ...(source.missing?.length ? [["Missing channels", `${source.missing.join(", ")}: no artifact check with them`]] : [])]));
}
const OUTPUT = { waiting: "sent to speech output", speaking: "speaking", spoken: "spoken", muted: "voice off", failed: "speech output failed", blocked: "blocked by the browser", "not available": "no speech output" };
function drawLog() {
  const spoken = log.filter((r) => r.word), held = log.length - spoken.length;
  $("com-log").replaceChildren(log.length ? table(["Time", "Output", ["Confidence"], ["Latency"], S.mode === "live" ? "Audio" : "Actual", ...(S.mode === "live" ? [] : ["Audio"])],
    log.slice(0, 60).map((r) => row([`${num(r.at_s)}\u00a0s`, r.word ? el("strong", { textContent: r.word }) : `Withheld: ${r.reason}`, [pct(r.confidence)], [`${num(r.elapsed_s, 2)} s`], ...(r.truth_known ? [r.truth ?? "none"] : []), r.word ? OUTPUT[r.output] ?? r.output : ""]))) : el("p", { className: "soft", textContent: "No output yet." }),
    log.length ? el("p", { className: "key", textContent: `${spoken.length} accepted, ${held} withheld.` }) : "");
}

function choose(mode, participant) { log = []; activity(""); Object.assign(approval, { ethics_reference: "", consent: false, hardware_review: false }); send("select", { mode, participant }); }
$("mode").onchange = () => choose($("mode").value);
$("participant").onchange = () => choose(S.mode, $("participant").value);
addEventListener("beforeunload", (e) => { if (rec || com) e.preventDefault(); });  // without a researcher page the session stops
if ("speechSynthesis" in window) speechSynthesis.onvoiceschanged = () => { if (S) overview(); };
page(); connect(); requestAnimationFrame(frame);
