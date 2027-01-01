"use strict";
const screen_ = document.getElementById("screen"), source = document.getElementById("source");
const p = (cls, text) => Object.assign(document.createElement("p"), { className: cls, textContent: text });
let ws, bar = null;

const SCREENS = {
  idle: () => [p("quiet", "The session has not started.")],
  ready: () => [p("quiet", "The session starts in a moment.")],
  instruction: (m) => {
    const out = [p("text", m.text)];
    if (m.strategy) out.push(p("quiet", `Way of imagining: ${m.strategy.toLowerCase()}`));
    if (m.waiting) out.push(p("quiet", "Press the space bar when you are ready."));
    return out;
  },
  word: (m) => [p("word", m.word)],
  blank: () => [],
  cross: (m) => {
    const out = [p("cross", "+")];
    if (m.feedback) {
      const track = Object.assign(document.createElement("div"), { className: "bar" });
      bar = document.createElement("i"); track.append(bar); out.push(track);
    }
    return out;
  },
  rest: () => [p("quiet", "Rest")],
  open: (m) => [p("text", "When you are ready, imagine saying one word."), p("quiet", m.words.join(" or "))],
  end: () => [p("quiet", "The session has ended. Thank you.")],
};
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws/participant`);
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.mode) { source.hidden = m.mode === "live"; source.textContent = m.mode === "simulated" ? "Simulated session" : "Prerecorded session"; }
    if (m.type === "feedback") { if (bar) bar.style.width = `${100 * m.value}%`; return; }
    if (m.type === "screen") { bar = null; screen_.replaceChildren(...(SCREENS[m.screen] || SCREENS.blank)(m)); }
  };
  ws.onclose = () => { screen_.replaceChildren(p("quiet", "The application is not connected.")); setTimeout(connect, 2000); };
}
addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); ws.send(JSON.stringify({ command: "continue" })); } });
connect();
