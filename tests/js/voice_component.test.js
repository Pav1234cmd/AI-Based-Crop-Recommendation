// Tests the browser-side voice component in a simulated browser (jsdom): fake microphone, fake speech synthesis, fake Streamlit parent.
// What this proves: protocol handshake, button/labels, events sent to Python, error handling, read-aloud logic, HTML safety.
// What it CANNOT prove: that a real microphone/voice works in a real browser (needs manual testing in Chrome/Edge).
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const HTML = fs.readFileSync(path.join(__dirname, "..", "..", "src", "voice_component", "index.html"), "utf8");
const tick = (ms = 5) => new Promise((r) => setTimeout(r, ms));

function makeBrowser({ recognition = true, synth = true, voices = [{ lang: "kn-IN", name: "Kannada" }, { lang: "en-IN", name: "English" }] } = {}) {
  const sent = [];                       // messages the component sends to Streamlit
  const recs = [];                       // FakeRecognition instances
  const spoken = [];                     // utterances queued
  const state = { cancelled: 0, voices: voices.slice() };
  class FakeRecognition { constructor() { recs.push(this); this.started = false; } start() { this.started = true; } stop() { this.stopped = true; if (this.onend) this.onend(); } }
  class FakeUtterance { constructor(text) { this.text = text; } }
  const dom = new JSDOM(HTML, {
    runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(window) {
      if (recognition) window.webkitSpeechRecognition = FakeRecognition;
      if (synth) {
        window.SpeechSynthesisUtterance = FakeUtterance;
        window.speechSynthesis = { getVoices: () => state.voices, cancel: () => { state.cancelled++; }, speak: (u) => spoken.push(u) };
      }
      window.addEventListener("message", (e) => { if (e.data && e.data.isStreamlitMessage) sent.push(e.data); });   // parent === window here, so we can observe
    },
  });
  const w = dom.window;
  const render = async (args) => { w.postMessage({ type: "streamlit:render", args }, "*"); await tick(); };
  const $ = (id) => w.document.getElementById(id);
  const values = () => sent.filter((m) => m.type === "streamlit:setComponentValue").map((m) => m.value);
  return { w, sent, recs, spoken, state, render, $, values };
}
const LABELS = { tap: "TAP", listening: "LISTENING", unsupported: "UNSUPPORTED", denied: "DENIED", no_speech: "NOSPEECH", network: "NETWORK", error: "ERROR",
                 listen: "LISTEN", stop: "STOP", no_voice: "NOVOICE", speaking: "SPEAKING" };

test("announces itself to Streamlit with the documented handshake", async () => {
  const b = makeBrowser(); await tick();
  const ready = b.sent.find((m) => m.type === "streamlit:componentReady");
  assert.ok(ready); assert.equal(ready.apiVersion, 1);
});

test("listen mode: button shows the translated label and the frame height is reported", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "kn-IN", labels: LABELS });
  assert.equal(b.$("main").textContent, "TAP"); assert.equal(b.$("stop").hidden, true);
  assert.ok(b.sent.some((m) => m.type === "streamlit:setFrameHeight" && m.height >= 64));
});

test("click starts recognition in the requested language (single utterance, final results only)", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "kn-IN", labels: LABELS });
  b.$("main").click();
  assert.equal(b.recs.length, 1); const r = b.recs[0];
  assert.equal(r.lang, "kn-IN"); assert.equal(r.interimResults, false); assert.equal(r.continuous, false); assert.equal(r.started, true);
  r.onstart(); assert.equal(b.$("main").textContent, "LISTENING"); assert.ok(b.$("main").classList.contains("listening"));
});

test("a recognised phrase is sent to Python once with an ever-increasing id", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "hi-IN", labels: LABELS });
  for (const phrase of ["खरीफ दो एकड़", "धान"]) {
    b.$("main").click(); const r = b.recs[b.recs.length - 1]; r.onstart();
    r.onresult({ results: [[{ transcript: "  " + phrase + " " }]] }); r.onend(); await tick();
  }
  const v = b.values(); assert.equal(v.length, 2);
  assert.deepEqual([v[0].text, v[1].text], ["खरीफ दो एकड़", "धान"]);           // trimmed
  assert.ok(v[1].id > v[0].id); assert.equal(v[0].lang, "hi-IN"); assert.equal(v[0].error, null);
  assert.equal(b.$("main").textContent, "TAP");                                  // back to idle after the utterance
});

test("microphone permission denied -> clear translated message, nothing sent", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "en-IN", labels: LABELS });
  b.$("main").click(); const r = b.recs[0]; r.onerror({ error: "not-allowed" }); r.onend();
  assert.equal(b.$("msg").textContent, "DENIED"); assert.ok(b.$("msg").classList.contains("err")); assert.equal(b.values().length, 0);
});

test("other recognition errors map to their own messages", async () => {
  for (const [code, label] of [["no-speech", "NOSPEECH"], ["network", "NETWORK"], ["audio-capture", "ERROR"], ["service-not-allowed", "DENIED"]]) {
    const b = makeBrowser(); await b.render({ mode: "listen", lang: "en-IN", labels: LABELS });
    b.$("main").click(); b.recs[0].onerror({ error: code }); b.recs[0].onend();
    assert.equal(b.$("msg").textContent, label, code);
  }
});

test("silence (no result, no error) tells the farmer to try again", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "en-IN", labels: LABELS });
  b.$("main").click(); b.recs[0].onstart(); b.recs[0].onend();
  assert.equal(b.$("msg").textContent, "NOSPEECH"); assert.equal(b.values().length, 0);
});

test("browser without speech recognition: friendly message, no crash", async () => {
  const b = makeBrowser({ recognition: false }); await b.render({ mode: "listen", lang: "en-IN", labels: LABELS });
  b.$("main").click(); assert.equal(b.$("msg").textContent, "UNSUPPORTED"); assert.equal(b.recs.length, 0);
});

test("speak mode: reads sentence by sentence in the right language with a matching voice", async () => {
  const b = makeBrowser(); await b.render({ mode: "speak", lang: "kn-IN", labels: LABELS, text: "ಮೊದಲ ಬೆಳೆ ಭತ್ತ. ಎರಡನೇ ಬೆಳೆ ರಾಗಿ! ಮೂರನೇ ಬೆಳೆ ಜೋಳ" });
  assert.equal(b.$("main").textContent, "LISTEN");
  b.$("main").click();
  assert.equal(b.state.cancelled, 1);                                    // anything already playing is stopped first
  assert.equal(b.spoken.length, 3);
  assert.ok(b.spoken.every((u) => u.lang === "kn-IN" && u.voice && u.voice.lang === "kn-IN"));
  assert.equal(b.spoken[1].text, "ಎರಡನೇ ಬೆಳೆ ರಾಗಿ!");
  assert.equal(b.$("stop").hidden, false); assert.equal(b.$("msg").textContent, "SPEAKING");
  b.spoken[2].onend(); assert.equal(b.$("stop").hidden, true);           // hides the Stop button when finished
});

test("speak mode: Hindi sentence end (danda) also splits sentences", async () => {
  const b = makeBrowser({ voices: [{ lang: "hi-IN" }] }); await b.render({ mode: "speak", lang: "hi-IN", labels: LABELS, text: "पहली फसल धान। दूसरी फसल मक्का।" });
  b.$("main").click(); assert.equal(b.spoken.length, 2);
});

test("speak mode: never reads Kannada with a wrong-language voice - explains instead", async () => {
  const b = makeBrowser({ voices: [{ lang: "en-US" }, { lang: "hi-IN" }] }); await b.render({ mode: "speak", lang: "kn-IN", labels: LABELS, text: "ಒಂದು. ಎರಡು." });
  b.$("main").click(); assert.equal(b.spoken.length, 0); assert.equal(b.$("msg").textContent, "NOVOICE"); assert.ok(b.$("msg").classList.contains("err"));
});

test("speak mode: voice list not loaded yet -> still tries to speak", async () => {
  const b = makeBrowser({ voices: [] }); await b.render({ mode: "speak", lang: "en-IN", labels: LABELS, text: "Hello. World." });
  b.$("main").click(); assert.equal(b.spoken.length, 2); assert.ok(b.spoken.every((u) => !u.voice));
});

test("speak mode: browser without speech synthesis -> friendly message", async () => {
  const b = makeBrowser({ synth: false }); await b.render({ mode: "speak", lang: "en-IN", labels: LABELS, text: "Hello." });
  b.$("main").click(); assert.equal(b.$("msg").textContent, "UNSUPPORTED");
});

test("Stop button cancels speech and hides itself", async () => {
  const b = makeBrowser(); await b.render({ mode: "speak", lang: "en-IN", labels: LABELS, text: "One. Two." });
  b.$("main").click(); const before = b.state.cancelled; b.$("stop").click();
  assert.equal(b.state.cancelled, before + 1); assert.equal(b.$("stop").hidden, true);
});

test("labels and speech text are rendered as TEXT, never as HTML", async () => {
  const evil = "<img src=x onerror=alert(1)>";
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "en-IN", labels: { ...LABELS, tap: evil, unsupported: evil } });
  assert.equal(b.$("main").textContent, evil); assert.equal(b.w.document.querySelectorAll("img").length, 0);
  b.w.webkitSpeechRecognition = undefined; b.$("main").click();
  assert.equal(b.w.document.querySelectorAll("img").length, 0);
});

test("unknown messages and empty speech text are ignored safely", async () => {
  const b = makeBrowser(); await tick();
  b.w.postMessage({ type: "something-else" }, "*"); b.w.postMessage("plain string", "*"); b.w.postMessage(null, "*");
  await b.render({ mode: "speak", lang: "en-IN", labels: LABELS, text: "" });
  b.$("main").click(); assert.equal(b.spoken.length, 0);
});

test("re-render with a new language changes the recognition language on the next tap", async () => {
  const b = makeBrowser(); await b.render({ mode: "listen", lang: "en-IN", labels: LABELS });
  await b.render({ mode: "listen", lang: "hi-IN", labels: { ...LABELS, tap: "TAP-HI" } });
  assert.equal(b.$("main").textContent, "TAP-HI"); b.$("main").click(); assert.equal(b.recs[0].lang, "hi-IN");
});
