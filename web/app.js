const byId = (id) => document.getElementById(id);
const record = byId("record");
const recordLabel = byId("record-label");
const upload = byId("upload");
const file = byId("file");
const transcript = byId("transcript");
const translation = byId("translation");
const target = byId("target");
const translate = byId("translate");
const copy = byId("copy");
const clear = byId("clear");
const status = byId("status");
const clipNote = byId("clip-note");
const preview = byId("preview");
const wordHints = byId("word-hints");
const retry = byId("retry-transcription");
const secondPass = byId("second-pass");
const reviewPanel = byId("review-panel");
const reviewTranscript = byId("review-transcript");
const useReview = byId("use-review");
const dismissReview = byId("dismiss-review");

let recorder;
let timer;
let previewUrl;
let lastClip;
let reviewReady = false;
let phase = "idle";
const maxSeconds = 5 * 60;
const maxAudioBytes = 64 * 1024 * 1024;
const idleClipNote = clipNote.textContent;

function recordingTime(seconds) {
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

function showStatus(message = "", error = false) {
  status.textContent = message;
  status.classList.toggle("error", error);
}

function refresh() {
  const idle = phase === "idle";
  const recording = phase === "recording";
  document.querySelector(".recorder").classList.toggle("recording", recording);
  recordLabel.textContent = recording ? "Stop recording" : "Start recording";
  record.disabled = !idle && !recording;
  upload.disabled = !idle;
  wordHints.disabled = !idle;
  retry.hidden = !lastClip;
  retry.disabled = !idle;
  secondPass.hidden = !lastClip || !reviewReady;
  secondPass.disabled = !idle;
  useReview.disabled = !idle;
  dismissReview.disabled = !idle;
  transcript.readOnly = !idle;
  clear.disabled = !idle || !transcript.value;
  translate.disabled = !idle || !transcript.value.trim();
  copy.disabled = !idle || !translation.value;
  target.disabled = !idle;
  byId("count").textContent = transcript.value.length + " / " + transcript.maxLength;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error("Could not reach the local server. Check that it is running.");
  }
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === "string" ? result.detail : "Check the input and try again.");
  }
  return result;
}

async function checkConnection() {
  const connection = byId("connection");
  try {
    const { ready, review_ready } = await request("health");
    reviewReady = Boolean(ready && review_ready);
    connection.textContent = ready ? "Local models ready" : "Models need setup";
    connection.classList.toggle("ready", ready);
  } catch {
    reviewReady = false;
    connection.textContent = "Local server unavailable";
    connection.classList.remove("ready");
  }
  refresh();
}

function clearReview() {
  reviewPanel.hidden = true;
  reviewTranscript.value = "";
}

async function transcribe(audio, name, recording = false, mode = "fast") {
  lastClip = { audio, name, recording };
  clearReview();
  phase = "working";
  showStatus(mode === "review" ? "Running the slower second pass…" : "Transcribing Bangla…");
  refresh();
  try {
    const form = new FormData();
    form.append("audio", audio, name);
    if (recording) form.append("recording", "true");
    if (wordHints.value.trim()) form.append("word_hints", wordHints.value.trim());
    if (mode === "review") form.append("mode", "review");
    const result = await request("transcribe", { method: "POST", body: form });
    if (mode === "review") {
      if (result.transcript === transcript.value) {
        showStatus("The second pass matched your current transcript.");
      } else {
        reviewTranscript.value = result.transcript;
        reviewPanel.hidden = false;
        showStatus("Compare the second pass with your current transcript.");
      }
    } else {
      transcript.value = result.transcript;
      translation.value = "";
      showStatus("Transcript ready.");
    }
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    phase = "idle";
    refresh();
  }
}

function playAudio(audio) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(audio);
  preview.src = previewUrl;
  preview.hidden = false;
}

async function toggleRecording() {
  if (phase === "recording") {
    if (recorder.state !== "inactive") recorder.stop();
    return;
  }
  if (phase !== "idle") return;

  if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
    showStatus("Microphone access needs localhost or HTTPS. You can upload audio here.", true);
    return;
  }

  let stream;
  let broken = false;
  phase = "permission";
  showStatus("Waiting for microphone permission…");
  refresh();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    const formats = ["audio/webm;codecs=opus", "audio/mp4", "audio/ogg;codecs=opus"];
    const mimeType = formats.find((format) => MediaRecorder.isTypeSupported(format));
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const chunks = [];
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("error", () => {
      broken = true;
      window.clearInterval(timer);
      stream.getTracks().forEach((track) => track.stop());
      phase = "idle";
      clipNote.textContent = idleClipNote;
      showStatus("Recording stopped unexpectedly. Try again.", true);
      refresh();
    }, { once: true });
    recorder.addEventListener("stop", () => {
      window.clearInterval(timer);
      stream.getTracks().forEach((track) => track.stop());
      if (broken) return;
      clipNote.textContent = idleClipNote;
      const type = chunks[0]?.type || recorder.mimeType;
      const audio = new Blob(chunks, { type });
      const extension = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
      playAudio(audio);
      void transcribe(audio, "recording." + extension, true);
    }, { once: true });

    recorder.start();
    phase = "recording";
    const start = performance.now();
    clipNote.textContent = "0:00 / " + recordingTime(maxSeconds);
    timer = window.setInterval(() => {
      const seconds = Math.min(maxSeconds, Math.floor((performance.now() - start) / 1000));
      clipNote.textContent = recordingTime(seconds) + " / " + recordingTime(maxSeconds);
      if (seconds === maxSeconds && recorder.state === "recording") recorder.stop();
    }, 200);
    showStatus("Recording…");
    refresh();
  } catch (error) {
    stream?.getTracks().forEach((track) => track.stop());
    phase = "idle";
    showStatus(error.name === "NotAllowedError"
      ? "Microphone access was denied. Allow it in browser settings or upload a file."
      : "Could not start the microphone. Check your recording device or upload a file.", true);
    refresh();
  }
}

record.addEventListener("click", toggleRecording);
upload.addEventListener("click", () => file.click());
retry.addEventListener("click", () => {
  if (!lastClip || phase !== "idle") return;
  void transcribe(lastClip.audio, lastClip.name, lastClip.recording);
});
secondPass.addEventListener("click", () => {
  if (!lastClip || phase !== "idle") return;
  void transcribe(lastClip.audio, lastClip.name, lastClip.recording, "review");
});
useReview.addEventListener("click", () => {
  transcript.value = reviewTranscript.value;
  clearReview();
  clearTranslation();
  showStatus("Second-pass transcript selected.");
  transcript.focus();
});
dismissReview.addEventListener("click", clearReview);
file.addEventListener("change", () => {
  const audio = file.files[0];
  file.value = "";
  if (!audio) return;
  if (audio.size > maxAudioBytes) {
    showStatus("Choose an audio file of 64 MB or less.", true);
    return;
  }
  playAudio(audio);
  void transcribe(audio, audio.name);
});

function clearTranslation() {
  translation.value = "";
  showStatus();
  refresh();
}

transcript.addEventListener("input", clearTranslation);
target.addEventListener("change", clearTranslation);
clear.addEventListener("click", () => {
  transcript.value = "";
  clearTranslation();
  transcript.focus();
});

translate.addEventListener("click", async () => {
  phase = "working";
  showStatus("Translating…");
  refresh();
  try {
    const result = await request("translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: transcript.value.trim(),
        target: target.value,
        preserve_lines: true,
      }),
    });
    translation.lang = target.value;
    translation.value = result.translation;
    showStatus("Translation ready.");
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    phase = "idle";
    refresh();
  }
});

copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(translation.value);
    showStatus("Translation copied.");
  } catch {
    translation.focus();
    translation.select();
    showStatus("Translation selected. Copy it using your device’s copy command.");
  }
});

refresh();
void checkConnection();
window.addEventListener("focus", checkConnection);
