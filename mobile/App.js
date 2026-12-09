import { useEffect, useRef, useState } from "react";
import {
  ActivityIndicator, KeyboardAvoidingView, Platform, Pressable,
  ScrollView, StatusBar, StyleSheet, Switch, Text, TextInput, View,
} from "react-native";
import {
  AudioModule, RecordingPresets, setAudioModeAsync, useAudioRecorder,
} from "expo-audio";
import { File, Paths } from "expo-file-system";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";

const maxSeconds = 5 * 60;
const savedServer = new File(Paths.document, "bangla-server.txt");

function recordingTime(seconds) {
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

function initialServer() {
  try {
    return savedServer.exists ? savedServer.textSync() : process.env.EXPO_PUBLIC_SERVER_URL || "";
  } catch {
    return "";
  }
}

async function request(server, route, options = {}) {
  const abort = new AbortController();
  const timeout = setTimeout(() => abort.abort(), route === "health" ? 5000 : 15 * 60 * 1000);
  try {
    let response;
    try {
      response = await fetch(server + "/api/" + route, { ...options, signal: abort.signal });
    } catch {
      if (abort.signal.aborted && route !== "health") {
        throw new Error("Processing timed out. Try a shorter clip or translate in sections.");
      }
      throw new Error("Could not reach the server. Check the address and your Wi-Fi.");
    }
    const result = await response.json().catch(() => null);
    if (!response.ok || !result) {
      throw new Error(typeof result?.detail === "string" ? result.detail : "Check the input and server address.");
    }
    return result;
  } finally {
    clearTimeout(timeout);
  }
}

function Button({ label, onPress, disabled, secondary = false, selected = false }) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ disabled, selected }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [
        styles.button, secondary && styles.secondary, selected && styles.selected,
        (pressed || disabled) && styles.dimmed,
      ]}
    >
      <Text style={[styles.buttonLabel, secondary && styles.secondaryLabel]}>{label}</Text>
    </Pressable>
  );
}

function Translator() {
  const [address, setAddress] = useState(initialServer);
  const [server, setServer] = useState("");
  const [phase, setPhase] = useState("idle");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [seconds, setSeconds] = useState(0);
  const [wordHints, setWordHints] = useState("");
  const [reviewReady, setReviewReady] = useState(false);
  const [reviewPass, setReviewPass] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [translation, setTranslation] = useState("");
  const [target, setTarget] = useState("en");
  const recordingStarted = useRef(null);
  const phaseRef = useRef("idle");
  const recorder = useAudioRecorder({
    ...RecordingPresets.HIGH_QUALITY,
    numberOfChannels: 1,
  });
  const idle = phase === "idle";
  const recording = phase === "recording";

  function changePhase(next) {
    phaseRef.current = next;
    setPhase(next);
  }

  function notice(message = "", failure = "") {
    setStatus(message);
    setError(failure);
  }

  async function connect() {
    if (phaseRef.current !== "idle") return;
    const url = address.trim().replace(/\/+$/, "");
    if (!/^https?:\/\/[^/\s?#@]+(?::\d+)?$/i.test(url)) {
      notice("", "Enter your server address, including http:// or https://.");
      return;
    }
    changePhase("connecting");
    notice("Connecting…");
    try {
      const result = await request(url, "health");
      if (typeof result.ready !== "boolean") throw new Error("This address is not a Bangla Voice server.");
      if (!result.ready) throw new Error("Download the models on the computer first.");
      setServer(url);
      setReviewReady(Boolean(result.review_ready));
      if (!result.review_ready) setReviewPass(false);
      try {
        savedServer.write(url);
      } catch {
        // The current session can still use the address.
      }
      notice("Connected to your computer.");
    } catch (failure) {
      setServer("");
      notice("", failure.message);
    } finally {
      changePhase("idle");
    }
  }

  async function startRecording() {
    if (phaseRef.current !== "idle") return;
    changePhase("permission");
    notice("Waiting for microphone permission…");
    try {
      const permission = await AudioModule.requestRecordingPermissionsAsync();
      if (!permission.granted) throw new Error("Allow microphone access in your phone settings.");
      await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
      recordingStarted.current = Date.now();
      setSeconds(0);
      changePhase("recording");
      notice("Recording Bangla…");
    } catch (failure) {
      await setAudioModeAsync({ allowsRecording: false }).catch(() => {});
      notice("", failure.message || "Could not start the microphone.");
      changePhase("idle");
    }
  }

  async function stopRecording() {
    if (phaseRef.current !== "recording") return;
    changePhase("working");
    notice(reviewPass ? "Running the slower second pass…" : "Transcribing Bangla…");
    let audio;
    try {
      await recorder.stop();
      if (!recorder.uri) throw new Error("No recording was captured. Try again.");
      audio = new File(recorder.uri);
      const form = new FormData();
      form.append("audio", { uri: recorder.uri, name: "recording.m4a", type: "audio/mp4" });
      form.append("recording", "true");
      if (reviewPass) form.append("mode", "review");
      if (wordHints.trim()) form.append("word_hints", wordHints.trim());
      const result = await request(server, "transcribe", { method: "POST", body: form });
      setTranscript(result.transcript);
      setTranslation("");
      notice("Transcript ready.");
    } catch (failure) {
      notice("", failure.message);
    } finally {
      await setAudioModeAsync({ allowsRecording: false }).catch(() => {});
      try {
        if (audio?.exists) audio.delete();
      } catch {
        // The recording is kept in the OS cache if deletion fails.
      }
      changePhase("idle");
    }
  }

  useEffect(() => {
    if (!recording) return;
    const timer = setInterval(() => {
      const elapsed = Math.min(maxSeconds, Math.floor((Date.now() - recordingStarted.current) / 1000));
      setSeconds(elapsed);
      if (elapsed === maxSeconds) void stopRecording();
    }, 200);
    return () => clearInterval(timer);
  }, [recording, recorder, server, wordHints, reviewPass]);

  async function translate() {
    if (phaseRef.current !== "idle" || !transcript.trim()) return;
    changePhase("working");
    notice("Translating…");
    try {
      const result = await request(server, "translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: transcript.trim(), target, preserve_lines: true }),
      });
      setTranslation(result.translation);
      notice("Translation ready.");
    } catch (failure) {
      notice("", failure.message);
    } finally {
      changePhase("idle");
    }
  }

  return (
    <SafeAreaView style={styles.screen}>
      <StatusBar barStyle="dark-content" />
      <KeyboardAvoidingView style={styles.screen} behavior={Platform.OS === "ios" ? "padding" : undefined}>
        <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
          <Text style={styles.title} accessibilityRole="header">Bangla Voice Translator</Text>
          <View style={styles.card}>
            <Text style={styles.heading} accessibilityRole="header">Local server</Text>
            <TextInput
              style={styles.address}
              accessibilityLabel="Local server address"
              placeholder="http://192.168.1.10:8000"
              placeholderTextColor="#78748a"
              value={address}
              onChangeText={(value) => { setAddress(value); setServer(""); notice(); }}
              autoCapitalize="none"
              autoCorrect={false}
              keyboardType="url"
              editable={idle}
            />
            <Button label={server ? "Check connection" : "Connect"} onPress={connect} disabled={!idle} secondary />
          </View>

          <View style={[styles.card, styles.recorder]}>
            <Text style={styles.note}>Name or word hints (optional)</Text>
            <TextInput
              style={[styles.address, styles.wordHints]}
              accessibilityLabel="Name or word hints, separated by commas"
              placeholder="চট্টগ্রামের, জাফলংয়ে"
              placeholderTextColor="#78748a"
              autoCorrect={false}
              value={wordHints}
              onChangeText={setWordHints}
              maxLength={300}
              editable={idle}
            />
            {server && reviewReady && (
              <View style={styles.reviewOption}>
                <Text style={styles.note}>Use slower recognizer</Text>
                <Switch
                  accessibilityLabel="Use the slower second-pass recognizer"
                  value={reviewPass}
                  onValueChange={setReviewPass}
                  disabled={!idle}
                />
              </View>
            )}
            <Button
              label={recording ? "Stop recording" : "Start recording"}
              onPress={recording ? stopRecording : startRecording}
              disabled={!server || (!idle && !recording)}
            />
            <Text style={styles.note}>{recording
              ? recordingTime(seconds) + " / " + recordingTime(maxSeconds)
              : "Record up to 5 minutes"}</Text>
          </View>

          {Boolean(status || error) && (
            <View style={styles.statusRow}>
              {!idle && !recording && <ActivityIndicator color="#5d43c1" />}
              <Text accessibilityLiveRegion="polite" style={error ? styles.error : styles.note}>{error || status}</Text>
            </View>
          )}

          <View style={styles.card}>
            <Text style={styles.heading} accessibilityRole="header">Bangla transcript</Text>
            <TextInput
              style={styles.transcript}
              accessibilityLabel="Bangla transcript"
              multiline
              textAlignVertical="top"
              placeholder="আপনার বাংলা লেখা এখানে দেখা যাবে।"
              placeholderTextColor="#78748a"
              maxLength={30000}
              value={transcript}
              editable={idle}
              onChangeText={(value) => { setTranscript(value); setTranslation(""); }}
            />
            <Text style={styles.note}>Edit the text before translating.</Text>
          </View>

          <View style={styles.card}>
            <Text style={styles.heading} accessibilityRole="header">Translation</Text>
            <View style={styles.languages}>
              {[["en", "English"], ["hi", "Hindi"]].map(([code, label]) => (
                <Button key={code} label={label} secondary selected={target === code} disabled={!idle}
                  onPress={() => { if (target !== code) setTranslation(""); setTarget(code); }} />
              ))}
            </View>
            <Text selectable={Boolean(translation)} style={translation ? styles.output : styles.note}>
              {translation || "Your translation will appear here."}
            </Text>
            <Button label="Translate" onPress={translate} disabled={!idle || !server || !transcript.trim()} />
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><Translator /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: "#f7f6fc" },
  content: { padding: 20, gap: 14, width: "100%", maxWidth: 560, alignSelf: "center" },
  title: { color: "#222039", fontSize: 29, lineHeight: 35, letterSpacing: -0.8, fontWeight: "800", marginBottom: 6 },
  card: { borderWidth: 1, borderColor: "#dfdced", borderRadius: 16, padding: 14, gap: 10, backgroundColor: "#fff" },
  recorder: { backgroundColor: "#efe9ff", alignItems: "center", padding: 20 },
  wordHints: { width: "100%", backgroundColor: "#fff" },
  reviewOption: { flexDirection: "row", alignItems: "center", gap: 8 },
  heading: { color: "#222039", fontSize: 17, fontWeight: "700" },
  note: { color: "#625e76", fontSize: 14, flexShrink: 1 },
  error: { color: "#9a2838", fontSize: 14, flexShrink: 1 },
  statusRow: { flexDirection: "row", gap: 8, alignItems: "center" },
  button: { alignItems: "center", justifyContent: "center", minHeight: 44, borderRadius: 10, paddingHorizontal: 16, backgroundColor: "#5d43c1" },
  secondary: { backgroundColor: "#fff", borderWidth: 1, borderColor: "#dfdced" },
  selected: { backgroundColor: "#efe9ff", borderColor: "#a698d6" },
  buttonLabel: { color: "#fff", fontSize: 15, fontWeight: "700" },
  secondaryLabel: { color: "#4b32a8" },
  dimmed: { opacity: 0.55 },
  address: { padding: 10, minHeight: 44, borderColor: "#dfdced", borderWidth: 1, borderRadius: 8, fontSize: 15, color: "#222039" },
  transcript: { minHeight: 108, color: "#222039", fontSize: 17, padding: 0 },
  output: { color: "#222039", fontSize: 17, lineHeight: 23 },
  languages: { flexDirection: "row", gap: 8, flexWrap: "wrap" },
});
