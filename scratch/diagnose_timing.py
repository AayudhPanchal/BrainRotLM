"""Diagnostic: Analyze Whisper word-level timestamps and gaps in TTS audio."""
from faster_whisper import WhisperModel
import torch
import wave
import numpy as np

audio_path = "temp_files/audio.wav"

# 1. Audio analysis
with wave.open(audio_path, "rb") as wf:
    sr = wf.getframerate()
    frames = wf.getnframes()
    data = np.frombuffer(wf.readframes(frames), dtype=np.int16).astype(float)
    dur = frames / sr

print(f"Audio: {dur:.2f}s, {sr}Hz")

# Find noise floor (RMS of first 50ms)
noise_window = data[:int(sr * 0.05)]
noise_rms = np.sqrt(np.mean(noise_window**2))
print(f"First 50ms noise floor: RMS={noise_rms:.1f}")

# Find actual speech onset (first 50ms window with RMS > 5x noise floor)
threshold = max(noise_rms * 5, 500)
window_ms = 50
window_samples = int(sr * window_ms / 1000)
speech_onset_ms = None
for i in range(int(dur * 1000 / window_ms)):
    s = i * window_samples
    e = min(s + window_samples, len(data))
    rms = np.sqrt(np.mean(data[s:e]**2))
    if rms > threshold:
        speech_onset_ms = i * window_ms
        print(f"Speech onset: ~{speech_onset_ms}ms (RMS={rms:.0f}, threshold={threshold:.0f})")
        break

# 2. Whisper analysis
device = "cuda" if torch.cuda.is_available() else "cpu"
compute = "float16" if device == "cuda" else "int8"
model = WhisperModel("tiny", device=device, compute_type=compute)

segments, info = model.transcribe(
    audio_path, word_timestamps=True, language="en", vad_filter=True
)

all_words = []
for seg in segments:
    if seg.words:
        for w in seg.words:
            all_words.append((w.start, w.end, w.word.strip()))

print(f"\nWhisper detected {len(all_words)} words")
print(f"First word: '{all_words[0][2]}' at {all_words[0][0]:.3f}s")
print(f"Last word: '{all_words[-1][2]}' at {all_words[-1][1]:.3f}s")

# 3. Find all significant gaps (>200ms between consecutive words)
print(f"\n=== Gaps > 200ms between words ===")
gap_count = 0
for i in range(1, len(all_words)):
    gap = all_words[i][0] - all_words[i-1][1]
    if gap > 0.2:
        gap_count += 1
        print(f"  [{i-1:3d}] '{all_words[i-1][2]}' ends {all_words[i-1][1]:.2f}s"
              f"  -->  [{i:3d}] '{all_words[i][2]}' starts {all_words[i][0]:.2f}s"
              f"  (GAP: {gap:.2f}s)")
print(f"Total gaps > 200ms: {gap_count}")

# 4. Show first 20 words with timing
print(f"\n=== First 20 word timings ===")
for i in range(min(20, len(all_words))):
    s, e, w = all_words[i]
    gap = s - all_words[i-1][1] if i > 0 else s
    marker = f" <-- GAP {gap:.2f}s" if gap > 0.15 else ""
    marker = f" <-- LEADING {s:.2f}s" if i == 0 and s > 0.1 else marker
    print(f"  [{i:2d}] {s:6.3f}s - {e:6.3f}s  '{w}'{marker}")
