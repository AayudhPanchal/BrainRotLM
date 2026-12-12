"""
Voice clean-up so cloned dialogue sounds like a real, clean recording.

Voice clones copy the *room* of their reference clip as well as the voice,
so a noisy reference (TV audio, laugh track, hiss) comes out as hiss in every
pause. This module removes that, in order of use:

    high_pass        remove rumble below speech
    reduce_noise     spectral gating: estimate the steady background noise
                     and subtract it per frequency (applied to reference clips
                     and to every generated line)
    gate_pauses      gently lower everything between words (breaths stay
                     audible, clicks and hiss don't)
    natural_pace     gently slow lines that are spoken too fast
    match_loudness   put every line at the same speech level, so characters
                     sound like they're in one conversation
    artifact_level   QA metric: loudest non-speech sound relative to speech
"""

from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import butter, sosfiltfilt

N_FFT = 1024
HOP = 256


def _db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def _rms_db(x: np.ndarray) -> float:
    return 20 * np.log10(max(float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0, 1e-9))


def high_pass(audio: np.ndarray, sr: int, cutoff_hz: float = 75.0) -> np.ndarray:
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def reduce_noise(audio: np.ndarray, sr: int, reduction_db: float = 18.0,
                 noise_percentile: float = 12.0) -> np.ndarray:
    """Spectral gating.

    The noise profile is the average spectrum of the quietest frames (the
    pauses). Each time-frequency bin is attenuated according to how close it
    is to that noise level; the gain mask is smoothed to avoid 'musical noise'.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < N_FFT * 4:
        return audio
    spec = librosa.stft(audio, n_fft=N_FFT, hop_length=HOP)
    mag = np.abs(spec)

    frame_energy = mag.sum(axis=0)
    quiet = frame_energy <= np.percentile(frame_energy, noise_percentile)
    noise = mag[:, quiet].mean(axis=1, keepdims=True) + 1e-9

    floor = _db_to_gain(-reduction_db)
    gain = np.clip(1.0 - 1.5 * noise / (mag + 1e-9), floor, 1.0)   # over-subtract 1.5x
    gain = uniform_filter(gain, size=(3, 5))                        # smooth over freq x time
    cleaned = librosa.istft(spec * gain, hop_length=HOP, length=len(audio))
    return cleaned.astype(np.float32)


def _speech_mask(n: int, sr: int, words: Sequence, pad: float) -> np.ndarray:
    """Boolean mask that is True inside (padded) word spans. Word times are relative to the clip."""
    mask = np.zeros(n, dtype=bool)
    for w in words:
        a = max(0, int((w.start - pad) * sr))
        b = min(n, int((w.end + pad) * sr))
        mask[a:b] = True
    return mask


def gate_pauses(audio: np.ndarray, sr: int, words: Sequence,
                floor_db: float = -22.0, pad: float = 0.07, fade: float = 0.04) -> np.ndarray:
    """Attenuate the gaps between words, with smooth fades so nothing clicks."""
    if not words:
        return audio
    mask = _speech_mask(len(audio), sr, words, pad).astype(np.float32)
    env = np.maximum(mask, _db_to_gain(floor_db))
    k = max(1, int(sr * fade))
    window = np.hanning(k * 2 + 1)
    env = np.convolve(env, window / window.sum(), mode="same")
    return (audio * env).astype(np.float32)


def natural_pace(audio: np.ndarray, sr: int, words: list,
                 max_rate: float = 3.6, max_slowdown: float = 0.78):
    """Slow down a line that's spoken faster than a natural pace.

    Clones copy their reference's tempo, and some references are rapid-fire.
    FFmpeg's `atempo` (time-stretch that keeps pitch) is applied only as much
    as needed to reach `max_rate` words/s, and never more than `max_slowdown`,
    which stays transparent for speech. Returns (audio, words) with word
    timings scaled to match.
    """
    import os
    import subprocess
    import tempfile

    import soundfile as sf

    from services.ffmpeg_utils import ffmpeg_exe
    from services.word_aligner import WordTiming

    if len(words) < 3:
        return audio, words
    span = words[-1].end - words[0].start
    rate = len(words) / max(span, 1e-3)
    if rate <= max_rate:
        return audio, words
    tempo = max(max_slowdown, max_rate / rate)

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
        sf.write(src, audio, sr)
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", src,
                        "-af", f"atempo={tempo:.4f}", dst], check=True)
        stretched, _ = sf.read(dst, dtype="float32")

    scale = 1 / tempo
    return stretched, [WordTiming(w.word, w.start * scale, w.end * scale) for w in words]


def match_loudness(audio: np.ndarray, sr: int, words: Sequence, target_db: float = -20.0) -> np.ndarray:
    """Scale so the *speech* (not the silence) sits at target_db RMS, then soft-limit peaks."""
    mask = _speech_mask(len(audio), sr, words, pad=0.0)
    speech = audio[mask] if mask.any() else audio
    return _soft_limit(audio * _db_to_gain(target_db - _rms_db(speech)))


def speech_level_db(audio: np.ndarray, sr: int, floor_db: float = 35.0) -> float:
    """RMS of the speech alone: 20 ms frames within `floor_db` of the loudest frame (pauses don't count)."""
    frame = max(1, int(sr * 0.02))
    n = len(audio) // frame
    if n == 0:
        return _rms_db(audio)
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    loud = rms >= rms.max() * _db_to_gain(-floor_db)
    return float(20 * np.log10(np.sqrt(np.mean(rms[loud] ** 2)) + 1e-12))


def level_speech(audio: np.ndarray, sr: int, target_db: float = -20.0) -> np.ndarray:
    """`audio` with its speech at `target_db` RMS, whatever level it was recorded at; peaks soft-limited.
    Reference clips are levelled this way so no character's reference is much louder or quieter than another's."""
    return _soft_limit(audio * _db_to_gain(target_db - speech_level_db(audio, sr)))


def _soft_limit(out: np.ndarray, knee: float = 0.7) -> np.ndarray:
    """Linear below `knee`, smoothly saturating above (no hard clipping)."""
    out = np.array(out, dtype=np.float32)
    over = np.abs(out) > knee
    out[over] = np.sign(out[over]) * (knee + (1 - knee) * np.tanh((np.abs(out[over]) - knee) / (1 - knee)))
    return out


def artifact_level(audio: np.ndarray, sr: int, words: Sequence,
                   min_gap: float = 0.25, edge: float = 0.10) -> float:
    """Loudest sound inside real pauses, in dB relative to the speech RMS (higher = worse).

    Only gaps of at least `min_gap` between words (plus lead-in and tail) count,
    keeping `edge` seconds clear of each word: Whisper's word boundaries are
    tight, so word tails and breaths right next to words aren't junk.
    """
    if not words:
        return 0.0
    duration = len(audio) / sr
    # The tail after the last word gets extra allowance: Whisper ends words early, so the
    # natural decay of the final syllable ("caches" -> "...sss") is not junk. Stray
    # fragments show up at the start of a line, which keeps the normal edge.
    tail_edge = 0.3
    bounds = ([(-edge, -edge)] + [(w.start, w.end) for w in words]
              + [(duration + edge, duration + edge)])
    bounds[-2] = (bounds[-2][0], bounds[-2][1] + tail_edge - edge)
    pauses = [(prev_end + edge, nxt_start - edge)
              for (_, prev_end), (nxt_start, _) in zip(bounds, bounds[1:])
              if nxt_start - prev_end >= min_gap and nxt_start - edge > prev_end + edge]

    speech_db = _rms_db(audio[_speech_mask(len(audio), sr, words, pad=0.0)])
    win = max(1, int(sr * 0.05))
    worst = -120.0
    for start, end in pauses:
        a, b = max(0, int(start * sr)), min(len(audio), int(end * sr))
        for i in range(a, max(a + 1, b - win + 1), win):
            worst = max(worst, _rms_db(audio[i:min(b, i + win)]))
    return worst - speech_db


def clean_reference(audio: np.ndarray, sr: int, head: float = 0.25, tail: float = 0.7,
                    denoise: bool = True) -> np.ndarray:
    """Prepare a reference clip for voice cloning.

    1. Denoise (stronger than per-line: the clip is long and has real pauses). Off for a person's
       recording: its texture is part of the voice the clone should copy.
    2. Fade the edges and pad with silence. The clone *continues* from the end
       of the reference, so a clip that stops mid-word (Dwight's ends on
       "chande-") makes every generated line start with a stray fragment.
    """
    audio = high_pass(audio, sr)
    if denoise:
        audio = reduce_noise(audio, sr, reduction_db=20.0, noise_percentile=10.0)
    fade = int(sr * 0.03)
    if len(audio) > 2 * fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        audio[:fade] *= ramp
        audio[-fade:] *= ramp[::-1]
    return np.concatenate([np.zeros(int(sr * head), np.float32), audio, np.zeros(int(sr * tail), np.float32)])
