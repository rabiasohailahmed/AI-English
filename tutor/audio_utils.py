"""WAV handling and recording-quality checks (so we never 'assess' unusable audio)."""
from __future__ import annotations

import io
import wave
from dataclasses import dataclass, field

import numpy as np

TARGET_SR = 16000
MAX_SECONDS = 60


class AudioError(Exception):
    """User-presentable audio problem."""


@dataclass
class AudioQuality:
    duration: float
    rms_dbfs: float
    peak: float
    clipping_ratio: float
    silence_ratio: float
    snr_db: float
    blocking: list[str] = field(default_factory=list)  # problems that make assessment meaningless
    warnings: list[str] = field(default_factory=list)  # problems that reduce reliability

    @property
    def ok(self) -> bool:
        return not self.blocking


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode a PCM WAV into mono float32 samples in [-1, 1]."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            ch, width, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError("The recording could not be read (it is not a valid WAV file). Please record again.") from exc
    if not frames:
        raise AudioError("The recording is empty. Check your microphone permission and record again.")
    if width == 2:
        x = np.frombuffer(frames[: len(frames) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        x = np.frombuffer(frames[: len(frames) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 3:
        b = np.frombuffer(frames[: len(frames) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    else:
        raise AudioError(f"Unsupported audio format ({width * 8}-bit).")
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    return x, sr


def resample(x: np.ndarray, sr_from: int, sr_to: int = TARGET_SR) -> np.ndarray:
    if sr_from == sr_to or len(x) == 0:
        return x
    if sr_from > sr_to:  # crude low-pass to limit aliasing
        k = max(1, int(round(sr_from / sr_to)))
        if k > 1:
            x = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
    n_out = int(round(len(x) * sr_to / sr_from))
    return np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)


def to_wav_bytes(x: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def analyze(x: np.ndarray, sr: int) -> AudioQuality:
    duration = len(x) / sr if sr else 0.0
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    frame = max(1, int(0.03 * sr))
    n = len(x) // frame
    if n == 0:
        return AudioQuality(duration, -120.0, peak, 0.0, 1.0, 0.0, blocking=["The recording is too short."])
    frames = x[: n * frame].reshape(n, frame)
    db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
    speech_db = db[db > -50]
    rms_db = float(np.mean(speech_db)) if len(speech_db) else -120.0
    silence = float(np.mean(db < -50))
    clipping = float(np.mean(np.abs(x) >= 0.999))
    snr = float(np.percentile(db, 90) - np.percentile(db, 10))
    q = AudioQuality(duration, rms_db, peak, clipping, silence, snr)
    if duration < 0.6:
        q.blocking.append("The recording is too short (under 0.6 seconds). Please read the whole text.")
    if duration > MAX_SECONDS:
        q.blocking.append(f"The recording is longer than {MAX_SECONDS} seconds. Practise one or two sentences at a time.")
    if peak < 0.01 or silence > 0.92:
        q.blocking.append("Almost no sound was captured. Check that the right microphone is selected and allowed, "
                          "then record again.")
    if not q.blocking:
        if clipping > 0.01:
            q.warnings.append("The audio is distorted (too loud / clipping). Move slightly away from the microphone.")
        if rms_db < -38:
            q.warnings.append("Your voice is very quiet. Move closer to the microphone or speak a little louder.")
        if snr < 12:
            q.warnings.append("There may be background noise. Results are less reliable – try a quieter place.")
    return q


def prepare(data: bytes) -> tuple[bytes, AudioQuality]:
    """Decode, analyse and convert a recording to 16 kHz mono 16-bit WAV."""
    x, sr = read_wav(data)
    quality = analyze(x, sr)
    return to_wav_bytes(resample(x, sr, TARGET_SR), TARGET_SR), quality
