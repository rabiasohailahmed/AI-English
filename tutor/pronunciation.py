"""Pronunciation assessment.

Two methods, chosen automatically:

* ``azure``       – Azure Speech *Pronunciation Assessment* (dedicated service: per-word and per-phoneme scores).
                    Used when AZURE_SPEECH_KEY / AZURE_SPEECH_REGION are set.
* ``asr_compare`` – Fallback: Google Web Speech recognition + word alignment against the reference text.
                    This can only tell what the recogniser *heard*. A difference can be a recognition error,
                    so these results are labelled as unverified and never reported as confirmed mispronunciations.

The module never claims accuracy it did not measure and refuses to assess unusable audio.
"""
from __future__ import annotations

import difflib
import io
import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Optional

from . import audio_utils, phonetics
from .config import get_settings

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
FLAGGED = {"mispronounced", "needs_practice", "missed", "different", "close"}


class ServiceError(Exception):
    """A speech service could not be used (network, credentials, ...). Message is user-presentable."""


@dataclass
class HeardWord:
    word: str
    score: Optional[float] = None
    error_type: Optional[str] = None
    phonemes: list = field(default_factory=list)  # [(phoneme, score)]


@dataclass
class WordResult:
    expected: Optional[str]
    heard: Optional[str]
    status: str
    score: Optional[float] = None
    detail: str = ""

    @property
    def flagged(self) -> bool:
        return self.status in FLAGGED


@dataclass
class Assessment:
    method: str
    assessable: bool
    message: str = ""
    words: list = field(default_factory=list)
    transcript: str = ""
    overall: Optional[float] = None
    accuracy: Optional[float] = None
    fluency: Optional[float] = None
    prosody: Optional[float] = None
    completeness: Optional[float] = None
    asr_confidence: Optional[float] = None
    warnings: list = field(default_factory=list)

    @property
    def recognised_as_expected(self) -> int:
        return sum(1 for w in self.words if w.expected and w.status == "correct")

    @property
    def expected_count(self) -> int:
        return sum(1 for w in self.words if w.expected)


# ------------------------------------------------------------------ alignment
def tokenize_reference(text: str) -> list[tuple[str, str]]:
    """[(display_word, normalised_word)] – digits-only tokens are not assessed."""
    return [(m.group(), m.group().lower().replace("’", "'")) for m in _TOKEN_RE.finditer(text)]


def align(ref: list[str], heard: list[str]) -> list[tuple[str, Optional[int], Optional[int]]]:
    """Word alignment -> ops: ('equal'|'replace'|'missing'|'extra', ref_idx, heard_idx)."""
    ops: list[tuple[str, Optional[int], Optional[int]]] = []
    sm = difflib.SequenceMatcher(None, ref, heard, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            ops += [("equal", i1 + k, j1 + k) for k in range(i2 - i1)]
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            ops += [("replace", i1 + k, j1 + k) for k in range(n)]
            ops += [("missing", i1 + k, None) for k in range(n, i2 - i1)]
            ops += [("extra", None, j1 + k) for k in range(n, j2 - j1)]
        elif tag == "delete":
            ops += [("missing", i1 + k, None) for k in range(i2 - i1)]
        elif tag == "insert":
            ops += [("extra", None, j1 + k) for k in range(j2 - j1)]
    return ops


def _weak_sounds(h: HeardWord) -> str:
    weak = [f"{p} ({s:.0f})" for p, s in h.phonemes if s is not None and s < 60]
    return ("Weak sounds: " + ", ".join(weak)) if weak else ""


def build_word_results(reference_text: str, heard: list[HeardWord], method: str) -> list[WordResult]:
    ref = tokenize_reference(reference_text)
    heard_norm = [h.word.lower().replace("’", "'") for h in heard]
    results: list[WordResult] = []
    for op, i, j in align([n for _, n in ref], heard_norm):
        disp = ref[i][0] if i is not None else None
        hw = heard[j] if j is not None else None
        if op == "equal":
            if method == "azure" and hw.score is not None:
                if hw.score >= 80 and hw.error_type != "Mispronunciation":
                    status = "correct"
                elif hw.score >= 60:
                    status = "needs_practice"
                else:
                    status = "mispronounced"
                results.append(WordResult(disp, hw.word, status, hw.score, _weak_sounds(hw)))
            else:
                results.append(WordResult(disp, hw.word, "correct", None,
                                          "Recognised as expected (pronunciation accuracy was not measured)."))
        elif op == "replace":
            sim = phonetics.similarity(ref[i][1], hw.word)
            if method == "azure" and hw.score is not None and hw.score < 60:
                results.append(WordResult(disp, hw.word, "mispronounced", hw.score,
                                          f"Heard as “{hw.word}”. " + _weak_sounds(hw)))
            elif method == "azure":
                results.append(WordResult(disp, hw.word, "different", hw.score,
                                          f"The service heard “{hw.word}” clearly instead of “{disp}”. "
                                          "You may have said a different word."))
            elif sim >= 0.6:
                results.append(WordResult(disp, hw.word, "close", None,
                                          f"The recogniser heard “{hw.word}” (sounds similar). This may be a small "
                                          "pronunciation difference OR a recognition error – not confirmed."))
            else:
                results.append(WordResult(disp, hw.word, "different", None,
                                          f"The recogniser heard “{hw.word}” instead. This may be a different word, "
                                          "an unclear sound, OR a recognition error – not confirmed."))
        elif op == "missing":
            note = ("No speech was detected for this word." if method == "azure" else
                    "The recogniser did not return this word. You may have skipped it, or it may have been "
                    "quiet/unclear – not confirmed.")
            results.append(WordResult(disp, None, "missed", None, note))
        else:
            results.append(WordResult(None, hw.word, "extra", hw.score, "Extra word that is not in the text."))
    return results


# --------------------------------------------------------------- Azure service
def parse_azure_results(json_strings: list[str]) -> tuple[list[HeardWord], dict]:
    """Parse Azure SpeechServiceResponse JSON (one per recognised phrase)."""
    heard: list[HeardWord] = []
    sums = {"AccuracyScore": 0.0, "FluencyScore": 0.0, "PronScore": 0.0, "ProsodyScore": 0.0}
    counts = {k: 0 for k in sums}
    for raw in json_strings:
        try:
            nbest = json.loads(raw)["NBest"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        words = nbest.get("Words", []) or []
        kept = 0
        for w in words:
            pa = w.get("PronunciationAssessment", {}) or {}
            etype = pa.get("ErrorType")
            if etype == "Omission":  # Azure lists words that were NOT spoken – not heard words
                continue
            phonemes = [(p.get("Phoneme", "?"), (p.get("PronunciationAssessment", {}) or {}).get("AccuracyScore"))
                        for p in (w.get("Phonemes") or [])]
            heard.append(HeardWord(w.get("Word", ""), pa.get("AccuracyScore"), etype, phonemes))
            kept += 1
        top = nbest.get("PronunciationAssessment", {}) or {}
        for key in sums:
            if top.get(key) is not None and kept:
                sums[key] += float(top[key]) * kept
                counts[key] += kept
    scores = {k: (sums[k] / counts[k] if counts[k] else None) for k in sums}
    return heard, scores


def _azure_recognize(wav_path: str, reference_text: str, key: str, region: str, timeout: float = 60.0) -> list[str]:
    try:
        import azure.cognitiveservices.speech as speechsdk
    except ImportError as exc:
        raise ServiceError("The Azure Speech SDK is not installed (pip install azure-cognitiveservices-speech).") from exc

    speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
    speech_config.speech_recognition_language = "en-US"
    audio_config = speechsdk.audio.AudioConfig(filename=wav_path)
    pa_config = speechsdk.PronunciationAssessmentConfig(
        reference_text=reference_text,
        grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
        granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
        enable_miscue=True)
    try:
        pa_config.phoneme_alphabet = "IPA"
    except Exception:
        pass
    try:
        pa_config.enable_prosody_assessment()
    except Exception:
        pass
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
    pa_config.apply_to(recognizer)

    done = threading.Event()
    results: list[str] = []
    errors: list[str] = []

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            raw = evt.result.properties.get(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
            if raw:
                results.append(raw)

    def on_canceled(evt):
        details = evt.cancellation_details
        if details.reason == speechsdk.CancellationReason.Error:
            errors.append(str(details.error_details))
        done.set()

    recognizer.recognized.connect(on_recognized)
    recognizer.session_stopped.connect(lambda _e: done.set())
    recognizer.canceled.connect(on_canceled)
    recognizer.start_continuous_recognition()
    finished = done.wait(timeout)
    recognizer.stop_continuous_recognition()

    if errors and not results:
        msg = errors[0]
        if "401" in msg or "uthentication" in msg or "403" in msg:
            raise ServiceError("Azure rejected the speech key or region. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION.")
        if "onnect" in msg or "WebSocket" in msg:
            raise ServiceError("Could not connect to the Azure speech service. Check your internet connection.")
        raise ServiceError(f"Azure speech error: {msg[:200]}")
    if not finished and not results:
        raise ServiceError("The Azure speech service timed out.")
    if not results:
        raise ServiceError("No speech was recognised in the recording.")
    return results


def _assess_azure(wav: bytes, reference_text: str) -> tuple[list[HeardWord], dict]:
    s = get_settings()
    fd, path = tempfile.mkstemp(suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(wav)
        raw = _azure_recognize(path, reference_text, s.azure_speech_key, s.azure_speech_region)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    heard, scores = parse_azure_results(raw)
    if not heard:
        raise ServiceError("No speech was recognised in the recording.")
    return heard, scores


# ------------------------------------------------------------- fallback (ASR)
def _recognize_google(wav: bytes) -> tuple[str, Optional[float]]:
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise ServiceError("The 'SpeechRecognition' package is not installed (pip install SpeechRecognition).") from exc
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav)) as source:
            audio = recognizer.record(source)
        result = recognizer.recognize_google(audio, language="en-US", show_all=True)
    except sr.UnknownValueError:
        return "", None
    except sr.RequestError as exc:
        raise ServiceError("Could not reach the speech-recognition service. Check your internet connection. "
                           f"({str(exc)[:120]})") from exc
    except Exception as exc:
        raise ServiceError(f"Speech recognition failed: {exc.__class__.__name__}") from exc
    if not isinstance(result, dict) or not result.get("alternative"):
        return "", None
    alt = result["alternative"][0]
    return alt.get("transcript", ""), alt.get("confidence")


# ------------------------------------------------------------------ public API
LIMITATION_AZURE = ("Scores are automatic estimates from Azure Pronunciation Assessment. They are helpful guidance, "
                    "not a perfect or official judgement – accents, microphones and noise all affect them.")
LIMITATION_ASR = ("Basic mode (no pronunciation-assessment service configured): the app only compares what a "
                  "speech recogniser HEARD with the text. A difference can be a recognition error, so nothing here "
                  "is a confirmed mispronunciation, and pronunciation accuracy is NOT measured. "
                  "Add Azure Speech keys for real per-word and per-sound scores.")


def limitation_text(method: str) -> str:
    return LIMITATION_AZURE if method == "azure" else LIMITATION_ASR


def assess(wav_bytes: bytes, reference_text: str) -> Assessment:
    s = get_settings()
    method = "azure" if s.azure_enabled else "asr_compare"
    ref = tokenize_reference(reference_text)
    if not ref:
        return Assessment(method, False, "There are no English words to assess in the text.")
    try:
        wav, quality = audio_utils.prepare(wav_bytes)
    except audio_utils.AudioError as exc:
        return Assessment(method, False, str(exc))
    if not quality.ok:
        return Assessment(method, False, " ".join(quality.blocking), warnings=list(quality.warnings))

    warnings = list(quality.warnings)
    heard: list[HeardWord] = []
    scores: dict = {}
    transcript = ""
    confidence: Optional[float] = None

    if method == "azure":
        try:
            heard, scores = _assess_azure(wav, reference_text)
        except ServiceError as exc:
            warnings.append(f"Azure assessment was not available ({exc}) – used basic speech-recognition comparison instead.")
            method = "asr_compare"
    if method == "asr_compare":
        try:
            transcript, confidence = _recognize_google(wav)
        except ServiceError as exc:
            return Assessment(method, False, str(exc), warnings=warnings)
        words = [m.group().lower() for m in _TOKEN_RE.finditer(transcript)]
        if not words:
            return Assessment(method, False,
                              "No speech could be recognised. Speak clearly, closer to the microphone, in a quiet place, "
                              "and try again. (This is a recognition result, not a judgement of your pronunciation.)",
                              warnings=warnings)
        heard = [HeardWord(w) for w in words]
        if confidence is not None and confidence < 0.6:
            warnings.append(f"The recogniser's confidence was low ({confidence:.0%}). Treat the results as uncertain "
                            "and try recording again in a quieter place.")
    if not transcript:
        transcript = " ".join(h.word for h in heard)

    word_results = build_word_results(reference_text, heard, method)
    attempted = sum(1 for w in word_results if w.expected and w.status != "missed")
    completeness = 100.0 * attempted / len(ref)
    out = Assessment(method=method, assessable=True, words=word_results, transcript=transcript,
                     completeness=completeness, asr_confidence=confidence, warnings=warnings)
    if method == "azure":
        out.accuracy, out.fluency = scores.get("AccuracyScore"), scores.get("FluencyScore")
        out.overall, out.prosody = scores.get("PronScore"), scores.get("ProsodyScore")
    return out


def to_db_words(a: Assessment) -> list[dict]:
    return [{"expected": w.expected, "heard": w.heard, "status": w.status, "score": w.score,
             "flagged": w.flagged} for w in a.words]
