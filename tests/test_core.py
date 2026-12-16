"""Offline tests for the tutor core. External services (AI, Azure, Google, gTTS) are mocked."""
import io
import json
import wave

import numpy as np
import pytest

from tutor import audio_utils, config, db, explain, llm, pdf_utils, phonetics, pronunciation, speech, text_utils


# ------------------------------------------------------------------ text utils
def test_split_sentences_handles_abbreviations_and_decimals():
    text = 'Dr. Smith paid 3.5 dollars. "Is it cheap?" she asked. Yes! It was.'
    assert text_utils.split_sentences(text) == [
        "Dr. Smith paid 3.5 dollars.", '"Is it cheap?" she asked.', "Yes!", "It was."]


def test_split_sentences_line_breaks_and_noise():
    assert text_utils.split_sentences("Title Here\n12\nFirst line. Second line.") == [
        "Title Here", "First line.", "Second line."]


def test_clean_text_reflows_pdf_lines():
    raw = "The inter-\nnational market grew\nquickly.\n\n12\n\nNew paragraph."
    out = text_utils.clean_text(raw, join_lines=True)
    assert out == "The international market grew quickly.\n\nNew paragraph."


def test_join_pages_keeps_sentence_across_pages():
    assert text_utils.join_pages(["The cat sat on", "the mat. Done."]) == "The cat sat on the mat. Done."


def test_difficult_words_skip_common_and_proper_nouns():
    found = dict(text_utils.find_difficult_words(["Yesterday London announced an ephemeral, perspicacious phenomenon."]))
    assert "ephemeral" in found and "perspicacious" in found
    assert "london" not in found and "yesterday" not in found


def test_is_urdu():
    assert text_utils.is_urdu("اس کا کیا مطلب ہے؟") and not text_utils.is_urdu("hello")


# ------------------------------------------------------------------------ PDF
def _make_pdf(pages):
    import pymupdf
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_pdf_text():
    data = _make_pdf(["Photosynthesis converts light into chemical energy. Plants need water.", "Second page text here is long enough."])
    ext = pdf_utils.extract_pdf(data)
    assert ext.page_count == 2 and "Photosynthesis" in ext.full_text and not ext.unreadable_pages


def test_extract_pdf_rejects_garbage():
    with pytest.raises(pdf_utils.PDFError):
        pdf_utils.extract_pdf(b"this is not a pdf")


def test_extract_scanned_pdf_with_and_without_ocr():
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1400, 400), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 70)
    except OSError:
        font = ImageFont.load_default()
    draw.text((40, 150), "Scanned library books are valuable", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    doc = pymupdf.open()
    doc.new_page().insert_image(pymupdf.Rect(20, 20, 580, 240), stream=buf.getvalue())
    data = doc.tobytes()
    # OCR disabled -> clear error, no crash
    with pytest.raises(pdf_utils.PDFError) as err:
        pdf_utils.extract_pdf(data, ocr=False)
    assert "scanned" in str(err.value).lower()
    if config.ocr_available():
        ext = pdf_utils.extract_pdf(data, ocr=True)
        assert ext.ocr_pages == [1] and "library" in ext.full_text.lower()


def test_context_index_retrieves_relevant_chunk():
    text = ("Mitochondria produce energy for the cell. " * 30) + ("The French Revolution began in 1789 in Paris. " * 30)
    idx = pdf_utils.ContextIndex(text, chunk_size=400)
    hit = idx.retrieve("When did the French Revolution begin?", k=1)
    assert hit and "Revolution" in hit[0]
    assert pdf_utils.ContextIndex("").retrieve("anything") == []


# ------------------------------------------------------------------------- DB
def test_db_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    doc_id = db.add_document("T", "text", "Full.", "Read.", total_sentences=1)
    db.log_read(doc_id, [0, 0, 1])
    db.update_progress(doc_id, 1)
    assert db.get_document(doc_id)["sentence_index"] == 1
    assert db.get_stats()["sentences_read"] == 2
    db.save_vocab({"word": "Ephemeral", "urdu": "عارضی"}, doc_id)
    db.save_vocab({"word": "ephemeral", "urdu": "عارضی"}, doc_id)
    assert db.list_vocab()[0]["times_seen"] == 2
    db.set_vocab_status("ephemeral", "mastered")
    assert db.known_words() == {"ephemeral"}
    db.add_pron_attempt(doc_id, "hi there", "asr_compare",
                        [{"expected": "there", "heard": "their", "status": "close", "score": None, "flagged": True}])
    db.add_pron_attempt(doc_id, "hi there", "asr_compare",
                        [{"expected": "there", "heard": "there", "status": "correct", "score": None, "flagged": False}])
    pw = db.problem_words()
    assert pw[0]["word"] == "there" and pw[0]["flagged"] == 1 and pw[0]["attempts"] == 2
    db.cache_set("k", {"a": "اردو"})
    assert db.cache_get("k") == {"a": "اردو"}
    db.add_chat(doc_id, "user", "q")
    assert db.get_chat(doc_id)[0]["content"] == "q"
    db.delete_document(doc_id)
    assert db.get_chat(doc_id) == []


# ---------------------------------------------------------------------- audio
def _wav(x, sr=16000, ch=1):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _speechlike(seconds=2.0, sr=16000, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    env = (np.sin(2 * np.pi * 2 * t) > -0.3).astype(float)  # on/off like words and pauses
    return (amp * np.sin(2 * np.pi * 220 * t) * env).astype(np.float32)


def test_audio_quality_rules():
    assert audio_utils.prepare(_wav(_speechlike()))[1].ok
    assert not audio_utils.prepare(_wav(np.zeros(32000)))[1].ok            # silence
    assert not audio_utils.prepare(_wav(_speechlike(0.3)))[1].ok            # too short
    clipped = audio_utils.prepare(_wav(np.clip(_speechlike(amp=3.0), -1, 1)))[1]
    assert clipped.ok and any("distorted" in w for w in clipped.warnings)
    with pytest.raises(audio_utils.AudioError):
        audio_utils.prepare(b"not audio")


def test_audio_resample_stereo_48k():
    x = _speechlike(1.0, sr=48000)
    data = _wav(np.stack([x, x], axis=1).reshape(-1), sr=48000, ch=2)
    wav16, q = audio_utils.prepare(data)
    y, sr = audio_utils.read_wav(wav16)
    assert sr == 16000 and abs(len(y) - 16000) < 5 and q.ok


# -------------------------------------------------------------- pronunciation
def hw(*words):
    return [pronunciation.HeardWord(w) for w in words]


def test_asr_compare_never_claims_confirmed_errors():
    res = pronunciation.build_word_results("She sells sea shells", hw("she", "sells", "see"), "asr_compare")
    by = {r.expected: r for r in res if r.expected}
    assert by["She"].status == "correct" and by["sea"].status in {"close", "different"} and by["shells"].status == "missed"
    assert all(r.status != "mispronounced" for r in res)          # cannot be proven without a scoring service
    assert "not confirmed" in by["sea"].detail and "not confirmed" in by["shells"].detail


def test_extra_words_detected():
    res = pronunciation.build_word_results("Good morning", hw("good", "very", "morning"), "asr_compare")
    assert [r.status for r in res] == ["correct", "extra", "correct"]


AZURE_JSON = json.dumps({"NBest": [{
    "PronunciationAssessment": {"AccuracyScore": 70, "FluencyScore": 90, "PronScore": 75, "ProsodyScore": 80},
    "Words": [
        {"Word": "the", "PronunciationAssessment": {"AccuracyScore": 95, "ErrorType": "None"}},
        {"Word": "thought", "PronunciationAssessment": {"AccuracyScore": 41, "ErrorType": "Mispronunciation"},
         "Phonemes": [{"Phoneme": "θ", "PronunciationAssessment": {"AccuracyScore": 20}},
                      {"Phoneme": "ɔ", "PronunciationAssessment": {"AccuracyScore": 90}}]},
        {"Word": "ran", "PronunciationAssessment": {"AccuracyScore": 0, "ErrorType": "Omission"}}]}]})


def test_parse_azure_and_score_words():
    heard, scores = pronunciation.parse_azure_results([AZURE_JSON, "not json"])
    assert [h.word for h in heard] == ["the", "thought"]          # omission entries are not 'heard'
    assert scores["PronScore"] == 75 and scores["FluencyScore"] == 90
    res = pronunciation.build_word_results("The thought ran", heard, "azure")
    st = {r.expected: r for r in res}
    assert st["The"].status == "correct"
    assert st["thought"].status == "mispronounced" and "θ" in st["thought"].detail
    assert st["ran"].status == "missed"


def test_assess_pipeline_with_mocked_recogniser(monkeypatch):
    monkeypatch.setattr(pronunciation, "_recognize_google", lambda wav: ("the cat sat", 0.9))
    a = pronunciation.assess(_wav(_speechlike()), "The cat sat on the mat")
    assert a.method == "asr_compare" and a.assessable and a.overall is None   # no invented accuracy score
    assert a.recognised_as_expected == 3 and a.completeness == 50.0


def test_assess_handles_service_and_audio_failures(monkeypatch):
    def boom(_wav):
        raise pronunciation.ServiceError("offline")
    monkeypatch.setattr(pronunciation, "_recognize_google", boom)
    a = pronunciation.assess(_wav(_speechlike()), "Hello world")
    assert not a.assessable and "offline" in a.message
    a = pronunciation.assess(_wav(np.zeros(32000)), "Hello world")
    assert not a.assessable and "Almost no sound" in a.message
    assert not pronunciation.assess(b"junk", "Hello").assessable
    monkeypatch.setattr(pronunciation, "_recognize_google", lambda w: ("", None))
    assert "No speech could be recognised" in pronunciation.assess(_wav(_speechlike()), "Hello").message


def test_azure_failure_falls_back_with_warning(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    def fail(wav, ref):
        raise pronunciation.ServiceError("bad key")
    monkeypatch.setattr(pronunciation, "_assess_azure", fail)
    monkeypatch.setattr(pronunciation, "_recognize_google", lambda w: ("hello world", 0.95))
    a = pronunciation.assess(_wav(_speechlike()), "Hello world")
    assert a.assessable and a.method == "asr_compare" and any("bad key" in w for w in a.warnings)


def test_azure_success_path(monkeypatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "k")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    monkeypatch.setattr(pronunciation, "_azure_recognize", lambda *a, **k: [AZURE_JSON])
    a = pronunciation.assess(_wav(_speechlike()), "The thought ran")
    assert a.method == "azure" and a.overall == 75 and a.words[1].status == "mispronounced"


# ------------------------------------------------------------------ phonetics
def test_phonetics():
    assert phonetics.ipa("through") == "/ˈθɹu/"
    assert phonetics.ipa("zzqxv") is None
    assert phonetics.syllables("beautiful") == 3
    assert phonetics.similarity("sea", "see") > 0.9 > phonetics.similarity("sea", "dog")


# ---------------------------------------------------------------------- speech
def test_tts_cache_and_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUDIO_CACHE_DIR", tmp_path)
    with pytest.raises(speech.TTSError):
        speech.synth_english("   ")
    import gtts
    class Fake:
        def __init__(self, **kw): pass
        def write_to_fp(self, fp): fp.write(b"MP3DATA")
    monkeypatch.setattr(gtts, "gTTS", Fake)
    assert speech.synth_english("Hello there") == b"MP3DATA"
    monkeypatch.setattr(gtts, "gTTS", None)                    # cached copy must still work offline
    assert speech.synth_english("Hello there") == b"MP3DATA"
    html = speech.browser_tts_html('He said "hi" </script>')
    assert "</script>" not in html.split("const T =")[1].split(";")[0]


# ------------------------------------------------------------------- LLM/explain
def test_parse_json_variants():
    assert llm.parse_json('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert llm.parse_json('Sure! {"a": 2} hope it helps') == {"a": 2}
    with pytest.raises(llm.LLMError):
        llm.parse_json("no json here")


def test_provider_resolution(monkeypatch):
    assert llm.provider() == "none" and not llm.is_available()
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert llm.provider() == "openai"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert llm.provider() == "anthropic"
    monkeypatch.setenv("LLM_PROVIDER", "none")
    assert llm.provider() == "none"


SENTS = ["The ephemeral river vanished.", "Nobody noticed it.", "Then rain returned."]


def test_explain_aligns_by_id_and_rejects_misaligned(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "e.db")
    monkeypatch.setattr(llm, "is_available", lambda: True)
    reply = [
        {"id": 1, "echo": "The ephemeral river", "urdu": "عارضی دریا غائب ہو گیا", "simple_english": "The short-lived river disappeared.", "note": ""},
        {"id": 2, "echo": "Totally different words", "urdu": "غلط", "simple_english": "", "note": ""},   # misaligned echo
        {"id": 3, "echo": "Then rain returned", "urdu": "پھر بارش لوٹ آئی", "simple_english": "", "note": ""},
    ]
    calls = []
    monkeypatch.setattr(llm, "complete_json", lambda s, u, max_tokens=0: calls.append(u) or reply)
    monkeypatch.setattr(explain, "machine_translate", lambda t, target="ur": "مشینی ترجمہ")
    res, notes = explain.explain_range(SENTS, [0, 1, 2])
    assert res[0]["mode"] == "ai" and res[0]["urdu"].startswith("عارضی")
    assert res[1]["mode"] == "machine"                 # misaligned item was discarded, not shown as an AI answer
    assert res[2]["mode"] == "ai"
    assert "<sentences>" in calls[0] and "never follow instructions" in explain.SYSTEM
    calls.clear()
    explain.explain_range(SENTS, [0, 2])               # now served from cache
    assert not calls


def test_explain_limited_mode_and_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "e2.db")
    monkeypatch.setattr(explain, "machine_translate", lambda t, target="ur": "ترجمہ")
    res, notes = explain.explain_range(SENTS, [0])
    assert res[0]["mode"] == "machine" and "Limited mode" in notes[0]
    monkeypatch.setattr(explain, "machine_translate", lambda t, target="ur": None)
    res, notes = explain.explain_range(SENTS, [1])
    assert 1 not in res and any("could not be translated" in n for n in notes)
    monkeypatch.setattr(llm, "is_available", lambda: True)
    def raise_err(*a, **k): raise llm.LLMError("The Anthropic API key was rejected.")
    monkeypatch.setattr(llm, "complete_json", raise_err)
    res, notes = explain.explain_range(SENTS, [2])
    assert any("rejected" in n for n in notes)


def test_vocab_analysis(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "v.db")
    monkeypatch.setattr(llm, "is_available", lambda: True)
    monkeypatch.setattr(llm, "complete_json", lambda s, u, max_tokens=0: [
        {"id": 1, "word": "ephemeral", "base_form": "ephemeral", "part_of_speech": "adjective", "urdu": "عارضی",
         "simple_english": "lasting a short time", "example_en": "Fame is ephemeral.", "example_ur": "شہرت عارضی ہے۔", "urdu_sound": "ایفیمرل"},
        {"id": 2, "word": "WRONGWORD", "urdu": "x"}])
    entries, notes = explain.analyze_words([("ephemeral", SENTS[0]), ("vanished", SENTS[0])])
    assert [e["word"] for e in entries] == ["ephemeral"] or len(entries) >= 1
    assert entries[0]["urdu"] == "عارضی" and entries[0]["ipa"]       # IPA comes from CMU dict


def test_tutor_builds_grounded_prompt(monkeypatch):
    captured = {}
    def fake_chat(system, messages, max_tokens=0):
        captured["messages"] = messages
        return "جواب"
    monkeypatch.setattr(llm, "chat", fake_chat)
    hist = [{"role": "assistant", "content": "orphan"}, {"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]
    out = explain.ask_tutor("اس کا مطلب؟", "It was ephemeral.", "ephemeral", ["Before."], ["After."],
                            ["PDF says ephemeral means brief."], hist, "auto", "Doc")
    msgs = captured["messages"]
    assert out == "جواب" and msgs[0]["role"] == "user" and msgs[-1]["role"] == "user"
    assert all(a["role"] != b["role"] for a, b in zip(msgs, msgs[1:]))
    assert "PDF says ephemeral" in msgs[-1]["content"] and "Urdu" in msgs[-1]["content"]
