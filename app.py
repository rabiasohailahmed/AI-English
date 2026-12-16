"""AI English Reading & Learning Tutor – Streamlit application.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from tutor import db, explain, llm, pdf_utils, phonetics, pronunciation, speech, text_utils
from tutor.config import get_settings, ocr_available, resolve_provider
from tutor.llm import LLMError
from tutor.pdf_utils import ContextIndex, PDFError


import inspect as _inspect

# Streamlit renamed use_container_width -> width="stretch" and components.html -> st.iframe; support both.
_STRETCH = ({"width": "stretch"} if "width" in _inspect.signature(st.button).parameters
            else {"use_container_width": True})


def html_widget(markup: str, height: int) -> None:
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:  # older Streamlit
        components.html(markup, height=height)


st.set_page_config(page_title="AI English Reading Tutor", page_icon="📖", layout="wide")
db.init_db()
SETTINGS = get_settings()
PROVIDER = resolve_provider(SETTINGS)
ss = st.session_state
esc = html.escape

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');
.urdu{direction:rtl;text-align:right;font-family:'Noto Nastaliq Urdu','Jameel Noori Nastaleeq','Alvi Nastaleeq','Noto Naskh Arabic',serif;
      font-size:1.25rem;line-height:2.3;margin:.2rem 0 .4rem 0;}
.eng{font-size:1.2rem;line-height:1.7;font-weight:500;}
.simple{opacity:.85;font-size:.98rem;margin:.2rem 0;}
.note{opacity:.8;font-size:.9rem;direction:rtl;text-align:right;}
.badge{display:inline-block;font-size:.72rem;padding:1px 8px;border-radius:10px;background:rgba(255,170,0,.2);border:1px solid rgba(255,170,0,.5);}
.chip{display:inline-block;padding:3px 10px;margin:3px 4px 3px 0;border-radius:14px;font-size:1.1rem;border:1px solid transparent;}
.chip-correct{background:rgba(46,160,67,.22);border-color:rgba(46,160,67,.6);}
.chip-needs_practice,.chip-close,.chip-different{background:rgba(255,170,0,.22);border-color:rgba(255,170,0,.65);}
.chip-mispronounced,.chip-missed{background:rgba(235,70,70,.22);border-color:rgba(235,70,70,.65);}
.chip-extra{background:rgba(130,130,130,.2);border-color:rgba(130,130,130,.5);text-decoration:line-through;}
[data-testid="stChatMessageContent"] p,[data-testid="stChatMessageContent"] li{unicode-bidi:plaintext;text-align:start;}
.vocab-word{font-size:1.4rem;font-weight:700;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

STATUS_LABEL = {
    "correct": "✅ Good", "needs_practice": "🟡 Needs practice", "mispronounced": "🔴 Mispronounced",
    "missed": "🔴 Not heard / skipped", "different": "🟠 Heard as a different word",
    "close": "🟠 Heard a similar-sounding word", "extra": "⚪ Extra word",
}


# ----------------------------------------------------------------- state
def init_state() -> None:
    defaults = {"doc": None, "page": 0, "page_input": 1, "expl": {}, "notices": [], "audio_req": None,
                "assess": None, "rec_counter": 0, "vocab_results": [], "vocab_notices": [], "word_assess": None}
    for k, v in defaults.items():
        ss.setdefault(k, v)


init_state()


def open_document(doc_id: int) -> None:
    row = db.get_document(doc_id)
    if row is None:
        st.error("That document no longer exists.")
        return
    sentences = text_utils.split_sentences(row["reading_text"])
    full = row["full_text"]
    ss.doc = {"id": row["id"], "title": row["title"], "sentences": sentences, "source_type": row["source_type"],
              "page_info": row["page_info"], "ocr_used": bool(row["ocr_used"]),
              "index": ContextIndex(full if full else row["reading_text"])}
    per_page = ss.get("per_page", 5)
    ss.page = min(row["sentence_index"] // per_page, max(0, (len(sentences) - 1) // per_page))
    ss.page_input = ss.page + 1
    ss.expl, ss.notices, ss.audio_req, ss.assess = {}, [], None, None
    ss.vocab_results, ss.vocab_notices, ss.word_assess = [], [], None


def create_document(title: str, source_type: str, full_text: str, reading_text: str, page_info: str = "",
                    ocr_used: bool = False) -> None:
    sentences = text_utils.split_sentences(reading_text)
    if not sentences:
        st.error("No English sentences were found in that text.")
        return
    doc_id = db.add_document(title, source_type, full_text, reading_text, page_info, ocr_used, len(sentences))
    open_document(doc_id)


def per_page() -> int:
    return int(ss.get("per_page", 5))


def total_pages() -> int:
    return max(1, -(-len(ss.doc["sentences"]) // per_page()))


def page_bounds() -> tuple[int, int]:
    ss.page = max(0, min(ss.page, total_pages() - 1))
    start = ss.page * per_page()
    return start, min(len(ss.doc["sentences"]), start + per_page())


def mark_page_read() -> None:
    if not ss.doc:
        return
    start, end = page_bounds()
    db.log_read(ss.doc["id"], list(range(start, end)))
    db.update_progress(ss.doc["id"], start)


def change_page(delta: int) -> None:
    mark_page_read()
    ss.page = max(0, min(total_pages() - 1, ss.page + delta))
    ss.page_input = ss.page + 1
    ss.audio_req = None
    db.update_progress(ss.doc["id"], ss.page * per_page())


def jump_page() -> None:
    ss.page = max(0, min(total_pages() - 1, int(ss.page_input) - 1))
    ss.audio_req = None


@st.cache_data(show_spinner=False, max_entries=4)
def cached_extract(data: bytes, max_pages: int, lang: str, tess_cmd: str):
    return pdf_utils.extract_pdf(data, max_pages=max_pages, ocr=True, ocr_lang=lang, tesseract_cmd=tess_cmd)


# ----------------------------------------------------------------- audio helpers
def request_audio(key: str, text: str, slow: bool) -> None:
    ss.audio_req = {"key": key, "text": text, "slow": slow}


def render_audio_if_requested(key: str) -> None:
    req = ss.audio_req
    if not req or req["key"] != key:
        return
    try:
        audio = speech.synth_english(req["text"], slow=req["slow"], accent=ss.get("accent", "US"))
        st.audio(audio, format="audio/mp3")
    except speech.TTSError as exc:
        st.warning(str(exc))
        html_widget(speech.browser_tts_html(req["text"]), 56)


def listen_buttons(key: str, text: str) -> None:
    c1, c2 = st.columns(2)
    c1.button("🔊 Listen", key=f"l_{key}", on_click=request_audio, args=(key, text, False), **_STRETCH)
    c2.button("🐢 Slowly", key=f"s_{key}", on_click=request_audio, args=(key, text, True), **_STRETCH)


# ----------------------------------------------------------------- sidebar
def sidebar() -> None:
    with st.sidebar:
        st.title("📖 English Reading Tutor")
        st.caption("Read • Listen • Speak • Understand — with simple Urdu")
        st.markdown("**Service status**")
        st.markdown(
            f"- AI explanations: {'✅ ' + PROVIDER.title() if PROVIDER != 'none' else '⚠️ off (limited mode)'}\n"
            f"- Pronunciation scoring: {'✅ Azure' if SETTINGS.azure_enabled else '⚠️ basic mode'}\n"
            f"- Scanned-PDF OCR: {'✅ ready' if ocr_available(SETTINGS.tesseract_cmd) else '⚠️ not installed'}")
        with st.expander("⚙️ Settings", expanded=False):
            st.selectbox("English accent for audio", list(speech.ACCENTS), key="accent")
            st.slider("Sentences per page", 3, 10, 5, key="per_page")
        docs = db.list_documents()
        if docs:
            st.markdown("**📚 My reading history**")
            ids = [d["id"] for d in docs]
            labels = {d["id"]: f"{d['title'][:38]} · {d['last_opened_at'][:10]} · "
                               f"{min(100, round(100 * d['sentence_index'] / max(1, d['total_sentences'])))}%" for d in docs}
            pick = st.selectbox("Open earlier material", ids, format_func=lambda i: labels[i], key="hist_pick",
                                label_visibility="collapsed")
            c1, c2 = st.columns(2)
            if c1.button("Open", key="hist_open", **_STRETCH):
                open_document(pick)
                st.rerun()
            if c2.button("Delete", key="hist_del", **_STRETCH):
                db.delete_document(pick)
                if ss.doc and ss.doc["id"] == pick:
                    ss.doc = None
                st.rerun()
        with st.expander("ℹ️ Limits & privacy"):
            st.markdown(
                "- Text you study is sent to the configured AI service to create explanations.\n"
                "- Recordings are sent to Azure (if configured) or Google's speech service (basic mode).\n"
                "- Automatic pronunciation checks are **estimates**, never 100% accurate. Noise, accents and "
                "microphones affect them.\n- AI can make mistakes: double-check important meanings.\n"
                "- Everything you save stays in a local SQLite file (`data/tutor.db`).")


# ----------------------------------------------------------------- tab 1: read
def new_material_panel() -> None:
    mode = st.radio("Add reading material", ["✍️ Paste text", "📄 Upload PDF"], horizontal=True, key="input_mode")
    if mode.startswith("✍️"):
        text = st.text_area("Paste English text here", height=180, key="paste_text",
                            placeholder="Paste an article, a story, or study material…")
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Title (optional)", key="paste_title")
        join = c2.checkbox("Text has hard line breaks (join lines)", key="paste_join")
        if st.button("▶️ Start reading", type="primary", key="start_paste"):
            cleaned = text_utils.clean_text(text, join_lines=join)
            if len(cleaned) < 3:
                st.warning("Please paste some English text first.")
            else:
                first = cleaned.split("\n")[0]
                create_document(title.strip() or first[:60], "text", cleaned, cleaned)
                st.rerun()
        return
    up = st.file_uploader("Upload a PDF book, article or study material", type=["pdf"], key="pdf_up")
    if up is None:
        st.caption("Scanned PDFs are supported when Tesseract OCR is installed (see README).")
        return
    if up.size > SETTINGS.max_pdf_mb * 1024 * 1024:
        st.error(f"This PDF is larger than {SETTINGS.max_pdf_mb} MB. Please upload a smaller file or split it.")
        return
    try:
        with st.spinner("Reading the PDF… (scanned pages are processed with OCR and can take a while)"):
            ext = cached_extract(up.getvalue(), SETTINGS.max_pdf_pages, SETTINGS.ocr_language, SETTINGS.tesseract_cmd)
    except PDFError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # never crash on odd PDFs
        st.error(f"Sorry, this PDF could not be processed ({exc.__class__.__name__}). Try another file.")
        return
    st.success(f"Loaded **{ext.title}** — {ext.page_count} page(s).")
    for w in ext.warnings:
        st.warning(w)
    last = ext.page_count
    c1, c2 = st.columns(2)
    a = c1.number_input("Study from page", 1, last, 1, key="pdf_from")
    b = c2.number_input("to page", 1, last, min(last, 10), key="pdf_to")
    st.caption("The whole PDF is used as reference context for explanations; you choose which pages to read now.")
    if st.button("▶️ Start reading this PDF", type="primary", key="start_pdf"):
        if b < a:
            st.error("The last page must not be before the first page.")
            return
        reading = text_utils.join_pages([text_utils.clean_text(p, join_lines=True) for p in ext.pages[a - 1:b]])
        if not reading.strip():
            st.error("The selected pages contain no readable text. Pick other pages.")
            return
        create_document(ext.title, "pdf", ext.full_text, reading, f"pages {a}-{b} of {ext.page_count}",
                        bool(ext.ocr_pages))
        st.rerun()


def tab_read() -> None:
    with st.expander("📥 New reading material", expanded=ss.doc is None):
        new_material_panel()
    doc = ss.doc
    if not doc:
        st.info("Paste some text or upload a PDF to begin.")
        return
    sents = doc["sentences"]
    start, end = page_bounds()
    st.subheader(doc["title"])
    meta = f"{len(sents)} sentences" + (f" · {doc['page_info']}" if doc["page_info"] else "")
    if doc["ocr_used"]:
        meta += " · OCR text (may contain errors)"
    st.caption(meta)
    st.progress(min(1.0, end / len(sents)), text=f"Sentences {start + 1}–{end} of {len(sents)}")

    n1, n2, n3, n4 = st.columns([1, 1, 1, 3])
    n1.button("⬅️ Previous", key="prev", disabled=ss.page == 0, on_click=change_page, args=(-1,), **_STRETCH)
    n2.button("Next ➡️", key="next", disabled=ss.page >= total_pages() - 1, on_click=change_page, args=(1,),
              **_STRETCH)
    n3.number_input("Page", 1, total_pages(), key="page_input", on_change=jump_page, label_visibility="collapsed")
    if n4.button("✅ Mark page as read", key="mark_read"):
        mark_page_read()
        st.toast("Saved to your reading progress.")

    indices = list(range(start, end))
    cached = explain.get_cached(sents, indices)
    results = {**cached, **{i: ss.expl[i] for i in indices if i in ss.expl}}
    pending = [i for i in indices if i not in results]
    if pending and st.button("✨ Explain these sentences in simple Urdu", type="primary", key="explain_page"):
        with st.spinner("Preparing explanations…"):
            res, notes = explain.explain_range(sents, pending, doc["title"], doc["index"])
        ss.expl.update(res)
        ss.notices = notes
        st.rerun()
    for note in ss.notices:
        st.warning(note)

    for i in indices:
        res = ss.expl.get(i) or cached.get(i)
        with st.container(border=True):
            st.markdown(f"<div class='eng'><small>{i + 1}.</small> {esc(sents[i])}</div>", unsafe_allow_html=True)
            if res:
                st.markdown(f"<div class='urdu'>{esc(res['urdu'])}</div>", unsafe_allow_html=True)
                if res.get("simple_english"):
                    st.markdown(f"<div class='simple'>💡 {esc(res['simple_english'])}</div>", unsafe_allow_html=True)
                if res.get("note"):
                    st.markdown(f"<div class='note'>📝 {esc(res['note'])}</div>", unsafe_allow_html=True)
                if res.get("mode") == "machine":
                    st.markdown("<span class='badge'>machine translation · not context-aware</span>", unsafe_allow_html=True)
            b1, b2, _ = st.columns([1, 1, 3])
            with b1:
                st.button("🔊 Listen", key=f"l_read{i}", on_click=request_audio, args=(f"read{i}", sents[i], False),
                          **_STRETCH)
            with b2:
                st.button("🐢 Slowly", key=f"s_read{i}", on_click=request_audio, args=(f"read{i}", sents[i], True),
                          **_STRETCH)
            render_audio_if_requested(f"read{i}")


# ----------------------------------------------------------------- tab 2: pronounce
def render_assessment(a: pronunciation.Assessment) -> None:
    if not a.assessable:
        st.error(a.message)
        for w in a.warnings:
            st.warning(w)
        return
    st.info(pronunciation.limitation_text(a.method))
    for w in a.warnings:
        st.warning(w)
    if a.method == "azure":
        cols = st.columns(5)
        for col, (label, val) in zip(cols, [("Overall", a.overall), ("Accuracy", a.accuracy), ("Fluency", a.fluency),
                                            ("Completeness", a.completeness), ("Prosody", a.prosody)]):
            col.metric(label, "–" if val is None else f"{val:.0f}")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Words recognised as expected", f"{a.recognised_as_expected} / {a.expected_count}")
        c2.metric("Words the recogniser returned", f"{a.completeness:.0f}%" if a.completeness is not None else "–")
        c3.metric("Recogniser confidence", "–" if a.asr_confidence is None else f"{a.asr_confidence:.0%}")
    chips = "".join(
        f"<span class='chip chip-{w.status}' title='{esc(STATUS_LABEL.get(w.status, w.status) + ' — ' + w.detail)}'>"
        f"{esc(w.expected or w.heard or '')}</span>" for w in a.words)
    st.markdown(chips, unsafe_allow_html=True)
    st.caption("🟢 good · 🟡/🟠 check these · 🔴 skipped or clearly wrong · ⚪ extra word. Hover a word for details.")
    st.markdown(f"**What the service heard:** _{esc(a.transcript)}_")
    rows = [{"Word": w.expected or "—", "Heard": w.heard or "—", "Result": STATUS_LABEL.get(w.status, w.status),
             "Score": None if w.score is None else round(w.score), "Details": w.detail}
            for w in a.words if w.status != "correct" or w.score is not None]
    if rows:
        with st.expander("Word-by-word details"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, **_STRETCH)


def tab_pronounce() -> None:
    doc = ss.doc
    if not doc:
        st.info("Load some text first (📖 Read tab).")
        return
    sents = doc["sentences"]
    start, _ = page_bounds()
    idx = st.selectbox("Choose a sentence to practise", range(len(sents)), index=min(start, len(sents) - 1),
                       format_func=lambda i: f"{i + 1}. {sents[i][:90]}", key="pron_sel")
    ref = st.text_area("Text to read aloud (you may shorten it)", value=sents[idx], key=f"pron_text_{idx}", height=90)
    st.markdown("**1 · Listen**")
    lc, bc = st.columns([1, 1])
    with lc:
        listen_buttons(f"pron{idx}", ref)
    with bc:
        html_widget(speech.browser_tts_html(ref), 56)
    render_audio_if_requested(f"pron{idx}")

    st.markdown("**2 · Repeat**")
    st.caption("Your browser will ask for microphone permission (needs https:// or localhost).")
    rec = st.audio_input("🎙️ Record yourself reading the text above", sample_rate=16000,
                         key=f"rec_{ss.rec_counter}")
    c1, c2 = st.columns(2)
    check = c1.button("🔍 Check my pronunciation", type="primary", disabled=rec is None, key="check_pron")
    if c2.button("🗑️ Record again", key="rec_again"):
        ss.rec_counter += 1
        ss.assess = None
        st.rerun()
    if check and rec is not None:
        with st.spinner("Listening carefully…"):
            result = pronunciation.assess(rec.getvalue(), ref)
        ss.assess = {"result": result, "ref": ref}
        if result.assessable:
            db.add_pron_attempt(doc["id"], ref, result.method, pronunciation.to_db_words(result), result.overall,
                                result.accuracy, result.fluency, result.completeness, result.transcript)
    if ss.assess:
        st.markdown("**3 · Feedback**")
        render_assessment(ss.assess["result"])
        practice_words(ss.assess["result"])


def practice_words(a: pronunciation.Assessment) -> None:
    if not a.assessable:
        return
    flagged = sorted({w.expected.lower() for w in a.words if w.flagged and w.expected})
    if not flagged:
        st.success("Nothing to practise in this attempt. Try a harder sentence! 🎉")
        return
    st.markdown("### 🎯 Practise these words")
    word = st.selectbox("Word", flagged, key="practice_word")
    ipa, syl = phonetics.ipa(word), phonetics.syllables(word)
    st.markdown(f"<span class='vocab-word'>{esc(word)}</span> &nbsp; {esc(ipa) if ipa else ''} &nbsp; "
                f"<small>{syl} syllable{'s' if syl != 1 else ''}</small>", unsafe_allow_html=True)
    if not ipa:
        st.caption("No dictionary pronunciation is available for this word – listen to the audio instead.")
    listen_buttons(f"word_{word}", word)
    render_audio_if_requested(f"word_{word}")
    st.caption("Say the word slowly, one syllable at a time, then at normal speed. Single words are hard for "
               "speech recognisers – if unsure, practise it inside the full sentence.")
    rec = st.audio_input(f"Say “{word}”", sample_rate=16000, key=f"wrec_{ss.rec_counter}_{word}")
    if st.button("Check this word", key="check_word", disabled=rec is None) and rec is not None:
        with st.spinner("Listening…"):
            res = pronunciation.assess(rec.getvalue(), word)
        if res.assessable:
            db.add_pron_attempt(ss.doc["id"], word, res.method, pronunciation.to_db_words(res), res.overall,
                                res.accuracy, res.fluency, res.completeness, res.transcript)
        ss.word_assess = res
    if ss.word_assess is not None:
        render_assessment(ss.word_assess)


# ----------------------------------------------------------------- tab 3: vocabulary
def vocab_card(entry: dict, key: str) -> None:
    with st.container(border=True):
        head = f"<span class='vocab-word'>{esc(entry['word'])}</span>"
        if entry.get("ipa"):
            head += f" &nbsp; {esc(entry['ipa'])}"
        if entry.get("pos"):
            head += f" &nbsp; <small><i>{esc(entry['pos'])}</i></small>"
        st.markdown(head, unsafe_allow_html=True)
        st.markdown(f"<div class='urdu'>{esc(entry['urdu'])}</div>", unsafe_allow_html=True)
        if entry.get("urdu_sound"):
            st.caption(f"اردو میں تلفظ (تخمینی): {entry['urdu_sound']}")
        if entry.get("simple_english"):
            st.markdown(f"💡 {entry['simple_english']}")
        if entry.get("example_en"):
            st.markdown(f"*Example:* {entry['example_en']}")
            if entry.get("example_ur"):
                st.markdown(f"<div class='urdu' style='font-size:1.05rem'>{esc(entry['example_ur'])}</div>",
                            unsafe_allow_html=True)
        if entry.get("context"):
            st.caption(f"In your text: “{entry['context']}”")
        if entry.get("mode") == "machine":
            st.markdown("<span class='badge'>machine translation · meaning may not fit this sentence</span>",
                        unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1, 1])
        c1.button("🔊 Listen", key=f"l_{key}", on_click=request_audio, args=(key, entry["word"], False),
                  **_STRETCH)
        c2.button("🐢 Slowly", key=f"s_{key}", on_click=request_audio, args=(key, entry["word"], True),
                  **_STRETCH)
        if c3.button("💾 Save", key=f"save_{key}", **_STRETCH):
            db.save_vocab(entry, ss.doc["id"] if ss.doc else None)
            st.toast(f"Saved “{entry['word']}”.")
        render_audio_if_requested(key)


def tab_vocab() -> None:
    doc = ss.doc
    if not doc:
        st.info("Load some text first (📖 Read tab).")
        return
    sents = doc["sentences"]
    start, end = page_bounds()
    detected = text_utils.find_difficult_words(sents[start:end], known=db.known_words())
    st.markdown(f"**Difficult words on this page** (sentences {start + 1}–{end})")
    if not detected:
        st.caption("No difficult words were detected on this page. You can still add your own below.")
    options = {w: s for w, s in detected}
    chosen = st.multiselect("Words to study", list(options), default=list(options), key=f"vocab_pick_{start}")
    custom = st.text_input("Add another word from the text", key="vocab_custom").strip().lower()
    pairs = [(w, options[w]) for w in chosen]
    if custom:
        if not text_utils.WORD_RE.fullmatch(custom):
            st.warning("Please type a single English word.")
        else:
            ctx = next((s for s in sents if custom in [text_utils.norm_word(x) for x in text_utils.WORD_RE.findall(s)]), "")
            if not ctx:
                st.caption("That word was not found in your text, so the meaning cannot be matched to a sentence.")
            pairs.append((custom, ctx))
    if st.button("📖 Explain these words", type="primary", key="analyze_words", disabled=not pairs):
        with st.spinner("Looking up meanings in context…"):
            ss.vocab_results, ss.vocab_notices = explain.analyze_words(pairs, doc["title"], doc["index"])
    for n in ss.vocab_notices:
        st.warning(n)
    for e in ss.vocab_results:
        vocab_card(e, f"v_{e['word']}")

    st.divider()
    st.markdown("### 🗂️ My vocabulary")
    rows = db.list_vocab()
    if not rows:
        st.caption("Words you save appear here.")
        return
    df = pd.DataFrame([{"word": r["word"], "urdu": r["urdu"], "meaning": r["simple_english"], "ipa": r["ipa"],
                        "status": r["status"], "seen": r["times_seen"], "added": r["added_at"][:10]} for r in rows])
    edited = st.data_editor(df, hide_index=True, **_STRETCH, key="vocab_editor",
                            disabled=["word", "urdu", "meaning", "ipa", "seen", "added"],
                            column_config={"status": st.column_config.SelectboxColumn(
                                "status", options=["learning", "mastered"], required=True)})
    c1, c2 = st.columns(2)
    if c1.button("💾 Save status changes", key="save_status"):
        changed = edited[edited["status"] != df["status"]]
        for _, r in changed.iterrows():
            db.set_vocab_status(r["word"], r["status"])
        st.toast(f"Updated {len(changed)} word(s).")
        st.rerun()
    c2.download_button("⬇️ Export vocabulary (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="my_vocabulary.csv", mime="text/csv", key="export_vocab")


# ----------------------------------------------------------------- tab 4: tutor
def tab_tutor() -> None:
    doc = ss.doc
    if not doc:
        st.info("Load some text first (📖 Read tab).")
        return
    sents = doc["sentences"]
    start, _ = page_bounds()
    c1, c2 = st.columns([3, 1])
    idx = c1.selectbox("Sentence you are asking about", range(len(sents)), index=min(start, len(sents) - 1),
                       format_func=lambda i: f"{i + 1}. {sents[i][:90]}", key="tutor_sel")
    words = sorted({text_utils.norm_word(w) for w in text_utils.WORD_RE.findall(sents[idx])})
    word = c2.selectbox("Word (optional)", ["—"] + words, key=f"tutor_word_{idx}")
    st.markdown(f"<div class='eng'>{esc(sents[idx])}</div>", unsafe_allow_html=True)
    if PROVIDER == "none":
        st.warning("The AI Tutor is in limited mode (no API key). Add a key in `.env` for full answers.")

    history_box = st.container()
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_area("Ask in Urdu or English", height=90, key="tutor_q",
                                placeholder="e.g. اس لفظ کا یہاں کیا مطلب ہے؟  /  Why is 'had' used here?")
        lang = st.radio("Answer language", ["Urdu", "English", "Auto"], horizontal=True, index=0, key="tutor_lang")
        submitted = st.form_submit_button("Ask the tutor", type="primary")
    if submitted and question.strip():
        sel_word = "" if word == "—" else word
        ref = f"#{idx + 1}" + (f" / {sel_word}" if sel_word else "")
        hist = [{"role": r["role"], "content": r["content"]} for r in db.get_chat(doc["id"], 12)]
        db.add_chat(doc["id"], "user", question.strip(), ref)
        with st.spinner("Thinking…"):
            try:
                excerpts = doc["index"].retrieve(f"{question} {sents[idx]} {sel_word}", k=3, max_chars=2000)
                answer = explain.ask_tutor(question.strip(), sents[idx], sel_word, sents[max(0, idx - 2):idx],
                                           sents[idx + 1:idx + 2], excerpts, hist, lang.lower(), doc["title"])
            except LLMError as exc:
                answer = f"⚠️ {exc}\n\n" + explain.limited_help(sents[idx], sel_word)
        db.add_chat(doc["id"], "assistant", answer, ref)
    with history_box:
        for m in db.get_chat(doc["id"], 20):
            with st.chat_message(m["role"]):
                if m["ref"]:
                    st.caption(f"About sentence {m['ref']}")
                st.markdown(m["content"])


# ----------------------------------------------------------------- tab 5: progress
def tab_progress() -> None:
    stats = db.get_stats()
    cols = st.columns(6)
    for col, (label, key) in zip(cols, [("Materials", "documents"), ("Sentences read", "sentences_read"),
                                        ("Days active", "days_active"), ("Words saved", "vocab_total"),
                                        ("Words mastered", "vocab_mastered"), ("Speaking attempts", "pron_attempts")]):
        col.metric(label, stats[key])
    act = db.reading_activity(30)
    if act:
        st.markdown("**Sentences read per day (last 30 days)**")
        st.bar_chart(pd.DataFrame([dict(r) for r in act]).set_index("day"))
    st.markdown("### 🎤 Words that need practice")
    st.caption("A word flagged in several attempts is more likely a real difficulty. Flags from basic mode are "
               "unverified (they may be recognition errors).")
    pw = db.problem_words(20)
    if pw:
        st.dataframe(pd.DataFrame([{"Word": r["word"], "Times flagged": r["flagged"], "Times attempted": r["attempts"],
                                    "Last seen": r["last_seen"][:16]} for r in pw]), hide_index=True,
                     **_STRETCH)
    else:
        st.caption("No pronunciation attempts flagged yet.")
    hist = db.pron_history(30)
    azure_scores = [r for r in hist if r["method"] == "azure" and r["overall"] is not None]
    if len(azure_scores) >= 2:
        st.markdown("**Pronunciation score trend (Azure attempts)**")
        st.line_chart(pd.DataFrame([{"attempt": i + 1, "overall": r["overall"]}
                                    for i, r in enumerate(reversed(azure_scores))]).set_index("attempt"))
    if hist:
        with st.expander("Recent speaking attempts"):
            st.dataframe(pd.DataFrame([{"When": r["ts"][:16], "Method": r["method"],
                                        "Overall": None if r["overall"] is None else round(r["overall"]),
                                        "Words returned %": None if r["completeness"] is None else round(r["completeness"]),
                                        "Text": r["sentence"][:80]} for r in hist]), hide_index=True,
                         **_STRETCH)
    st.markdown("### 📚 Reading history")
    docs = db.list_documents()
    if docs:
        st.dataframe(pd.DataFrame([{"Title": d["title"], "Type": d["source_type"], "Range": d["page_info"],
                                    "Last opened": d["last_opened_at"][:16],
                                    "Progress %": min(100, round(100 * d["sentence_index"] / max(1, d["total_sentences"])))}
                                   for d in docs]), hide_index=True, **_STRETCH)


# ----------------------------------------------------------------- main
sidebar()
st.title("📖 AI English Reading & Learning Tutor")
if PROVIDER == "none":
    st.info("**Limited mode:** no AI key found. Reading, audio, PDF import, pronunciation checks and progress tracking "
            "work; Urdu meanings use basic machine translation. See `.env.example` to enable full AI explanations.")
tabs = st.tabs(["📖 Read & Explain", "🎤 Pronunciation", "📚 Vocabulary", "🤖 AI Tutor", "📈 Progress"])
with tabs[0]:
    tab_read()
with tabs[1]:
    tab_pronounce()
with tabs[2]:
    tab_vocab()
with tabs[3]:
    tab_tutor()
with tabs[4]:
    tab_progress()
