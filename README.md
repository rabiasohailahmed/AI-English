# 📖 AI English Reading & Learning Tutor

A Streamlit app that helps Urdu speakers improve English **reading, pronunciation, vocabulary, listening and
comprehension**. Paste text or upload a PDF; every sentence is explained in simple Urdu, difficult words are
explained *in context*, and you can read aloud and get pronunciation feedback.

## Features

| Feature | How it works |
|---|---|
| **Read** | Paste text, or upload a PDF (PyMuPDF). Pick which PDF pages to study; the **whole PDF** is used as reference context. |
| **Scanned PDFs** | OCR through Tesseract (`pytesseract`) when installed; otherwise a clear message tells you what to install. |
| **Line-by-line Urdu** | English sentence + Urdu meaning + simple English (+ grammar note). Each sentence is sent with its neighbours and relevant PDF excerpts, and the answer is matched back by sentence id (with an echo check), so Urdu never ends up under the wrong sentence. |
| **Difficult vocabulary** | Rare words are found offline (`wordfreq`); the AI gives the meaning *as used in that sentence*, a simple explanation, an example and an Urdu sound hint. IPA comes from the CMU Pronouncing Dictionary, not from the AI. |
| **AI Tutor** | Pick a sentence (and optionally a word), ask in Urdu or English. Answers use the sentence, nearby text and retrieved PDF passages. |
| **Listen & repeat** | gTTS audio (US/UK/Australian/Indian accent, normal or slow, cached on disk) plus an offline-capable **browser voice** widget. |
| **Pronunciation** | Record with the in-browser microphone. **Azure Pronunciation Assessment** when configured (per-word and per-sound scores); otherwise a clearly-labelled basic mode. |
| **Progress** | SQLite database: reading history, saved vocabulary (learning/mastered, CSV export), pronunciation attempts, problem words, activity charts. |

## Install

Requires **Python 3.10+**.

```bash
cd english_tutor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env   → then edit .env
streamlit run app.py
```

Open http://localhost:8501. (Microphone access requires `localhost` or `https://`.)

### Optional: OCR for scanned PDFs
Install the Tesseract program, then restart the app:
* Ubuntu/Debian: `sudo apt install tesseract-ocr`
* macOS: `brew install tesseract`
* Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and set `TESSERACT_CMD` in `.env` if needed.

### Keys (all optional)
Edit `.env` – keys are only ever read from environment variables and are never shown in the UI or stored in the database.

* `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`) → context-aware Urdu explanations, vocabulary and the AI Tutor.
* `AZURE_SPEECH_KEY` + `AZURE_SPEECH_REGION` → real pronunciation scores.

## Modes and honest limits

**Limited mode (no AI key):** reading, PDF import/OCR, audio, pronunciation checks, vocabulary detection with IPA and the
progress tracker all work. Urdu meanings come from a basic machine translator (needs internet), are labelled
*“not context-aware”*, and the AI Tutor only shows machine translations.

**Pronunciation – what the app can and cannot say**
* With **Azure**, you get per-word accuracy, weak sounds, fluency, completeness and prosody. These are *estimates*, not
  perfect or official judgements; accents, microphone and noise all change them.
* In **basic mode** (no Azure) the app transcribes your recording (Google Web Speech) and compares it with the text. It can
  only show what the recogniser *heard*. A mismatch may be a recognition error, so such words are shown as
  *“close”, “different”* or *“not heard”* with “not confirmed” – **never** as a confirmed mispronunciation – and no
  accuracy score is invented. The Progress page shows how often a word was flagged versus attempted: a word flagged repeatedly
  is far more likely to be a real difficulty.
* Recordings that are silent, too short, too long (>60 s), clipped, very quiet or noisy are rejected or flagged *before* any
  assessment.
* Without internet, recording works but assessment is unavailable; you will see a clear message (listening practice still works with the browser voice).

**Other limits**
* The AI can make mistakes. Meanings come from the sentence and PDF context; if the context is not enough the AI is told to say so.
* OCR text can contain errors; OCR’d documents are labelled.
* Selecting a sentence/word is done with drop-downs (Streamlit cannot read free text selection without a custom component).
* Privacy: study text goes to your chosen AI provider; recordings go to Azure or Google; everything saved stays in `data/tutor.db`.

## Project layout

```
app.py                  Streamlit UI (5 tabs + sidebar)
tutor/
  config.py             Settings from environment variables
  db.py                 SQLite schema and queries
  text_utils.py         Cleaning, sentence splitting, difficult-word detection
  pdf_utils.py          PyMuPDF extraction, OCR, BM25 context retrieval
  llm.py                Anthropic / OpenAI client with friendly errors
  explain.py            Sentence explanations, vocabulary, AI tutor, limited-mode fallbacks
  speech.py             gTTS audio + browser TTS widget
  audio_utils.py        WAV decoding, resampling, recording-quality checks
  pronunciation.py      Azure assessment, ASR fallback, word alignment
  phonetics.py          IPA / syllables / sound similarity (CMU dictionary)
tests/                  pytest suite (external services mocked)
```

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
The suite covers text splitting, PDF/OCR, retrieval, database, audio checks, pronunciation alignment (Azure JSON parsing and
fallback logic), explanation alignment, and UI smoke tests. Live calls to Anthropic/OpenAI, Azure, Google speech and gTTS are mocked.

## Troubleshooting
* **“API key was rejected”** – check `.env`, then restart Streamlit (keys are read at startup).
* **No microphone box / permission denied** – use `localhost` or https and allow the microphone in your browser.
* **Urdu looks unjoined** – the app loads the Noto Nastaliq font from Google Fonts; offline it falls back to system Urdu fonts.
* **Azure “rejected key/region”** – the region must match the resource (e.g. `eastus`, `uaenorth`).
* **Scanned PDF says it needs OCR** – install Tesseract (above).
"# AI-English" 
"# AI-English" 
"# AI-English" 
"# AI-English" 
