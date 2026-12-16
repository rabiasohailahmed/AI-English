"""Text helpers: cleaning, sentence splitting, difficult-word detection, chunking."""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, Iterator, Sequence

try:
    from wordfreq import zipf_frequency
except ImportError:  # pragma: no cover - wordfreq is optional
    zipf_frequency = None

WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
_DOT = "\u2024"  # placeholder that protects dots that are not sentence ends
_ABBREVIATIONS = ["Mr", "Mrs", "Ms", "Dr", "Prof", "Sr", "Jr", "St", "vs", "e.g", "i.e",
                  "Fig", "Inc", "Ltd", "approx", "Gen", "Col", "Lt", "Mt"]
_SPLIT = re.compile(
    r"""(?:(?<=[.!?…])|(?<=[.!?…]["'”’)\]]))\s+(?=["'“‘(\[]*[A-Z0-9])"""
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def norm_word(word: str) -> str:
    return word.lower().replace("’", "'")


def is_urdu(text: str) -> bool:
    """True if the text contains Arabic-script (Urdu) characters."""
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def clean_text(text: str, join_lines: bool = False) -> str:
    """Normalise whitespace. join_lines=True re-flows hard-wrapped text (PDFs)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    if join_lines:
        text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # de-hyphenate line breaks
        lines = [ln.strip() for ln in text.split("\n")]
        lines = [ln for ln in lines if not re.fullmatch(r"(page\s*)?\d{1,4}", ln, re.I)]
        paragraphs = re.split(r"\n\s*\n", "\n".join(lines))
        text = "\n\n".join(" ".join(p.split()) for p in paragraphs if p.strip())
    else:
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def join_pages(pages: Sequence[str]) -> str:
    """Join page texts; a sentence that runs across a page break is kept together."""
    out = ""
    for page in pages:
        page = page.strip()
        if not page:
            continue
        if not out:
            out = page
        elif re.search(r"[.!?…][\"'”’)\]]*$", out):
            out += "\n\n" + page
        else:
            out += " " + page
    return out


def _protect(text: str) -> str:
    for ab in _ABBREVIATIONS:
        text = re.sub(rf"\b{re.escape(ab)}\.", ab + _DOT, text)
    return re.sub(r"(?<=\d)\.(?=\d)", _DOT, text)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Line breaks always end a sentence."""
    sentences: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for part in _SPLIT.split(_protect(line)):
            part = part.replace(_DOT, ".").strip()
            if part and re.search(r"[A-Za-z]", part):
                sentences.append(part)
    return sentences


def find_difficult_words(sentences: Iterable[str], known: Iterable[str] = (),
                         max_words: int = 12, zipf_threshold: float = 3.4) -> list[tuple[str, str]]:
    """Return [(word, sentence_it_appeared_in)] for the rarest words, rarest first."""
    known_set = {k.lower() for k in known}
    seen: set[str] = set()
    candidates: list[tuple[float, str, str]] = []
    for sentence in sentences:
        for m in WORD_RE.finditer(sentence):
            raw = m.group()
            word = norm_word(raw)
            if len(word) < 5 or word in seen or word in known_set or "'" in word:
                continue
            if raw[0].isupper() and m.start() > 0:  # likely a proper noun
                continue
            if zipf_frequency is not None:
                zipf = zipf_frequency(word, "en")
                if zipf >= zipf_threshold:
                    continue
            elif len(word) < 9:
                continue
            else:
                zipf = 0.0
            seen.add(word)
            candidates.append((zipf, word, sentence))
    candidates.sort(key=lambda c: (c[0], -len(c[1])))
    return [(w, s) for _, w, s in candidates[:max_words]]


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    text = " ".join(text.split())
    chunks: list[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(n, start + size)
        if end < n:
            cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def batched(items: Sequence, n: int) -> Iterator[Sequence]:
    for i in range(0, len(items), n):
        yield items[i:i + n]
