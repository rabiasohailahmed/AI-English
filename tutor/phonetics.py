"""Pronunciation helpers based on the CMU Pronouncing Dictionary (offline, no AI guessing)."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Optional

_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d",
    "DH": "ð", "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p",
    "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}
_VOWELS = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"}


@lru_cache(maxsize=8192)
def phones(word: str) -> Optional[str]:
    """ARPAbet phones (with stress digits) for a word, or None if unknown."""
    try:
        import pronouncing
    except ImportError:
        return None
    try:
        found = pronouncing.phones_for_word(word.lower().replace("’", "'"))
    except Exception:
        return None
    return found[0] if found else None


def ipa(word: str) -> Optional[str]:
    ph = phones(word)
    if not ph:
        return None
    items = []  # (ipa_symbol, is_vowel, stress, base)
    for tok in ph.split():
        base = tok.rstrip("012")
        stress = tok[-1] if tok[-1] in "012" else ""
        sym = _IPA.get(base, base.lower())
        if base == "AH" and stress == "0":
            sym = "ə"
        if base == "ER" and stress == "0":
            sym = "ɚ"
        items.append((sym, base in _VOWELS, stress, base))
    out: list[str] = []
    for idx, (sym, is_v, stress, _base) in enumerate(items):
        if is_v and stress in ("1", "2"):
            # put the stress mark at the start of the syllable (before its onset consonants)
            j = idx
            while j > 0 and not items[j - 1][1]:
                j -= 1
            cluster = idx - j
            has_prev_vowel = j > 0
            if has_prev_vowel and cluster > 1:
                is_s_cluster = (cluster >= 3 and items[idx - 3][3] == "S" and items[idx - 2][3] in {"P", "T", "K"}
                                and items[idx - 1][3] in {"L", "R", "W", "Y"})
                onset = 3 if is_s_cluster else 2
                onset = min(onset, cluster)
            else:
                onset = cluster
            pos = len(out) - onset
            out.insert(pos, "ˈ" if stress == "1" else "ˌ")
        out.append(sym)
    return "/" + "".join(out) + "/"


def syllables(word: str) -> int:
    ph = phones(word)
    if ph:
        return sum(1 for t in ph.split() if t.rstrip("012") in _VOWELS)
    return max(1, len(re.findall(r"[aeiouy]+", word.lower())))


def similarity(a: str, b: str) -> float:
    """0..1 similarity of how two words sound (phone-based; falls back to spelling)."""
    pa, pb = phones(a), phones(b)
    if pa and pb:
        sa = [t.rstrip("012") for t in pa.split()]
        sb = [t.rstrip("012") for t in pb.split()]
        return SequenceMatcher(None, sa, sb).ratio()
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()
