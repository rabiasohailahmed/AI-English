"""English text-to-speech: gTTS (cached MP3) plus a browser speechSynthesis widget."""
from __future__ import annotations

import io
import json

from . import config
from .text_utils import sha

ACCENTS = {"US": "com", "UK": "co.uk", "Australia": "com.au", "India": "co.in"}


class TTSError(Exception):
    """User-presentable text-to-speech problem."""


def synth_english(text: str, slow: bool = False, accent: str = "US") -> bytes:
    """Return MP3 bytes for English text. Cached on disk; needs internet the first time."""
    text = " ".join(text.split())[:1500]
    if not text:
        raise TTSError("There is no text to read aloud.")
    tld = ACCENTS.get(accent, "com")
    path = config.AUDIO_CACHE_DIR / f"{sha(f'{tld}|{slow}|{text}')}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    try:
        from gtts import gTTS
    except ImportError as exc:
        raise TTSError("The 'gTTS' package is not installed. Run: pip install gTTS") from exc
    try:
        buf = io.BytesIO()
        gTTS(text=text, lang="en", tld=tld, slow=slow).write_to_fp(buf)
    except Exception as exc:
        raise TTSError("Could not create the audio (the gTTS voice service needs an internet connection). "
                       "Use the 'Browser voice' buttons instead, which work offline on most devices. "
                       f"[{exc.__class__.__name__}]") from exc
    data = buf.getvalue()
    if not data:
        raise TTSError("The voice service returned no audio. Please try again.")
    path.write_bytes(data)
    return data


def browser_tts_html(text: str, label: str = "🔈 Browser voice") -> str:
    """Self-contained HTML/JS widget using the browser's built-in speech synthesis."""
    payload = json.dumps(text).replace("</", "<\\/")
    return f"""
<div style="font-family:system-ui,sans-serif;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
  <button onclick="say(0.9)" style="padding:6px 12px;border-radius:8px;cursor:pointer">{label}</button>
  <button onclick="say(0.55)" style="padding:6px 12px;border-radius:8px;cursor:pointer">🐢 Slow</button>
  <button onclick="window.speechSynthesis && speechSynthesis.cancel()" style="padding:6px 12px;border-radius:8px;cursor:pointer">⏹</button>
  <span id="m" style="font-size:12px;opacity:.7"></span>
</div>
<script>
const T = {payload};
function say(rate) {{
  const m = document.getElementById('m');
  if (!('speechSynthesis' in window)) {{ m.textContent = 'Speech is not supported in this browser.'; return; }}
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(T);
  u.lang = 'en-US'; u.rate = rate;
  const v = speechSynthesis.getVoices().find(v => v.lang && v.lang.toLowerCase().startsWith('en'));
  if (v) u.voice = v; else m.textContent = 'No English voice found on this device.';
  speechSynthesis.speak(u);
}}
</script>
"""
