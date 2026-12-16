"""Central configuration. Secrets are read ONLY from environment variables / .env."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

DATA_DIR = Path(os.getenv("TUTOR_DATA_DIR") or (BASE_DIR / "data"))
DB_PATH = DATA_DIR / "tutor.db"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
DATA_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    anthropic_api_key: str
    anthropic_model: str
    openai_api_key: str
    openai_model: str
    azure_speech_key: str
    azure_speech_region: str
    ocr_language: str
    tesseract_cmd: str
    max_pdf_pages: int
    max_pdf_mb: int

    @property
    def azure_enabled(self) -> bool:
        return bool(self.azure_speech_key and self.azure_speech_region)


def get_settings() -> Settings:
    """Read settings fresh from the environment (so tests / reloads see changes)."""
    return Settings(
        llm_provider=_env("LLM_PROVIDER", "auto"),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        anthropic_model=_env("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        openai_api_key=_env("OPENAI_API_KEY"),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        azure_speech_key=_env("AZURE_SPEECH_KEY"),
        azure_speech_region=_env("AZURE_SPEECH_REGION"),
        ocr_language=_env("OCR_LANGUAGE", "eng"),
        tesseract_cmd=_env("TESSERACT_CMD"),
        max_pdf_pages=_int("MAX_PDF_PAGES", 400),
        max_pdf_mb=_int("MAX_PDF_MB", 50),
    )


def resolve_provider(s: Settings) -> str:
    """Return 'anthropic', 'openai' or 'none' (limited mode)."""
    choice = (s.llm_provider or "auto").lower()
    if choice in {"none", "off", "disabled"}:
        return "none"
    if choice == "anthropic":
        return "anthropic" if s.anthropic_api_key else "none"
    if choice == "openai":
        return "openai" if s.openai_api_key else "none"
    if s.anthropic_api_key:
        return "anthropic"
    if s.openai_api_key:
        return "openai"
    return "none"


def ocr_available(tesseract_cmd: str = "") -> bool:
    """True when both pytesseract and the Tesseract binary are usable."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    if tesseract_cmd:
        return Path(tesseract_cmd).exists()
    return shutil.which("tesseract") is not None
