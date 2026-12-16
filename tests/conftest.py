import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["TUTOR_DATA_DIR"] = tempfile.mkdtemp(prefix="tutor_test_")
for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"):
    os.environ.pop(var, None)
os.environ["LLM_PROVIDER"] = "auto"
