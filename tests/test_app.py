"""UI smoke tests using Streamlit's AppTest (no browser, no external services)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tutor import explain

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TEXT = ("The ephemeral river vanished overnight. Nobody noticed the ubiquitous silence. "
        "Dr. Khan said it was remarkable! Rain returned in the morning.")


@pytest.fixture()
def at(monkeypatch):
    monkeypatch.setattr(explain, "machine_translate", lambda t, target="ur": "اردو ترجمہ")
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    return app


def test_app_boots_in_limited_mode(at):
    assert any("Limited mode" in i.value for i in at.info)


def test_paste_read_explain_flow(at):
    at.text_area(key="paste_text").set_value(TEXT)
    at.button(key="start_paste").click().run()
    assert not at.exception
    doc = at.session_state["doc"]
    assert len(doc["sentences"]) == 4 and doc["sentences"][2].startswith("Dr. Khan")
    at.button(key="explain_page").click().run()
    assert not at.exception
    assert len(at.session_state["expl"]) == 4
    assert any("machine translation" in m.value for m in at.markdown)       # clearly labelled limited mode
    # vocabulary + tutor tabs render with a loaded document
    at.button(key="analyze_words").click().run()
    assert not at.exception and at.session_state["vocab_results"]
    assert at.button(key="next").disabled        # single page -> Next is disabled, not an error


def test_empty_paste_shows_warning_not_crash(at):
    at.button(key="start_paste").click().run()
    assert not at.exception and at.warning
