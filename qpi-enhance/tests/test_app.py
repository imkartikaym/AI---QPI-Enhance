from pathlib import Path
import numpy as np
from streamlit.testing.v1 import AppTest
from src.pipeline import run, synth
from src.report import observe, pdf, unsupported_numbers

def test_pipeline_report(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    stack, z, phi = synth(1, z=(-2e-6, 0, 3e-6))
    r = run(stack[::-1], z[::-1], ref=phi)
    assert r["metrics"]["TIE"]["ssim"] > 0.5
    text, src = observe({"features": r["features"], "metrics": r["metrics"]})
    assert src.startswith("template") and pdf(r, text, "test").startswith(b"%PDF")
    assert unsupported_numbers("mean 123.4", {"a": 1.0}) == ["123.4"]

def test_every_page():
    app = AppTest.from_file(str(Path(__file__).parents[1]/"dashboard/app.py"), default_timeout=60).run()
    next(b for b in app.button if b.label == "Run reconstruction").click().run()
    for p in app.sidebar.radio[0].options:
        app.sidebar.radio[0].set_value(p).run()
        assert not app.exception and not app.error, p
