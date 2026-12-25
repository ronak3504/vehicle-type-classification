from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def run_app(monkeypatch):
    def run(model_dir):
        monkeypatch.setenv("VEHICLE_MODEL_DIR", str(model_dir))
        app = AppTest.from_file(APP, default_timeout=60).run()
        assert not app.exception
        return app

    return run


def predicted(app) -> str:
    assert not app.exception and not app.error
    return next(m.value for m in app.metric if m.label == "Predicted class")


def test_app_explains_missing_model(run_app, tmp_path):
    app = run_app(tmp_path)
    assert "No trained model" in app.warning[0].value
    assert not app.button


def test_app_reports_unusable_model(run_app, tmp_path):
    (tmp_path / "model.joblib").touch()
    (tmp_path / "metadata.json").write_text("{}")
    assert "Could not load" in run_app(tmp_path).error[0].value


def test_presets_predict_their_own_class(run_app, trained):
    app = run_app(trained[0] / "models")
    assert len(app.number_input) == 20
    for c in range(3):
        app.selectbox[0].select(f"Typical Class {c}").run()
        app.button[0].click().run()
        assert predicted(app) == f"Class {c}"


def test_app_warns_about_unusual_values(run_app, trained):
    app = run_app(trained[0] / "models")
    next(n for n in app.number_input if "Horsepower" in n.label).set_value(5000)
    app.button[0].click().run()
    predicted(app)
    assert "Horsepower" in app.warning[0].value
