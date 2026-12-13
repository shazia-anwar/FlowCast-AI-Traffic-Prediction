import importlib
import sys
import types
import pytest

from pathlib import Path

def load_evaluator_without_model_side_effects(monkeypatch, tmp_path):
    source_root = Path(__file__).resolve().parents[1] / "src"
    
    monkeypatch.syspath_prepend(str(source_root))
    
    fake_models = types.ModuleType("ml_models")
    fake_models.MODEL_DIR = tmp_path / "models"
    fake_models.RUN_DIR = tmp_path / "run"
    fake_models.load_data = lambda: None
    fake_models.prepare_data = lambda *args: None
    fake_models.split_data = lambda *args: None
    fake_models.split_horizon_data = lambda *args: None
    
    monkeypatch.setitem(sys.modules, "ml_models", fake_models)
    
    sys.modules.pop("evaluate", None)
    
    evaluator = importlib.import_module("evaluate")
    
    return evaluator

def test_evaluation_refuses_to_overwrite_existing_classical_predictions(monkeypatch, tmp_path):
    evaluator = load_evaluator_without_model_side_effects(monkeypatch, tmp_path)
    evaluator.RUN_DIR.mkdir(parents=True)
    
    protected = evaluator.RUN_DIR / "classical_volume_test_predictions.csv"
    protected.write_text("existing results", encoding="utf-8")
    
    with pytest.raises(FileExistsError) as error:
        evaluator.protect_evaluation_outputs()
    
    assert str(protected) in str(error.value)
    assert protected.read_text(encoding="utf-8") == "existing results"

def test_evaluation_refuses_to_overwrite_forecast_reports(monkeypatch, tmp_path):
    evaluator = load_evaluator_without_model_side_effects(monkeypatch, tmp_path)
    evaluator.RUN_DIR.mkdir(parents=True)
    
    protected = evaluator.RUN_DIR / "forecast_evaluation_results.csv"
    protected.write_text("existing forecast results", encoding="utf-8")
    
    with pytest.raises(FileExistsError) as error:
        evaluator.protect_evaluation_outputs()
    
    assert str(protected) in str(error.value)
    assert protected.read_text(encoding="utf-8") == "existing forecast results"
