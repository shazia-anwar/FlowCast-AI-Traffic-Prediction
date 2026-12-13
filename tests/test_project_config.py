import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from project_config import (
    PROJECT_ROOT,
    get_model_dir,
    get_model_root,
    get_run_dir,
    get_run_id,
    require_paths_absent,
)

def test_config_keeps_dashboard_and_pipeline_runs_separate():
    assert get_run_id("dashboard") == "priority1_causal_v1"
    assert get_run_id("pipeline") == "flowcast_repro_v1"
    assert get_run_dir(get_run_id("dashboard")) != get_run_dir(
        get_run_id("pipeline")
    )

def test_paths_are_project_relative_and_model_root_can_be_overridden(monkeypatch, tmp_path):
    assert get_run_dir("sample").is_relative_to(PROJECT_ROOT)
    
    monkeypatch.delenv("FLOWCAST_MODEL_OUTPUT_ROOT", raising=False)
    
    assert get_model_dir("flowcast_repro_v1", "output") == (
        Path("C:/FlowCast_Models") / "flowcast_repro_v1"
    )
    
    override = tmp_path / "model-store"
    
    monkeypatch.setenv("FLOWCAST_MODEL_OUTPUT_ROOT", str(override))
    
    assert get_model_root("output") == override
    assert get_model_dir("sample", "output") == override / "sample"

def test_existing_output_path_is_reported_without_being_modified(tmp_path):
    collision = tmp_path / "already-there"
    collision.mkdir()
    
    with pytest.raises(FileExistsError) as error:
        require_paths_absent([collision])
    
    assert str(collision) in str(error.value)
    assert collision.is_dir()
