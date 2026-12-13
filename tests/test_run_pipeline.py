import subprocess
import sys
import pytest
import run_pipeline

from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

def test_pipeline_calls_existing_scripts_in_order_and_uses_run_id(monkeypatch, tmp_path):
    run_dir = tmp_path / "reports" / "flowcast_repro_v1"
    model_dir = tmp_path / "models" / "flowcast_repro_v1"
    
    monkeypatch.setattr(
        run_pipeline, "preflight_output_paths", lambda: ("flowcast_repro_v1", run_dir, model_dir)
    )
    
    calls = []
    
    monkeypatch.setattr(run_pipeline.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    
    result = run_pipeline.run_pipeline()
    
    assert result == (run_dir, model_dir)
    
    assert [
        Path(call[0][0][1]).relative_to(run_pipeline.PROJECT_ROOT).as_posix()
        for call in calls
    ] == list(run_pipeline.PIPELINE_SCRIPTS)
    
    assert all(call[1]["check"] is True for call in calls)
    assert all(call[1]["env"]["FLOWCAST_RUN_ID"] == "flowcast_repro_v1" for call in calls)
    assert Path(calls[4][0][0][1]) == run_pipeline.PROJECT_ROOT / "src/dl_model.py"
    assert Path(calls[5][0][0][1]) == run_pipeline.PROJECT_ROOT / "src/evaluate.py"

def test_pipeline_stops_and_reports_partial_outputs_on_step_failure(monkeypatch, tmp_path):
    run_dir = tmp_path / "reports" / "flowcast_repro_v1"
    model_dir = tmp_path / "models" / "flowcast_repro_v1"
    
    monkeypatch.setattr(
        run_pipeline, "preflight_output_paths", lambda: ("flowcast_repro_v1", run_dir, model_dir)
    )
    
    calls = []
    
    def fail_step(*args, **kwargs):
        calls.append(args)
        raise subprocess.CalledProcessError(2, args[0])
    
    monkeypatch.setattr(run_pipeline.subprocess, "run", fail_step)
    
    with pytest.raises(RuntimeError, match="Existing outputs were preserved") as error:
        run_pipeline.run_pipeline()
    
    assert "src/ingest.py" in str(error.value)
    assert len(calls) == 1

def test_preflight_refuses_existing_output_directory(monkeypatch, tmp_path):
    run_dir = tmp_path / "reports" / "flowcast_repro_v1"
    model_dir = tmp_path / "models" / "flowcast_repro_v1"
    
    run_dir.mkdir(parents=True)
    
    monkeypatch.setattr(run_pipeline, "get_run_id", lambda kind: "flowcast_repro_v1")
    monkeypatch.setattr(run_pipeline, "get_run_dir", lambda run_id: run_dir)
    monkeypatch.setattr(run_pipeline, "get_model_dir", lambda run_id, kind: model_dir)
    
    with pytest.raises(FileExistsError) as error:
        run_pipeline.preflight_output_paths()
    assert str(run_dir) in str(error.value)

def test_preflight_stops_when_estimated_output_space_is_unavailable(monkeypatch, tmp_path):
    run_dir = tmp_path / "reports" / "sample"
    model_dir = tmp_path / "models" / "sample"
    
    monkeypatch.setattr(run_pipeline, "get_run_id", lambda kind: "sample")
    monkeypatch.setattr(run_pipeline, "get_run_dir", lambda run_id: run_dir)
    monkeypatch.setattr(run_pipeline, "get_model_dir", lambda run_id, kind: model_dir)
    monkeypatch.setattr(run_pipeline, "directory_size", lambda path: 100)
    monkeypatch.setattr(
        run_pipeline.shutil,
        "disk_usage",
        lambda path: namedtuple("DiskUsage", "total used free")(1000, 950, 50),
    )
    
    with pytest.raises(OSError, match="Insufficient free space"):
        run_pipeline.preflight_output_paths()

def test_available_space_path_raises_for_an_unavailable_root(monkeypatch, tmp_path):
    monkeypatch.setattr(run_pipeline.Path, "exists", lambda self: False)
    
    with pytest.raises(FileNotFoundError, match="Configured output drive is unavailable"):
        run_pipeline.available_space_path(tmp_path / "missing" / "output")
