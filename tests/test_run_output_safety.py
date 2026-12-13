import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import clean  # noqa: E402
import ingest  # noqa: E402

def test_ingestion_writes_rejections_to_run_dir_and_preserves_temp_sentinel(monkeypatch, tmp_path):
    run_dir = tmp_path / "reports" / "runs" / "sample"
    
    project_root = tmp_path / "project"
    
    shared_file = (
        project_root / "data" / "interim" / "rejected_traffic_records.csv"
    )
    
    shared_file.parent.mkdir(parents=True)
    shared_file.write_text("preserve this file", encoding="utf-8")
    
    monkeypatch.setattr(ingest, "RUN_DIR", run_dir)
    
    traffic_data = pd.DataFrame({
        "road_id": ["NL-001"],
        "date": ["2025-01-01"],
        "time": ["00:00"],
        "traffic_volume": [-1],
        "avg_speed": [30],
        "occupancy": [20],
    })
    
    ingest.save_rejected_records(traffic_data)
    
    assert shared_file.read_text(encoding="utf-8") == "preserve this file"
    assert (run_dir / "ingest" / "rejected_traffic_records.csv").is_file()

def test_cleaning_accepts_only_expected_ingestion_rejection_file(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    
    expected_file = run_dir / "ingest" / "rejected_traffic_records.csv"
    expected_file.parent.mkdir(parents=True)
    expected_file.write_text("rejected rows", encoding="utf-8")
    
    monkeypatch.setattr(clean, "RUN_DIR", run_dir)
    
    clean.ensure_fresh_run_directory()

@pytest.mark.parametrize(
    ("unexpected_entry", "is_directory"),
    
    [
        ("ingest/extra.txt", False),
        ("ingest/unexpected_dir", True),
        ("extra.txt", False),
        ("unexpected_dir", True),
    ],
)
def test_cleaning_rejects_unexpected_run_directory_contents(monkeypatch, tmp_path, unexpected_entry, is_directory):
    run_dir = tmp_path / "run"
    
    expected_file = run_dir / "ingest" / "rejected_traffic_records.csv"
    expected_file.parent.mkdir(parents=True)
    expected_file.write_text("rejected rows", encoding="utf-8")
    
    unexpected_path = run_dir / unexpected_entry
    unexpected_path.parent.mkdir(parents=True, exist_ok=True)
    
    if is_directory:
        unexpected_path.mkdir()
    else:
        unexpected_path.write_text("unexpected", encoding="utf-8")
    
    monkeypatch.setattr(clean, "RUN_DIR", run_dir)
    
    with pytest.raises(FileExistsError, match="unexpected entry"):
        clean.ensure_fresh_run_directory()
