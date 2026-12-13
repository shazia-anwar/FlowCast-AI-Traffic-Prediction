import os
import shutil
import subprocess
import sys

from pathlib import Path

from project_config import (PROJECT_ROOT, get_model_dir, get_run_dir, get_run_id, require_paths_absent,)

PIPELINE_SCRIPTS = (
    "src/ingest.py",
    "src/clean.py",
    "src/features.py",
    "src/ml_models.py",
    "src/dl_model.py",
    "src/evaluate.py",
)

def preflight_output_paths():
    run_id = get_run_id("pipeline")
    run_dir = get_run_dir(run_id)
    model_dir = get_model_dir(run_id, "output")
    
    require_paths_absent((run_dir, model_dir))
    check_available_space(run_dir, model_dir)
    
    return run_id, run_dir, model_dir

def directory_size(directory):
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Reference directory is missing: {directory}"
        )
    
    total_size = 0
    
    for path in directory.rglob("*"):
        if path.is_file():
            total_size += path.stat().st_size
    
    return total_size

def available_space_path(path):
    path = Path(path)
    
    while not path.exists():
        parent = path.parent
        
        if parent == path:
            raise FileNotFoundError(
                f"Configured output drive is unavailable: {path}"
            )
        
        path = parent
    
    return path

def check_available_space(run_dir, model_dir):
    dashboard_run_dir = get_run_dir(get_run_id("dashboard"))
    dashboard_model_dir = get_model_dir(
        get_run_id("dashboard"), "existing"
    )
    
    estimated_run_bytes = directory_size(dashboard_run_dir)
    estimated_model_bytes = directory_size(dashboard_model_dir)
    
    output_requirements = [
        ("run reports and data", run_dir, estimated_run_bytes),
        ("model artifacts", model_dir, estimated_model_bytes),
    ]
    
    for output_name, output_path, estimated_bytes in output_requirements:
        drive_path = available_space_path(output_path.parent)
        free_bytes = shutil.disk_usage(drive_path).free
        
        if free_bytes < estimated_bytes:
            raise OSError(
                f"Insufficient free space for {output_name} at {output_path}. "
                f"Available: {free_bytes} bytes; estimated output size: "
                f"{estimated_bytes} bytes. This is only an estimate."
            )

def run_pipeline():
    run_id, run_dir, model_dir = preflight_output_paths()
    
    environment = os.environ.copy()
    environment["FLOWCAST_RUN_ID"] = run_id
    
    for relative_script in PIPELINE_SCRIPTS:
        script = PROJECT_ROOT / relative_script
        
        try:
            subprocess.run(
                [sys.executable, str(script)],
                cwd=PROJECT_ROOT,
                env=environment,
                check=True
            )
        
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Pipeline stopped at {relative_script} with exit code "
                f"{error.returncode}. Existing outputs were preserved. "
                f"Partial run: {run_dir}; model outputs: {model_dir}. "
                "Use a new RUN_ID for another attempt."
            ) from error
    
    return run_dir, model_dir

if __name__ == "__main__":
    run_dir, model_dir = run_pipeline()
    
    print(
        f"Pipeline completed. Reports/data: {run_dir}; "
        f"models: {model_dir}"
    )
