import os
import yaml

from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

@lru_cache(maxsize=1)
def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def _configured_path(value, environment_variable=None):
    if environment_variable:
        value = os.environ.get(environment_variable, value)
    
    path = Path(value).expanduser()
    
    if path.is_absolute():
        return path
    
    return (PROJECT_ROOT / path).resolve()

def get_data_path(key):
    return _configured_path(load_config()["paths"][key])

def get_run_id(kind="pipeline"):
    if kind == "pipeline":
        return os.environ.get(
            "FLOWCAST_RUN_ID",
            load_config()["pipeline"]["run_id"]
        )
    
    return load_config()[kind]["run_id"]

def get_run_dir(run_id=None):
    if run_id is None:
        run_id = get_run_id("pipeline")
    
    root = _configured_path(
        load_config()["paths"]["run_outputs"],
        "FLOWCAST_RUNS_ROOT"
    )
    
    return root / run_id

def get_model_root(kind="output"):
    if kind == "existing":
        environment_variable = "FLOWCAST_EXISTING_MODEL_ROOT"
    else:
        environment_variable = "FLOWCAST_MODEL_OUTPUT_ROOT"
    
    return _configured_path(
        load_config()["paths"]["model_root"],
        environment_variable
    )

def get_model_dir(run_id=None, kind="output"):
    if run_id is None:
        run_id = get_run_id("pipeline")
    
    return get_model_root(kind) / run_id

def require_paths_absent(paths):
    collisions = [
        Path(path) for path in paths
        if Path(path).exists()
    ]
    
    if collisions:
        details = "\n".join(str(path) for path in collisions)
        
        raise FileExistsError(
            "Refusing to reuse or overwrite existing FlowCast output paths:\n"
            + details
        )
