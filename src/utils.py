import pandas as pd

from pathlib import Path

def get_project_root():
    return Path(__file__).resolve().parent.parent

def load_csv(file_path):
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    data = pd.read_csv(file_path)
    
    return data

def save_csv(data, file_path):
    file_path = Path(file_path)
    
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    
    data.to_csv(
        file_path,
        index=False,
    )

def create_folder(folder_path):
    folder_path = Path(folder_path)
    
    folder_path.mkdir(
        parents=True,
        exist_ok=True,
    )
    
    return folder_path
