import yaml
from pathlib import Path

# Path always relative to this current file
BASE_DIR = Path(__file__).parent

def load_config() -> dict:
    config_path = BASE_DIR / "config.yaml"
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
    
    