from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "configs" / "config.yml") as f:
    cfg = yaml.safe_load(f)

DATA_PATH = ROOT / cfg["paths"]["data"]
MODEL_PATH = ROOT / cfg["paths"]["model"]
PLOT_PATH = ROOT / cfg["paths"]["plot"]
METRICS_PATH = ROOT / cfg["paths"]["metrics"]