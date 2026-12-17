"""Where the repository keeps its settings, data and results. Every script and the notebook use these."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config" / "config.toml"
DATA = ROOT / "data"
RESULTS = ROOT / "reports"
CONFIG = tomllib.loads(CONFIG_FILE.read_text())
