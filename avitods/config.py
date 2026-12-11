from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DS Bootcamp Classic ML + LLM 27w1"
PACKER = DATA / "pack_submission.py"
SEED = 42
KEYS = ["search_id", "item_id"]


@dataclass(frozen=True)
class Paths:
    data: Path = DATA
    outputs: Path = ROOT / "outputs"
