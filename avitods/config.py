from dataclasses import dataclass
import hashlib
import json
import os
import re
import subprocess
import tempfile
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

    def __post_init__(self):
        if self.data.resolve() == DATA.resolve() and self.outputs.resolve() != (ROOT / "outputs").resolve():
            raise ValueError("The official dataset requires its shared journal")

    def file(self, stage, run_id=None):
        if stage in ("holdout", "reproduce"):
            return self.outputs / "holdout" / f"{stage}.json"
        if stage == "benchmark":
            return self.outputs / "benchmarks" / "benchmark.json"
        if stage == "baseline":
            return self.outputs / "experiments" / "baseline.json"
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
            raise ValueError("Invalid run ID")
        if stage == "select":
            return self.outputs / "frozen" / f"{run_id}.json"
        if stage in ("train", "predict", "pack"):
            return self.outputs / "final" / run_id / f"{stage}.json"
        return self.outputs / "experiments" / run_id / f"{stage}.json"


STATES = (25, 50, 100, 150, 200, 300)
EXPERIMENTS = {
    "E1": ("lgb", "A"), "E2": ("lgb", "AB"), "E3": ("lgb", "ABC"),
    "E4": ("xgb", "A"), "E5": ("xgb", "AB"), "E6": ("xgb", "ABC"),
    "E10": ("cat_gpu", "ABC"), "E11": ("cat_cpu", "ABC"),
}
WEIGHTS = {"E7": (3, 1, 0), "E8": (1, 1, 0), "E9": (1, 3, 0),
           "E12": (1, 0, 1), "E13": (0, 1, 1), "E14": (1, 1, 1)}
EXPECTED = {2: 5958, 3: 5938, 4: 6397}
TOLERANCE = 0.001


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def component_code():
    return digest({name: sha(ROOT / "experiments" / name)
                   for name in ("component.py", "formulas.py", "preconfirm.py")})


def inputs(paths, *, include_train=True):
    files = ["test.csv.gz", "sample_submission.csv", "pack_submission.py"]
    if include_train:
        files.append("train.csv.gz")
    return {"code": digest({f.relative_to(ROOT).as_posix(): sha(f)
                             for f in sorted((ROOT / "avitods").rglob("*.py"))}),
            "lock": sha(ROOT / "uv.lock"),
            **{f: sha(PACKER if f == "pack_submission.py" else paths.data / f) for f in files}}


def git_state():
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT, text=True
        ).strip()
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def save_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(record, tmp, indent=2, sort_keys=True, allow_nan=False)
    os.replace(tmp.name, path)


def read_json(path):
    if not path.is_file():
        raise PermissionError(f"Missing prerequisite: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
