from pathlib import Path
import platform
import runpy
import tempfile

import numpy as np
import pandas as pd

from .config import KEYS, PACKER
from .data import make_ranking_dataset
from .features import UNKNOWN
from .models import ADAPTERS, CONFIGS, EXTENSIONS, configuration
import subprocess


def gpu_info():
    try:
        return subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
            "--format=csv,noheader", "-i", "0",
        ], text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    import catboost
    import lightgbm
    import numpy
    import pandas
    import xgboost

    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "gpu": gpu_info(),
        "libraries": {m.__name__: m.__version__
                      for m in (numpy, pandas, lightgbm, xgboost, catboost)},
    }


def probe_data(training):
    size = 1200 if training else 120
    keys = pd.DataFrame({"search_id": [f"{i // 12:04}" for i in range(size)],
                         "item_id": [f"{i % 12:02}" for i in range(size)]})
    rng = np.random.default_rng(42)
    y = np.tile([0, 0, 1, 3], size // 4)
    values = rng.normal(y, 0.5).astype(np.float32)
    values[::11] = np.nan
    cats = ["1", "2", None, "1" if training else UNKNOWN]
    X = pd.DataFrame({"value": values, "category": pd.Categorical(
        cats * (size // 4), categories=["1", "2", UNKNOWN])})
    return make_ranking_dataset(keys, X, y if training else None)


def probe(kind):
    config = configuration(kind, trees=5)
    adapter = ADAPTERS[config["library"]]
    train, test = probe_data(True), probe_data(False)
    model = adapter.train_model(train, config)
    before = adapter.predict(model, test, 5)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("model" + EXTENSIONS[config["library"]])
        adapter.save_model(model, path)
        after = adapter.predict(adapter.load_model(path), test, 5)
    if not np.isfinite(before).all() or np.ptp(before) == 0:
        raise ValueError(f"Invalid predictions: {kind}")
    np.testing.assert_array_equal(before, after)
    pack = runpy.run_path(str(PACKER))["pack_submission"]
    if pack(test.keys.assign(score=before)) != pack(test.keys.assign(score=after)):
        raise ValueError("Top-10 changed on load")
    return {"train": config["device"], "predict": "cpu", "reload": True}


def doctor():
    report = environment()
    report["available"] = {}
    report["excluded"] = {}
    for kind, (_, device, _) in CONFIGS.items():
        if device == "gpu" and not report["gpu"]:
            report["excluded"][kind] = "GPU unavailable"
            continue
        report["available"][kind] = probe(kind)
    return report


def baseline(paths=None):
    from .config import KEYS, Paths
    from .data import load_train
    from .metrics import evaluate

    frame = load_train("baseline", None, paths or Paths())
    score, series = evaluate(frame[KEYS], frame.target, frame.pctr)
    return {"E0": score, "searches": len(series)}
