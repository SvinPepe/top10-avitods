import platform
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


def doctor():
    return environment()
