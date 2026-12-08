"""Small JSON output helpers for the four-GPU training driver."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    os.replace(temp_path, path)


def report_metrics(metrics, *, step=None, stage=None):
    root = Path(os.environ["SUDOKU_RUN_DIR"])
    atomic_json(root/"metrics.json", dict(metrics=metrics, step=step, stage=stage, updated_at=now()))
