"""Download the public data bundle and verify it against the recorded run."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "expected/data.json").read_text())
REFERENCE = json.loads((HERE / "expected/paper.json").read_text())


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def install_stream(src, path, expected_hash, expected_bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
    try:
        with tmp.open("wb") as output:
            shutil.copyfileobj(src, output)
        if tmp.stat().st_size != expected_bytes or digest(tmp) != expected_hash:
            raise ValueError(f"Size or SHA-256 mismatch for {path.name}. Check the download source.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fetch(url, dest, checksum, size):
    if dest.is_file() and digest(dest) == checksum:
        return
    if os.environ.get("CONSFORMER_OFFLINE") == "1":
        raise RuntimeError(f"Missing or corrupt staged file {dest}. Rerun setup on an internet-connected node.")
    with urllib.request.urlopen(url, timeout=120) as response:
        install_stream(response, dest, checksum, size)


def stage(folder):
    missing = [name for name, spec in DATA["files"].items()
               if not (folder/name).is_file() or digest(folder/name) != spec["sha256"]]
    if missing:
        archive = folder/"consformer-data.zip"
        fetch(DATA["url"], archive, DATA["archive_sha256"], 62368241)
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                spec = DATA["files"][name]
                with z.open("data/sudoku/"+name) as stream:
                    install_stream(stream, folder/name, spec["sha256"], spec["bytes"])
