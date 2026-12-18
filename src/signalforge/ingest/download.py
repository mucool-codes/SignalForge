"""Download raw log files. Raw files are never edited after download."""

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from signalforge.config import Settings


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(settings: Settings, dataset: str, size: str) -> Path:
    """Download a dataset ("sample" or "full") and return the path of its log file.

    A checksum file is written next to the log so later runs can tell if it changed.
    """
    cfg = settings.datasets[dataset]
    raw = settings.raw_dir(dataset)

    if size == "sample":
        log_path = raw / f"{dataset}_2k.log"
        if not log_path.exists():
            _fetch(cfg.sample_url, log_path)
    elif size == "full":
        log_path = raw / cfg.log_file
        if not log_path.exists():
            archive = raw / "archive.zip"
            if not archive.exists():
                _fetch(cfg.full_url, archive)
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(raw)
    else:
        raise ValueError(f"size must be 'sample' or 'full', got {size!r}")

    log_path.with_suffix(".sha256").write_text(sha256(log_path) + "\n")
    return log_path


def download_truth(settings: Settings, dataset: str) -> Path:
    """loghub's hand-labelled templates for the 2,000-line sample."""
    path = settings.raw_dir(dataset) / f"{dataset}_2k_truth.csv"
    if not path.exists():
        _fetch(settings.datasets[dataset].sample_truth_url, path)
    return path
