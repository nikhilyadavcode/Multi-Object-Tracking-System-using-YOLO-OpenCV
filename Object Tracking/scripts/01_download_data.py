"""
Download Oxford Town Centre assets.

The official Oxford URL has disappeared/reappeared over time, so this script
tries a few classroom-friendly sources and prints manual fallbacks when needed.
Dataset size is about 90-350 MB depending on source.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "OxfordTownCentre"
VIDEO = RAW / "TownCentreXVID.mp4"
GT = RAW / "TownCentre-groundtruth.top"
CALIB = RAW / "TownCentre-calibration.ci"

DIRECT_URLS = {
    "TownCentreXVID.avi": "http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentreXVID.avi",
    "TownCentre-groundtruth.top": "http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentre-groundtruth.top",
    "TownCentre-calibration.ci": "http://www.robots.ox.ac.uk/ActiveVision/Research/Projects/2009bbenfold_headpose/Datasets/TownCentre-calibration.ci",
}

ACADEMIC_TORRENT = "https://academictorrents.com/download/35e83806d9362a57be736f370c821960eb2f2a01.torrent"
KAGGLE_SLUG = "almightyj/oxford-town-centre"


def download(url: str, dst: Path) -> bool:
    print(f"Downloading {url}")
    try:
        urlretrieve(url, dst)
    except (URLError, TimeoutError, OSError) as exc:
        print(f"  failed: {exc}")
        return False
    return dst.exists() and dst.stat().st_size > 0


def try_direct() -> bool:
    ok = True
    for filename, url in DIRECT_URLS.items():
        dst = RAW / filename
        if dst.exists() and dst.stat().st_size > 0:
            continue
        ok = download(url, dst) and ok
    avi = RAW / "TownCentreXVID.avi"
    if avi.exists() and not VIDEO.exists():
        print("Converting AVI to MP4 with OpenCV/FFmpeg-compatible copy is recommended.")
        print(f"Keeping source video at: {avi}")
    return ok


def try_academic_torrents() -> bool:
    aria2c = shutil.which("aria2c")
    if not aria2c:
        return False
    torrent = RAW / "oxford-town-centre.torrent"
    if not torrent.exists() and not download(ACADEMIC_TORRENT, torrent):
        return False
    cmd = [aria2c, "--seed-time=0", "--dir", str(RAW), str(torrent)]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd) == 0


def try_kaggle() -> bool:
    kaggle = shutil.which("kaggle")
    if not kaggle:
        return False
    cmd = [kaggle, "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(RAW), "--unzip"]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd) == 0


def summarize() -> None:
    print("\nExpected files:")
    for path in [VIDEO, RAW / "TownCentreXVID.avi", GT, CALIB]:
        status = "OK" if path.exists() and path.stat().st_size > 0 else "missing"
        print(f"  {status:7} {path}")
    print("\nManual fallback:")
    print("  1. Academic Torrents page: https://academictorrents.com/details/35e83806d9362a57be736f370c821960eb2f2a01")
    print("  2. Kaggle page: https://www.kaggle.com/datasets/almightyj/oxford-town-centre")
    print(f"  3. Place files inside: {RAW}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["auto", "direct", "torrent", "kaggle"], default="auto")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    methods = {
        "direct": [try_direct],
        "torrent": [try_academic_torrents],
        "kaggle": [try_kaggle],
        "auto": [try_direct, try_academic_torrents, try_kaggle],
    }[args.source]

    for method in methods:
        if method():
            break

    summarize()
    if not (GT.exists() and (VIDEO.exists() or (RAW / "TownCentreXVID.avi").exists())):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
