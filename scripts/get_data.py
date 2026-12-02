"""Download the public inputs used by the replication notebooks.

    python scripts/get_data.py

Creates (all git-ignored):
    data/raw/sipp1991.dta                 401(k) data (Chernozhukov & Hansen 2004)
    data/raw/mpdta.csv                    minimum wage and teen employment (Callaway & Sant'Anna 2021)
    external/lalonde/                     Imbens & Xu replication repository (MIT)
    external/grf_acic18/                  Athey & Wager (2019) script and synthetic data (grf, GPL-3)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIPP_URL = "https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta"
MPDTA_URL = "https://raw.githubusercontent.com/d2cml-ai/csdid/main/data/mpdta.csv"


def run(cmd, cwd=None):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def get_sipp():
    out = ROOT / "data" / "raw" / "sipp1991.dta"
    if out.exists():
        print("exists:", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SIPP_URL, out)
    print("saved:", out)


def get_mpdta():
    out = ROOT / "data" / "raw" / "mpdta.csv"
    if out.exists():
        print("exists:", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MPDTA_URL, out)
    print("saved:", out)


def get_lalonde():
    out = ROOT / "external" / "lalonde"
    if out.exists():
        print("exists:", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", "https://github.com/xuyiqing/lalonde.git", str(out)])


def get_acic18():
    out = ROOT / "external" / "grf_acic18"
    if out.exists():
        print("exists:", out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/grf-labs/grf.git", tmp])
        run(["git", "sparse-checkout", "set", "experiments/acic18"], cwd=tmp)
        shutil.copytree(Path(tmp) / "experiments" / "acic18", out)
    print("saved:", out)


if __name__ == "__main__":
    get_sipp()
    get_mpdta()
    get_lalonde()
    get_acic18()
