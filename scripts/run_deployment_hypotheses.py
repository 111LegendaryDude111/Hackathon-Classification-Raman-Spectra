#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman_hsp70.cli import run_deployment_hypotheses_cli


if __name__ == "__main__":
    run_deployment_hypotheses_cli()
