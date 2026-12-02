"""Run data unification, leakage-free taxonomy mapping, preprocessing, and incident-disjoint splitting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare import prepare_unified_dataset
from src.utils import load_config, set_seed


def main() -> None:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    summary = prepare_unified_dataset(
        raw_dir=PROJECT_ROOT / cfg["paths"]["raw_dir"],
        processed_dir=PROJECT_ROOT / cfg["paths"]["processed_dir"],
        splits_dir=PROJECT_ROOT / cfg["paths"]["splits_dir"],
        annotations_dir=PROJECT_ROOT / cfg["paths"]["annotations_dir"],
        bbmp_limit=25000,
        nyc_limit=15000,
        seed=cfg["project"]["seed"],
    )
    print("Preprocessing & incident-disjoint splitting complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
