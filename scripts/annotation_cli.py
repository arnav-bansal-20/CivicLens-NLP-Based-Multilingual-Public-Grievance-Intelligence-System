"""Interactive CLI workflow for human annotation of genuine complaints (data/annotations/human_annotation_queue_500.csv)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare import TAXONOMY_CATEGORIES
from src.urgency.models import URGENCY_LABELS


def main() -> None:
    queue_path = PROJECT_ROOT / "data/annotations/human_annotation_queue_500.csv"
    if not queue_path.exists():
        print("Annotation queue not found. Run `python scripts/preprocess.py` first.")
        return

    df = pd.read_csv(queue_path, dtype=str).fillna("")
    pending = df[df["human_category"] == ""]
    print(f"Loaded {len(df)} genuine complaints ({len(pending)} pending annotation).")
    print("Categories:", ", ".join(f"{i}:{c}" for i, c in enumerate(TAXONOMY_CATEGORIES)))
    print("Urgencies :", ", ".join(f"{i}:{u}" for i, u in enumerate(URGENCY_LABELS)))
    print("Enter 'q' at any prompt to save and exit.\n")

    annotator = input("Annotator ID: ").strip() or "annotator_1"
    for idx in pending.index:
        row = df.loc[idx]
        print(f"\n[{row['complaint_id']}] ({row['location']}) {row['text']}")
        c_in = input("Category index (0-9, or s=skip, q=quit): ").strip().lower()
        if c_in == "q":
            break
        if c_in == "s" or not c_in.isdigit() or int(c_in) >= len(TAXONOMY_CATEGORIES):
            continue
        u_in = input("Urgency index (0=Low, 1=Medium, 2=High, 3=Critical): ").strip()
        if not u_in.isdigit() or int(u_in) >= len(URGENCY_LABELS):
            continue
        df.at[idx, "human_category"] = TAXONOMY_CATEGORIES[int(c_in)]
        df.at[idx, "human_urgency"] = URGENCY_LABELS[int(u_in)]
        df.at[idx, "annotator_id"] = annotator

    df.to_csv(queue_path, index=False)
    done = (df["human_category"] != "").sum()
    print(f"\nSaved annotations to {queue_path}. Total annotated: {done}/{len(df)}")


if __name__ == "__main__":
    main()
