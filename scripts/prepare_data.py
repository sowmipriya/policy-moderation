"""Convert raw Aegis-style JSON into chat-format JSONL for fine-tuning.

Usage:
    python scripts/prepare_data.py            # reads data/raw, writes data/processed

Each output line: {"id", "messages": [system, user, assistant], "prompt_label",
"response_label", "categories"}. Upload data/processed as a Kaggle Dataset.
"""

from __future__ import annotations

import collections
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moderation.policy import CATEGORIES, SYSTEM_PROMPT, build_target, build_user_message  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def convert(row: dict) -> dict | None:
    prompt = (row.get("prompt") or "").strip()
    if not prompt or prompt == "REDACTED":
        return None
    response = (row.get("response") or "").strip() or None
    response_label = row.get("response_label") if response else None
    if row.get("prompt_label") not in ("safe", "unsafe"):
        return None
    if response and response_label not in ("safe", "unsafe"):
        return None

    cats = [c.strip() for c in (row.get("violated_categories") or "").split(",") if c.strip()]
    cats = [c for c in cats if c in CATEGORIES]
    # Safe conversations carry no categories.
    if row["prompt_label"] == "safe" and response_label != "unsafe":
        cats = []

    return {
        "id": row["id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(prompt, response)},
            {"role": "assistant", "content": build_target(row["prompt_label"], response_label, cats)},
        ],
        "prompt_label": row["prompt_label"],
        "response_label": response_label,
        "categories": cats,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        rows = json.loads((RAW / f"{split}.json").read_text())
        kept = [r for r in (convert(x) for x in rows) if r]
        with (OUT / f"{split}.jsonl").open("w") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        labels = collections.Counter(r["prompt_label"] for r in kept)
        print(f"{split:<10} kept {len(kept):>6} / {len(rows):<6} prompt labels: {dict(labels)}")

    meta = ROOT / "kaggle" / "dataset-metadata.json"
    if meta.exists():
        shutil.copy(meta, OUT / "dataset-metadata.json")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
