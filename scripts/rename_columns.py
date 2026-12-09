"""Rename CSV columns in every dataset folder to the public-facing names.

Usage:
    python scripts/rename_columns.py data/toxicity/datasets

Only CSV headers change. 11_moderation_sft/*.jsonl keeps its keys because
notebooks/finetune_moderation.ipynb reads them.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

COLUMNS = {
    "id": "comment_id",
    "text": "comment",
    "message_type": "post_type",
    "label": "removed",
    "blocked": "removed",
    "moderation_outcome": "decision",
    "toxic": "is_toxic",
    "spam": "is_spam",
    "spam_rule": "is_spam_keyword_rule",
    "severity": "severity_level",
    "target": "target_type",
    "categories": "policy_categories",
    "kind": "disagreement_type",
    "notes": "annotator_note",
    "perspective_toxicity": "toxicity_score",
    "perspective_severe_toxicity": "severe_toxicity_score",
}

GLOSSARY = """
## Columns

| Column | Meaning |
|---|---|
| `comment_id` | Row id, unique within this release (not from the source system) |
| `comment` | Comment text with personal info masked |
| `post_type` | `comment` (top level) or `reply` |
| `removed` | 1 = the comment was removed by moderation, 0 = kept |
| `decision` | `approved` or `blocked` by automated moderation |
| `is_toxic` | 1 = toxic |
| `is_spam` | 1 = spam / scam / promotion |
| `is_spam_keyword_rule` | 1 = matched a simple keyword rule (weak label) |
| `severity_level` | `none`, `mild` or `severe` |
| `target_type` | Who the toxicity targets: `none`, `individual`, `group`, `public_figure` |
| `policy_categories` | `;`-separated policy categories |
| `disagreement_type` | `blocked_but_clean` or `approved_but_toxic` |
| `annotator_note` | Short free-text note from the annotator |
| `toxicity_score`, `severe_toxicity_score` | 0-1 scores from Google's Perspective API |
"""


def main(root: str) -> None:
    root_path = Path(root)
    for path in sorted(root_path.glob("*/*.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        rows[0] = [COLUMNS.get(c, c) for c in rows[0]]
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        print(f"{path.relative_to(root_path)}: {', '.join(rows[0])}")
    readme = root_path / "README.md"
    if readme.exists() and "## Columns" not in readme.read_text():
        readme.write_text(readme.read_text() + GLOSSARY)


if __name__ == "__main__":
    main(sys.argv[1])
