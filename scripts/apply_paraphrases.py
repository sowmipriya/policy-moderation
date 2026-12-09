"""Swap every comment in the datasets for its paraphrase.

Usage:
    python scripts/apply_paraphrases.py data/toxicity/datasets <paraphrase_dir> data/toxicity/datasets_paraphrased

<paraphrase_dir> holds *.jsonl files of {"comment_id", "comment"}. Rows without a
paraphrase are dropped (and counted), so the output never mixes in original text.
"""

from __future__ import annotations

import csv
import glob
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moderation.policy import build_user_message  # noqa: E402


def load_paraphrases(folder: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(glob.glob(f"{folder}/*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                if x.get("comment", "").strip():
                    out[x["comment_id"]] = x["comment"].strip()
    return out


def main(src: str, para_dir: str, dst: str) -> None:
    src_p, dst_p = Path(src), Path(dst)
    para = load_paraphrases(para_dir)
    print(f"paraphrases loaded: {len(para)}")
    stats: Counter = Counter()

    for path in sorted(src_p.glob("*/*")):
        out = dst_p / path.relative_to(src_p)
        out.parent.mkdir(parents=True, exist_ok=True)
        name = str(path.relative_to(src_p))
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            kept = []
            for r in rows:
                if r["comment_id"] in para:
                    r["comment"] = para[r["comment_id"]]
                    kept.append(r)
            with out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(kept)
        elif path.suffix == ".jsonl":  # 11_moderation_sft chat format
            rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            kept = []
            for r in rows:
                if r["id"] in para:
                    r["messages"][1]["content"] = build_user_message(para[r["id"]], None)
                    kept.append(r)
            with out.open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        else:
            continue
        stats[name] = len(rows) - len(kept)
        print(f"{name:<45} {len(kept):>6} / {len(rows):<6} rows")

    shutil.copy(src_p / "README.md", dst_p / "README.md")
    readme = dst_p / "README.md"
    readme.write_text(readme.read_text().replace(
        "# Comment moderation datasets",
        "# Comment moderation datasets (paraphrased)\n\nEvery comment has been reworded by an LLM. "
        "Offensive words, placeholders and names were kept verbatim so the labels still apply.",
        1))
    missing = sum(stats.values())
    print(f"rows dropped for lack of a paraphrase: {missing}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
