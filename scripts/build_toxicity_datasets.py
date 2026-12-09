"""Split the toxicity CSV into separate, scrubbed datasets.

Usage:
    python scripts/build_toxicity_datasets.py "<input.csv>" data/toxicity/release

Outputs (text + labels only; no ids, timestamps, internal scores or brand names):
    human_moderated_{train,validation,test}.csv  rows a human moderator decided (label: blocked=1)
    human_toxicity_review.csv                   rows hand-labelled toxic / not toxic
    auto_moderated.csv                          remaining rows: automated outcome + Perspective scores
"""

from __future__ import annotations

import csv
import html
import random
import re
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- scrubbing
BRAND_TOKEN = r"(?:open[\s_-]?web|ad[\s_-]?you[\s_-]?like|spot[\s._-]?im|\bow_\w+)"
SCRUBBERS = [  # order matters: emails before URLs (or the domain gets eaten first)
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    ("url", re.compile(r"(?:https?:/+|www\.)[^\s\"'<>]+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|io|co|im|me|ly|gov|edu|us|uk|ca)\b(?:/[^\s\"'<>]*)?", re.I), "[URL]"),
    ("url", re.compile(r"\b[\w-]+\s+\.(?:com|net|org|gov)/[^\s\"'<>]*", re.I), "[URL]"),  # "site .com/path"
    ("handle", re.compile(r"(?<![\w@])@[A-Za-z][A-Za-z0-9_]+"), "[USER]"),
    ("username", re.compile(r"\b[A-Za-z]+(?:_[A-Za-z]+)*_[A-Za-z]*\d{2,}\b"), "[USER]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"), "[PHONE]"),
    ("long_number", re.compile(r"(?<!\d)\d{9,}(?!\d)"), "[NUMBER]"),
    ("brand", re.compile(BRAND_TOKEN, re.I), "[PLATFORM]"),
]


def to_text(raw_html: str) -> str:
    """HTML comment body -> plain text, keeping original casing."""
    t = re.sub(r"<\s*(?:br|/p|/div|/li)\s*/?>", " ", raw_html, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ")
    return re.sub(r"\s+", " ", t).strip()


def scrub(text: str, stats: Counter) -> str:
    for name, pattern, repl in SCRUBBERS:
        text, n = pattern.subn(repl, text)
        stats[name] += n
    return text


# ------------------------------------------------------------------ build
def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in rows)


def main(src: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()

    rows = []
    for r in csv.DictReader(open(src, newline="", encoding="utf-8")):
        text = scrub(to_text(r["text_content"]), stats)
        if len(text) < 2 or not re.search(r"[A-Za-z]", text) or re.fullmatch(r"(?:\[\w+\]\s*)+", text):
            stats["dropped_empty"] += 1
            continue
        rows.append({
            "text": text,
            "message_type": r["message_type"],
            "human_decided": r["final_manually_resolved"] == "TRUE",
            "blocked": int(r["final_state"] == "blocked"),
            "manual": r["manual"],
            "perspective_toxicity": r["perspective_toxicity"],
            "perspective_severe_toxicity": r["perspective_severe_toxicity"],
        })

    # Deduplicate on normalized text. Priority: hand-labelled > human-decided > automated,
    # so the same text never sits in two datasets/splits.
    rank = lambda r: (r["manual"] != "", r["human_decided"])  # noqa: E731
    best: dict[str, dict] = {}
    for r in rows:
        key = r["text"].lower()
        if key not in best or rank(r) > rank(best[key]):
            best[key] = r
    stats["dropped_duplicate"] = len(rows) - len(best)
    rows = list(best.values())
    for i, r in enumerate(rows):
        r["id"] = f"c{i:06d}"

    review = [r for r in rows if r["manual"] != ""]
    human = [r for r in rows if r["manual"] == "" and r["human_decided"]]
    auto = [r for r in rows if r["manual"] == "" and not r["human_decided"]]

    for r in review:
        r["toxic"] = int(r["manual"])
    for r in human + auto:
        r["label"] = r["blocked"]
        r["moderation_outcome"] = "blocked" if r["blocked"] else "approved"

    # Stratified 80/10/10 split of the human-moderated set.
    rng = random.Random(42)
    splits = {"train": [], "validation": [], "test": []}
    for lbl in (0, 1):
        group = [r for r in human if r["label"] == lbl]
        rng.shuffle(group)
        n = len(group)
        splits["train"] += group[: int(0.8 * n)]
        splits["validation"] += group[int(0.8 * n): int(0.9 * n)]
        splits["test"] += group[int(0.9 * n):]
    for name, part in splits.items():
        rng.shuffle(part)
        write(out / f"human_moderated_{name}.csv", part, ["id", "text", "message_type", "label"])

    write(out / "perspective_scores.csv", [r for r in rows if r["perspective_toxicity"]],
          ["id", "text", "perspective_toxicity", "perspective_severe_toxicity"])
    write(out / "human_toxicity_review.csv", review, ["id", "text", "message_type", "toxic"])
    write(out / "auto_moderated.csv", auto,
          ["id", "text", "message_type", "moderation_outcome", "perspective_toxicity", "perspective_severe_toxicity"])

    print("scrubbed:", {k: v for k, v in stats.items()})
    for f in sorted(out.glob("*.csv")):
        data = list(csv.DictReader(f.open(newline="", encoding="utf-8")))
        col = next((c for c in ("toxic", "label", "moderation_outcome") if c in data[0]), None)
        dist = dict(Counter(d[col] for d in data)) if col else ""
        print(f"{f.name:<34} {len(data):>6} rows  {dist}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
