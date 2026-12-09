"""Remove company/brand references from the toxicity CSV and mask contact PII.

Usage:
    python scripts/clean_toxicity_csv.py "<input.csv>" data/toxicity/result_all_clean.csv

- Text: OpenWeb / AdYouLike / Spot.IM mentions -> [PLATFORM]; their URLs -> [URL];
  emails -> [EMAIL]; phone numbers -> [PHONE].
- Columns: ow_toxicity_score -> platform_toxicity_score; the unnamed, non-unique
  index column is replaced with a unique row_id.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter

BRAND_TOKEN = r"(?:open[\s_-]?web|ad[\s_-]?you[\s_-]?like|spot[\s._-]?im|\bow_\w+)"
# Any link (or bare domain) that contains a brand token anywhere, e.g. share links with
# ?spot_im_redirect_source=...&ow_module=... on publisher domains.
BRAND_URL = re.compile(
    r"(?:https?:/+|www\.)[^\s\"'<>]*?" + BRAND_TOKEN + r"[^\s\"'<>]*"
    r"|\b[\w.-]*(?:openweb|adyoulike|spotim|spot\.im)\.\w+[^\s\"'<>]*",
    re.I,
)
BRAND = re.compile(BRAND_TOKEN, re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
COLUMN_RENAMES = {"": "row_id", "ow_toxicity_score": "platform_toxicity_score"}
TEXT_COLUMNS = ("text_content", "text")


def clean(text: str, stats: Counter) -> str:
    for name, pattern, repl in (
        ("brand_url", BRAND_URL, "[URL]"),
        ("brand", BRAND, "[PLATFORM]"),
        ("email", EMAIL, "[EMAIL]"),
        ("phone", PHONE, "[PHONE]"),
    ):
        text, n = pattern.subn(repl, text)
        stats[name] += n
    return text


def main(src: str, dst: str) -> None:
    stats: Counter = Counter()
    with open(src, newline="", encoding="utf-8") as fin, open(dst, "w", newline="", encoding="utf-8") as fout:
        reader = csv.DictReader(fin)
        fields = [COLUMN_RENAMES.get(c, c) for c in reader.fieldnames]
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(reader):
            for col in TEXT_COLUMNS:
                row[col] = clean(row[col], stats)
            row[""] = str(i)
            writer.writerow({COLUMN_RENAMES.get(k, k): v for k, v in row.items()})
            stats["rows"] += 1
    print(dict(stats))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
