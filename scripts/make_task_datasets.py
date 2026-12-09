"""Assemble task-specific datasets from the scrubbed release + annotation labels.

Usage:
    python scripts/make_task_datasets.py data/toxicity/release <labels_dir> data/toxicity/datasets

<labels_dir> holds labels*.jsonl from annotation: {"id", "toxic", "severity", "spam",
"target", "categories", "notes"}. Output: one folder per dataset, plus README.md.
"""

from __future__ import annotations

import csv
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moderation.policy import CATEGORIES, SYSTEM_PROMPT, build_target, build_user_message  # noqa: E402

SPAM_RULE = re.compile(
    r"\[(?:URL|PHONE|EMAIL)\]|whats\W?app|telegram|instagram|mentor|crypto|bitcoin|forex|"
    r"invest(?:ment|or)|earn(?:ed|ing)? \$|per (?:hour|week|month)|work(?:ing)? from home|click here|"
    r"dm me|inbox me|contact (?:her|him|me)",
    re.I,
)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in fields} for r in rows)


def split(rows: list[dict], key: str, seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    out = {"train": [], "validation": [], "test": []}
    for value in sorted({str(r[key]) for r in rows}):
        group = [r for r in rows if str(r[key]) == value]
        rng.shuffle(group)
        n = len(group)
        out["train"] += group[: int(0.8 * n)]
        out["validation"] += group[int(0.8 * n): int(0.9 * n)]
        out["test"] += group[int(0.9 * n):]
    for part in out.values():
        rng.shuffle(part)
    return out


def main(release: str, labels_dir: str, out_dir: str) -> None:
    rel, out = Path(release), Path(out_dir)
    human = {s: read_csv(rel / f"human_moderated_{s}.csv") for s in ("train", "validation", "test")}
    human_all = [r for rows in human.values() for r in rows]
    review = read_csv(rel / "human_toxicity_review.csv")
    auto = read_csv(rel / "auto_moderated.csv")

    labels = {}
    for f in sorted(glob.glob(f"{labels_dir}/labels*.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                x = json.loads(line)
                x["categories"] = [c for c in x.get("categories", []) if c in CATEGORIES]
                labels[x["id"]] = x
    text_by_id = {r["id"]: r for r in human_all + review + auto}
    annotated = [{**text_by_id[i], **lab} for i, lab in labels.items() if i in text_by_id]
    for a in annotated:
        a["categories"] = ";".join(a["categories"])
    summary: dict[str, str] = {}

    # 01 human moderation decisions
    for s, rows in human.items():
        write_csv(out / "01_human_moderation" / f"{s}.csv", rows, ["id", "text", "message_type", "label"])
    summary["01_human_moderation"] = f"{len(human_all)} rows, label 1=blocked by a human moderator"

    # 02 hand toxicity review
    write_csv(out / "02_human_toxicity_review" / "data.csv", review, ["id", "text", "message_type", "toxic"])
    summary["02_human_toxicity_review"] = f"{len(review)} rows, toxic labelled by a human reviewer"

    # 03 automated moderation outcome
    write_csv(out / "03_auto_moderation" / "data.csv", auto, ["id", "text", "message_type", "moderation_outcome"])
    summary["03_auto_moderation"] = f"{len(auto)} rows, outcome of automated moderation (no human review)"

    # 04 Perspective API scores (regression)
    scored = read_csv(rel / "perspective_scores.csv")
    write_csv(out / "04_perspective_scores" / "data.csv", scored,
              ["id", "text", "perspective_toxicity", "perspective_severe_toxicity"])
    summary["04_perspective_scores"] = f"{len(scored)} rows, Google Perspective toxicity scores 0-1 (regression)"

    # 05 hard cases: annotator vs moderation outcome disagreements
    hard = []
    for a in annotated:
        outcome = a.get("label", a.get("moderation_outcome"))
        blocked = str(outcome) in ("1", "blocked")
        if blocked != bool(a["toxic"] or a["spam"]):
            hard.append({**a, "blocked": int(blocked),
                         "kind": "blocked_but_clean" if blocked else "approved_but_toxic"})
    write_csv(out / "05_hard_cases" / "data.csv", hard, ["id", "text", "blocked", "toxic", "spam", "kind", "notes"])
    summary["05_hard_cases"] = f"{len(hard)} rows where the moderation outcome disagrees with annotation"

    # 06 spam: annotated gold + rule-based weak labels
    write_csv(out / "06_spam_detection" / "annotated.csv", annotated, ["id", "text", "spam"])
    weak = [{**r, "spam_rule": int(bool(SPAM_RULE.search(r["text"])))} for r in human_all + auto]
    write_csv(out / "06_spam_detection" / "weak_labels.csv", weak, ["id", "text", "spam_rule"])
    tp = sum(1 for a in annotated if a["spam"] and SPAM_RULE.search(a["text"]))
    fp = sum(1 for a in annotated if not a["spam"] and SPAM_RULE.search(a["text"]))
    fn = sum(1 for a in annotated if a["spam"] and not SPAM_RULE.search(a["text"]))
    rule_q = f"rule precision {tp / max(1, tp + fp):.2f}, recall {tp / max(1, tp + fn):.2f} on annotated rows"
    summary["06_spam_detection"] = (f"{len(annotated)} annotated + {len(weak)} weak-labelled rows; {rule_q}")

    # 07-10 annotation tasks
    for name, cols, desc in [
        ("07_toxicity_annotated", ["id", "text", "toxic"], "binary toxicity"),
        ("08_toxicity_severity", ["id", "text", "severity"], "none / mild / severe"),
        ("09_policy_categories", ["id", "text", "categories"], "multi-label policy categories (;-separated)"),
        ("10_toxicity_target", ["id", "text", "target"], "none / individual / group / public_figure"),
    ]:
        rows = annotated if name != "10_toxicity_target" else [a for a in annotated if a["toxic"]]
        write_csv(out / name / "data.csv", rows, cols)
        dist = Counter(str(r[cols[-1]]) for r in rows) if name != "09_policy_categories" else \
            Counter(c for r in rows for c in r["categories"].split(";") if c)
        summary[name] = f"{len(rows)} rows, {desc}; " + ", ".join(f"{k}={v}" for k, v in dist.most_common(8))

    # 11 chat-format SFT data for the training notebook (human decisions + annotated categories)
    cats_by_id = {a["id"]: [c for c in a["categories"].split(";") if c] for a in annotated}
    (out / "11_moderation_sft").mkdir(parents=True, exist_ok=True)
    for s, rows in human.items():
        with (out / "11_moderation_sft" / f"{s}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                label = "unsafe" if r["label"] == "1" else "safe"
                cats = cats_by_id.get(r["id"], []) if label == "unsafe" else []
                f.write(json.dumps({
                    "id": r["id"],
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": build_user_message(r["text"], None)},
                        {"role": "assistant", "content": build_target(label, None, cats)},
                    ],
                    "prompt_label": label, "response_label": None, "categories": cats,
                }, ensure_ascii=False) + "\n")
    summary["11_moderation_sft"] = f"{len(human_all)} chat examples for notebooks/finetune_moderation.ipynb"

    # 12 annotated split ready for training a multi-task classifier
    sp = split(annotated, "toxic")
    for s, rows in sp.items():
        write_csv(out / "12_annotated_multitask" / f"{s}.csv", rows,
                  ["id", "text", "toxic", "severity", "spam", "target", "categories"])
    summary["12_annotated_multitask"] = f"{len(annotated)} rows with all annotation fields, 80/10/10 split"

    agree = [a for a in annotated if "label" in a]
    agreement = sum((a["label"] == "1") == bool(a["toxic"] or a["spam"]) for a in agree) / max(1, len(agree))
    lines = ["# Comment moderation datasets", "",
             "Scrubbed comment-moderation data. No ids from the source system, timestamps, usernames, "
             "emails, phones, URLs, internal model scores or platform/company names. Placeholders: "
             "[URL] [EMAIL] [USER] [PHONE] [NUMBER] [PLATFORM]. A text appears in only one of datasets 01-03.",
             "", "Annotations (07-10, 12, spam in 06) were made by an LLM annotator (Claude), not by humans: "
             f"they agree with the human moderators' block/approve decision on {agreement:.0%} of the "
             f"{len(agree)} overlapping rows. Use them as silver labels.", "",
             "| Dataset | Contents |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in summary.items()]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:4])
