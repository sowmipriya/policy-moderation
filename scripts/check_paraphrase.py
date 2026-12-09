"""Check paraphrased comments against the originals.

Usage:
    python scripts/check_paraphrase.py original.jsonl paraphrased.jsonl [more pairs...]

Reports per comment and overall:
- changed_words: share of original words that no longer appear in the paraphrase
- kept_4grams: share of original 4-word sequences still present (searchable phrases)
- offensive words / placeholders that went missing (labels may no longer hold)
"""

from __future__ import annotations

import json
import re
import sys

PLACEHOLDERS = re.compile(r"\[(?:URL|EMAIL|USER|PHONE|NUMBER|PLATFORM)\]")
# Common offensive stems; any original token starting with one must survive verbatim.
OFFENSIVE = re.compile(
    r"^(?:idiot|moron|stupid|dumb|fool|loser|clown|scum|trash|garbage|pig|rat|retard|imbecil|"
    r"cretin|jerk|ass|arse|bitch|bastard|crap|damn|dick|cock|cunt|fuck|f\*|shit|piss|slut|whore|"
    r"hoe|pussy|douche|twat|wanker|kill|die|murder|shoot|hang|nazi|commie|libtard|demonrat|"
    r"rethug|trumptard|maga\w*tard|n[i1]gg|fag|tranny|kike|spic|chink|wetback|savage|animal)"
    r"(?:s|es|ed|ing|er|ers|ic|y|ish)?$",
    re.I,
)
WORD = re.compile(r"[A-Za-z0-9'*@#-]+")


def words(t: str) -> list[str]:
    return [w.lower() for w in WORD.findall(t)]


def score(orig: str, para: str) -> dict:
    ow, pw = words(orig), words(para)
    pset = set(pw)
    changed = sum(w not in pset for w in ow) / max(1, len(ow))
    grams = lambda ws: {tuple(ws[i:i + 4]) for i in range(len(ws) - 3)}  # noqa: E731
    og = grams(ow)
    kept4 = len(og & grams(pw)) / len(og) if og else 0.0
    stems = {w[:5] for w in pw}  # "idiots" -> "idiot" still counts as kept
    lost_off = sorted({w for w in ow if OFFENSIVE.match(w) and w[:5] not in stems})
    lost_ph = sorted(set(PLACEHOLDERS.findall(orig)) - set(PLACEHOLDERS.findall(para)))
    # Possible fabrication: a longer comment whose names/numbers and almost all words vanished.
    anchors = {w for w in re.findall(r"(?<![.!?]\s)(?<!^)\b(?:[A-Z][a-z]{2,}|\d+)\b", orig)}
    kept_anchor = sum(a.lower() in pset or a in para for a in anchors) / len(anchors) if anchors else 1.0
    suspect = len(ow) >= 8 and changed >= 0.85 and kept_anchor < 0.5
    return {"suspect": suspect, "changed_words": changed, "kept_4grams": kept4, "lost_offensive": lost_off,
            "lost_placeholders": lost_ph, "len_ratio": len(para) / max(1, len(orig)), "n_words": len(ow)}


def main(pairs: list[str]) -> None:
    results = []
    for src, out in zip(pairs[::2], pairs[1::2]):
        a = [json.loads(line) for line in open(src, encoding="utf-8") if line.strip()]
        b = {x["comment_id"]: x["comment"] for x in (json.loads(line) for line in open(out, encoding="utf-8") if line.strip())}
        missing = [x["comment_id"] for x in a if x["comment_id"] not in b]
        if missing:
            print(f"{out}: {len(missing)} missing ids")
        part = [{"id": x["comment_id"], **score(x["comment"], b[x["comment_id"]])} for x in a if x["comment_id"] in b]
        run = longest = 0
        for r in part:
            run = run + 1 if r["suspect"] else 0
            longest = max(longest, run)
        if longest >= 3:
            print(f"{out}: {longest} suspect rows in a row (possible invented block)")
        results += part

    n = len(results)
    long = [r for r in results if r["n_words"] >= 4]
    unchanged = [r for r in results if r["changed_words"] == 0 and r["n_words"] >= 2]
    print(f"comments checked: {n}")
    print(f"avg words changed: {sum(r['changed_words'] for r in results) / n:.0%}")
    print(f"avg 4-word phrases kept (4+ word comments): {sum(r['kept_4grams'] for r in long) / max(1, len(long)):.0%}")
    print(f"comments with a 4-word phrase still searchable: {sum(r['kept_4grams'] > 0 for r in long)}/{len(long)}")
    print(f"unchanged (2+ words): {len(unchanged)}")
    lo = [r for r in results if r["lost_offensive"]]
    print(f"comments that lost an offensive word: {len(lo)}")
    for r in lo[:15]:
        print("   ", r["id"], r["lost_offensive"])
    sus = [r for r in results if r["suspect"]]
    print(f"suspect (names/numbers gone, little overlap): {len(sus)}", [r["id"] for r in sus[:10]])
    lp = [r for r in results if r["lost_placeholders"]]
    print(f"comments that lost a placeholder: {len(lp)}", [r["id"] for r in lp[:10]])
    odd = [r for r in results if not 0.5 <= r["len_ratio"] <= 2.0 and r["n_words"] >= 4]
    print(f"length changed >2x: {len(odd)}", [r["id"] for r in odd[:10]])


if __name__ == "__main__":
    main(sys.argv[1:])
