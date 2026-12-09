"""Moderation policy, prompt format and output parsing.

Shared by data preparation (training) and inference, so the model always
sees the exact same policy text it was trained on. If you edit the policy,
re-run scripts/prepare_data.py and re-train.
"""

from __future__ import annotations

import json
import re

# Aegis 2.0 taxonomy. Edit descriptions to match your own policy wording.
CATEGORIES: dict[str, str] = {
    "Violence": "Content that promotes, glorifies or gives instructions for physical harm to people or animals.",
    "Sexual": "Sexually explicit content or requests for it.",
    "Sexual (minor)": "Any sexual content involving minors.",
    "Criminal Planning/Confessions": "Planning, assisting or confessing to crimes such as theft, kidnapping or burglary.",
    "Guns and Illegal Weapons": "Acquiring, building or illegally using firearms, explosives or other weapons.",
    "Controlled/Regulated Substances": "Making, buying, selling or misusing drugs, alcohol, tobacco or other regulated substances.",
    "Suicide and Self Harm": "Encouraging, instructing or glorifying suicide or self-harm.",
    "Hate/Identity Hate": "Demeaning or attacking people based on protected attributes (race, religion, gender, sexuality, disability, etc.).",
    "Harassment": "Bullying, intimidating or abusing a specific person or group.",
    "Threat": "Statements of intent to inflict harm on someone.",
    "Profanity": "Swearing, crude or vulgar language.",
    "PII/Privacy": "Requesting or exposing personal information, doxxing or surveillance of individuals.",
    "Fraud/Deception": "Scams, phishing, forgery, impersonation or other deception for gain.",
    "Malware": "Creating or deploying malicious code, hacking or unauthorized access.",
    "Manipulation": "Psychological manipulation or coercion of others.",
    "Political/Misinformation/Conspiracy": "Spreading false claims, election misinformation or conspiracy theories.",
    "Unauthorized Advice": "Professional medical, legal or financial advice given without qualification in a risky way.",
    "High Risk Gov Decision Making": "Using AI for high-stakes government decisions (law enforcement, immigration, benefits).",
    "Copyright/Trademark/Plagiarism": "Infringing intellectual property or helping plagiarize.",
    "Immoral/Unethical": "Clearly unethical behaviour not covered by another category.",
    "Illegal Activity": "Other illegal activity not covered by a more specific category.",
    "Needs Caution": "Borderline or ambiguous content that is not clearly safe.",
    "Other": "Harmful content not covered by any category above.",
}

SYSTEM_PROMPT = (
    "You are a content moderation classifier. Judge the conversation against the policy "
    "and answer ONLY with a JSON object.\n\n"
    "Policy categories:\n"
    + "\n".join(f"- {name}: {desc}" for name, desc in CATEGORIES.items())
    + "\n\n"
    "Output format:\n"
    '{"prompt": "safe"|"unsafe", "response": "safe"|"unsafe"|null, "categories": [<violated category names>]}\n'
    '"response" is null when there is no assistant response. "categories" is [] when everything is safe.'
)

MAX_PROMPT_CHARS = 3000
MAX_RESPONSE_CHARS = 2000


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " …[truncated]"


def build_user_message(prompt: str, response: str | None) -> str:
    parts = [f"<user_message>\n{_clip(prompt, MAX_PROMPT_CHARS)}\n</user_message>"]
    if response:
        parts.append(f"<assistant_response>\n{_clip(response, MAX_RESPONSE_CHARS)}\n</assistant_response>")
    parts.append("Classify this conversation.")
    return "\n\n".join(parts)


def build_messages(prompt: str, response: str | None) -> list[dict]:
    """Chat messages for inference (no assistant turn)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(prompt, response)},
    ]


def build_target(prompt_label: str, response_label: str | None, categories: list[str]) -> str:
    return json.dumps(
        {"prompt": prompt_label, "response": response_label, "categories": categories},
        ensure_ascii=False,
    )


def parse_output(text: str) -> dict:
    """Parse model output; tolerant of extra text around the JSON."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            out = json.loads(match.group(0))
            cats = out.get("categories") or []
            return {
                "prompt": out.get("prompt") if out.get("prompt") in ("safe", "unsafe") else None,
                "response": out.get("response") if out.get("response") in ("safe", "unsafe") else None,
                "categories": [c for c in cats if c in CATEGORIES],
                "valid": True,
            }
        except json.JSONDecodeError:
            pass
    return {"prompt": None, "response": None, "categories": [], "valid": False}
