"""Skill loading and matching."""

from __future__ import annotations

import json
from pathlib import Path

SKILLS_DIR = Path(__file__).parent / "definitions"

INTENT_TO_SKILL = {
    "return_exchange": "return_handling",
    "refund": "refund",
    "logistics": "order_tracking",
    "order_inquiry": "order_tracking",
    "cancel_order": "order_cancellation",
    "recommendation": "product_recommend",
    "product_consult": "product_recommend",
}


# Domain actions are fixed in code. A skill cannot grant itself permissions.
ACTIONS = {
    "return_handling": ("create_return_request", "return_id", "return", ["order_id", "reason"]),
    "refund": ("create_refund_request", "refund_id", "refund", ["order_id", "reason"]),
    "order_cancellation": ("cancel_order", "status", "cancel", ["order_id"]),
}


def validate_skills(skills: list[dict], registered: set[str]) -> None:
    from app.core.task import WRITES

    names = set()
    for skill in skills:
        name = skill["name"]
        tools = set(skill["tools"])
        if name in names or not tools or tools - registered or not skill.get("steps"):
            raise ValueError(f"Invalid skill name or tool list: {name}")
        names.add(name)
        writes = tools.intersection(WRITES.values())
        if name not in ACTIONS:
            if writes or skill.get("action"):
                raise ValueError(f"Read skill cannot declare writes: {name}")
            continue
        action, receipt, kind, required = ACTIONS[name]
        if (
            writes != {action}
            or skill.get("action") != action
            or skill.get("receipt") != receipt
            or skill.get("required") != required
            or skill.get("policy_check") != kind
            or skill.get("stages") != ["checking", "needs_information", "pending", "submitted"]
            or set(skill.get("read_tools", [])) != tools - {action}
        ):
            raise ValueError(f"Invalid workflow configuration: {name}")
    if not set(ACTIONS).issubset(names):
        raise ValueError("Missing required after-sale skill")


def load_skills() -> list[dict]:
    skills: list[dict] = []
    if not SKILLS_DIR.exists():
        return skills
    for path in sorted(SKILLS_DIR.glob("*.json")):
        skills.append(json.loads(path.read_text(encoding="utf-8")))
    return skills


def skill_by_name(name: str) -> dict | None:
    for skill in load_skills():
        if skill.get("name") == name:
            return skill
    return None


def match_skill(query: str, intent_label: str = "") -> dict | None:
    """Prefer the classified intent; use triggers for unmapped policy intents."""
    from app.core.task import goals_for

    if any(g.kind == "refund_status" for g in goals_for(query)):
        return skill_by_name("refund_status")
    mapped = INTENT_TO_SKILL.get(intent_label)
    if mapped:
        return skill_by_name(mapped)
    for skill in load_skills():
        if any(trigger in query for trigger in skill.get("triggers", [])):
            return skill
    return None
