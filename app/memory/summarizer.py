"""Bounded local topic ledger. No recursive model summaries or external I/O."""

from __future__ import annotations

import json

from app.core.task import orders_in
from app.memory.subjects import BY_KEY, mentions
from app.schemas.chat import ChatMessage


class ConversationSummarizer:
    """Store only controlled topic keys and counts as an audit digest.

    The transcript stays in messages. This ledger is never a source of
    authorization, order facts or policy text and is never fed to the model.
    """

    async def summarize(self, messages: list[ChatMessage], *, previous_summary: str = "") -> str:
        try:
            previous = json.loads(previous_summary)
        except (ValueError, TypeError):
            previous = None
        if not isinstance(previous, dict) or previous.get("schema") != "topics-v1":
            previous = {}
        valid = set(BY_KEY) | {"order", "other"}
        history = previous.get("recent", [])
        keys = (
            [k for k in history if isinstance(k, str) and k in valid][-8:]
            if isinstance(history, list)
            else []
        )
        covered = previous.get("user_turns", 0)
        if type(covered) is not int or covered < 0:
            covered = 0
        for msg in messages[-16:]:
            if msg.role != "user":
                continue
            covered += 1
            subjects = mentions(msg.content)
            keys.append(
                "order"
                if orders_in(msg.content)
                else subjects[0]
                if len(subjects) == 1
                else "other"
            )
        return json.dumps(
            {"schema": "topics-v1", "user_turns": covered, "recent": keys[-8:]},
            separators=(",", ":"),
        )
