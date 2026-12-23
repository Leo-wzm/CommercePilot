"""LLM-backed conversation summarisation."""

from app.core.exceptions import LLMOutputError, LLMProviderError
from app.prompts.summary import SUMMARY_SYSTEM, SUMMARY_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import extract_json_object
from app.schemas.chat import ChatMessage


class ConversationSummarizer:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def summarize(self, messages: list[ChatMessage], *, previous_summary: str = "") -> str:
        history = "\n".join(f"{m.role}: {m.content}" for m in messages[-16:])
        fallback = (
            previous_summary + "\n" + "\n".join(f"{m.role}: {m.content[:120]}" for m in messages)
        )[-1800:]
        if isinstance(self._llm, OfflineLLMProvider):
            return fallback
        try:
            response = await self._llm.generate(
                [
                    {"role": "system", "content": SUMMARY_SYSTEM},
                    {
                        "role": "user",
                        "content": SUMMARY_USER.format(
                            history="已有摘要：" + previous_summary + "\n新增历史：\n" + history
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            payload = extract_json_object(response.content)
            summary = str(payload.get("summary") or "")[:1800]
            if not summary:
                raise LLMOutputError("summary is empty")
            return summary
        except (LLMProviderError, LLMOutputError) as exc:
            raise LLMOutputError("summary unavailable; coverage must not advance") from exc
