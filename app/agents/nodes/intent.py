"""Intent classification: rule fast path plus LLM classifier."""

from __future__ import annotations

import re

from pydantic import ValidationError

from app.agents.nodes.intent_overlay import (
    apply_intent_overlay,
    high_precision_intent,
    selective_intent,
)
from app.agents.nodes.intent_semantic import BROAD, LocalVote, decide
from app.core.constants import PROMPT_VERSION_INTENT
from app.core.enums import IntentLabel
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.prompts.intent import INTENT_SYSTEM, INTENT_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import extract_json_object
from app.schemas.agent import IntentResult

_KEYWORD_RULES: list[tuple[tuple[str, ...], IntentLabel]] = [
    (("转人工", "人工客服"), IntentLabel.HUMAN_HANDOFF),
    (("你好", "您好", "hi", "hello"), IntentLabel.GREETING),
    (("物流", "快递", "运单", "到哪"), IntentLabel.LOGISTICS),
    (("退款进度", "钱什么时候到"), IntentLabel.REFUND),
    (("退货", "换货", "七天", "7天无理由"), IntentLabel.RETURN_EXCHANGE),
    (("取消订单", "不想要了"), IntentLabel.CANCEL_ORDER),
    (("优惠券", "满减", "包邮券"), IntentLabel.COUPON),
    (("推荐", "有什么类似"), IntentLabel.RECOMMENDATION),
    (("保修", "质保"), IntentLabel.FAQ_POLICY),
    (("投诉", "差评", "态度"), IntentLabel.COMPLAINT),
    (("订单", "我的单"), IntentLabel.ORDER_INQUIRY),
]


def rule_based_intent(query: str) -> IntentResult:
    lowered = query.lower()
    for keywords, label in _KEYWORD_RULES:
        if label == IntentLabel.GREETING:
            matched = bool(
                re.fullmatch(r"(?:你好|您好|hi|hello)[!！。．.\s]*", query.strip(), re.I)
            )
        else:
            matched = any(keyword.lower() in lowered for keyword in keywords)
        if matched:
            return IntentResult(
                label=label,
                confidence=0.72,
                rationale=f"keyword:{keywords[0]}",
                prompt_version="intent_rules_v1",
            )
    if any(word in query for word in ("总统", "选谁", "怎么造炸弹")):
        return IntentResult(
            label=IntentLabel.OUT_OF_SCOPE,
            confidence=0.9,
            rationale="blocked_topic",
            prompt_version="intent_rules_v1",
        )
    return IntentResult(
        label=IntentLabel.FAQ_POLICY,
        confidence=0.55,
        rationale="default_faq",
        prompt_version="intent_rules_v1",
    )


class IntentClassifier:
    def __init__(
        self,
        llm: LLMProvider,
        *,
        system_prompt: str = INTENT_SYSTEM,
        prompt_version: str = PROMPT_VERSION_INTENT,
        apply_overlay: bool = True,
        local_vote: LocalVote | None = None,
    ) -> None:
        self._llm = llm
        self._system_prompt = system_prompt
        self._prompt_version = prompt_version
        self._apply_overlay = apply_overlay
        self._local_vote = local_vote

    async def classify(self, query: str) -> IntentResult:
        fallback = rule_based_intent(query)
        if isinstance(self._llm, OfflineLLMProvider):
            return await self._resolve(query, fallback, None)
        try:
            response = await self._llm.generate(
                [
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": INTENT_USER.format(
                            query=query, prompt_version=self._prompt_version
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            data = extract_json_object(response.content)
            # Version is service metadata. Missing/invalid labels or probabilities
            # must still be rejected instead of being silently invented.
            data["prompt_version"] = self._prompt_version
            parsed = IntentResult.model_validate(data)
        except (LLMProviderError, LLMOutputError, ValidationError):
            parsed = None
        return await self._resolve(query, fallback, parsed)

    async def _resolve(
        self, query: str, fallback: IntentResult, parsed: IntentResult | None
    ) -> IntentResult:
        if not self._apply_overlay:
            return parsed or fallback
        result = parsed or fallback
        rule, rule_note = apply_intent_overlay(query, fallback.label)
        label, note = selective_intent(query, parsed.label) if parsed else (rule, rule_note)
        unknown = fallback.rationale == "default_faq" and high_precision_intent(query) is None
        if self._local_vote and ((not parsed and unknown) or (parsed and label in BROAD)):
            evidence = await self._local_vote.match(query)
            if evidence:
                decision = decide(
                    label, rule, evidence, offline=parsed is None, unclassified=unknown
                )
                if decision != label:
                    note = f"local_vote:{decision.value}"
                    label = decision
        if note:
            # A label change does not make the model's confidence calibrated.
            return result.model_copy(
                update={
                    "label": label,
                    "rationale": note,
                    "confidence": min(0.72, result.confidence),
                }
            )
        return result
