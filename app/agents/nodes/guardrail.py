"""Input guardrail node for injection and scope checks."""

from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.exceptions import GuardrailError
from app.guardrails.boundary import assert_in_scope
from app.guardrails.injection import detect_prompt_injection


async def guardrail_node(state: AgentState) -> dict:
    try:
        original = state.get("original_query") or state["user_query"]
        detect_prompt_injection(original)
        assert_in_scope(original)
    except GuardrailError as exc:
        return {
            "refused": True,
            "strategy": RetrievalStrategy.REFUSE,
            "final_answer": "请求被安全策略拦截。",
            "error": exc.error_code.value,
        }
    return {}
