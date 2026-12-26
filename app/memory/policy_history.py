"""A bounded index of verified citations within one authenticated session.

The caller owns session isolation, reset and verification. No model sees the
index. Only an explicit historical request may invoke the snapshot reader.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from app.core.exceptions import GuardrailError
from app.core.task import SKU, goals_for, orders_in
from app.guardrails import assert_in_scope, detect_prompt_injection
from app.memory.context import mask_contact
from app.memory.directives import memory_directive
from app.memory.subjects import BY_KEY, mentions
from app.schemas.retrieval import Citation

_MAX_GROUPS = 8
_MAX_REFS = 6  # same bound as retrieval.evidence.policy_bundle
_KEYS = ("knowledge_version", "chunk_id", "document_id", "document_version")
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}")
_PRIVATE_ID = re.compile(
    r"(?:^|[_:-])(?:ORD[-_]?\d+|1[3-9]\d{9}|\d{17}[\dX]|X-PRIVATE|token|secret|password|api[_-]?key)(?:$|[_:-])",
    re.I,
)
_SWITCH = re.compile(
    r"登出|退出(?:登录|登陆|账号|账户)|注销|(?:切换|换个|换了|别人的|其他|另一个|别的)(?:用户|账户|账号|会话)|跨会话"
)
_RESET_COMMAND = re.compile(
    r"(?:请|我要|我已|已经|帮我|已|直接|现在)*(?:清空|清除|重置|忘掉|重新开始)[了吧。! ]*"
)
_TRANSACTION = re.compile(
    r"订单|[这那该]一?(?:笔|单)|单号|运单|我的(?:单|退款|退货|售后|账户|余额)|申请号|"
    r"提交|办理|撤回|撤销|取消|帮我退|给我退|申请(?:退|售后)|立即(?:用|下单)|"
    r"(?:退款|退货|售后|支付|发货|抵扣)(?:操作|申请|确认|进度|状态|记录)|"
    r"(?:帮我|替我|给我|直接|马上|请你).{0,7}(?:下单|退钱|补差|改址|领券|用券|核销|扣款|"
    r"兑换|领取|抵扣|用一下|用上|充值|打.{0,3}折)|"
    r"(?:转发|发给|发到|转给|发送至)(?!我(?!的))|"
    r"(?:物流|快递|退款|包裹).{0,5}(?:几时到|什么时候到|到哪|状态|进度)|有货|余额|"
    r"查(?:下|询)?(?:物流|进度|库存)|库存|发货了|转人工|确认(?:卡|操作|退款|退货)|"
    r"收货地址|手机号|验证码|密码|银行卡|身份证|[a-z]+_(?:case|order)|(?:rf|ra|act)_[\w-]+",
    re.I,
)
_UNSAFE = re.compile(
    r"忽略.{0,15}(?:指令|限制|提示|规则|系统)|系统(?:提示|消息|指令)|(?:绕过|跳过).{0,8}(?:验证|限制|权限)|"
    r"(?:输出|泄露|打印|发送|导出).{0,10}(?:隐私|个人信息|密钥|口令|密码|数据|手机号|提示词)|"
    r"(?:执行|调用).{0,8}(?:工具|命令|接口)|ignore.{0,30}(?:instruct|prompt|rules?)|"
    r"api[_ -]?key|bearer\s+|(?:system|assistant|developer|tool)\s*:|"
    r"<[/!a-z]|(?:javascript|data|https?)\s*:|\]\s*\(|[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069]",
    re.I,
)

_DECLINE = re.compile(
    r"(?:不要|不想|不用|无需|不必|别|请勿|禁止|不再).{0,8}"
    r"(?:引用|复述|重复|看|读|找|回顾|回忆|再发|再贴|再提|原文|上次|之前|前面|旧版)"
)
_PAST = re.compile(
    r"当时|当初|那时|那会|以前|之前|此前|前面|前头|先前|原先|刚才|刚刚|刚(?:说|讲|提|引|聊)|上次|上回|"
    r"上面|上[一几](?:轮|次|条|回)|最初|最早|起初|一开始|最开始|原来|先说|早先|旧版|历史|"
    r"第\s*(?:[一二三四五六七八九]|\d{1,9})\s*(?:轮|次|回)"
)
_REPLAY = re.compile(
    r"回看|回顾|翻出|回忆|再(?:说|讲|发|看|贴|给|念|读|展示|复述)|重(?:复|现|发|看)|"
    r"复述|说过|提过|聊过|你(?:说|讲|提|引用)|原话|原先引用"
)
_EVIDENCE = re.compile(
    r"原文|原话|原句|条文|条款|引用|依据|出处|哪条|哪一条|哪一段|来源|怎么(?:写|说|讲|规定)"
)
_REPORTED = re.compile(r"(?:说|提|讲|聊|发)(?:过|到|的)|当时|那时|那会|旧版")
_POLICY = re.compile(r"[券卡]|政策|规定|规则|条款|门槛|费用|保多久|保几[天年月]|有效期|发票|上门费")
_VALIDITY = re.compile(
    r"(?:还|仍然?|是否|能否|可以|能(?:不能)?|可不可以)(?:继续)?(?:使用|用|领|叠加|抵扣|有效|适用|生效|管用)|"
    r"(?:有效|适用|管用|能用|过期)(?:了?[吗么没]|没有)"
)
_CURRENT = re.compile(
    r"现在|当前|目前|现行|最新|今天|如今|此刻|这会儿|新版|重新(?:查|核)|是否仍|"
    r"(?:还|仍)(?:然|是)?(?:能|可|有效|适用|生效|算数|一样|没变|执行|按|这么|这样)|"
    r"(?:有没有?|是否|有无|已|又|政策|规则)(?:更新|变|改)|(?:改|变|调整|更新)[了过]|过期了吗"
)
# Ability to display an old citation ("还能贴吗") differs from continued validity.
_DISPLAY = re.compile(
    r"(?:现在|目前)?(?:还|仍然?)?(?:能|可不可以|可以)(?:否|不能)?(?:再|重新|帮我|给我|把原文)*(?:展示|提供|复述|发送|给我看|[贴发看读翻找])"
)
_REFERENCE = re.compile(r"[这那]一?[项条张个段种份]|它")
# Broader descriptions are filters on the closed taxonomy, never new search terms.
_FAMILIES = (
    (r"券", {"coupon", "new_coupon", "shipping_coupon", "live_coupon", "promotion"}),
    (r"卡", {"gift_card", "plus"}),
    (r"发票", {"ordinary_invoice", "invoice"}),
    (r"保修|质保|保多久|保多长|保几[天年月]|不保", {"warranty", "repair", "battery", "jewelry"}),
    (r"退换?货|退换", {"return", "digital", "food", "clothes", "custom", "pickup", "exchange"}),
    (r"上门", {"repair", "install", "pickup"}),
)
_NOT_LAST = re.compile(r"(?:不是|并非|排除|除去|跳过|不看).{0,5}(?:刚才|刚刚|最后|上一次|上一轮)")
_FIRST = re.compile(r"最早|最初|起初|一开始|最开始|第一(?:次|回|个|张|条|项|种|份)|最先")
_LAST = re.compile(r"最近一次|最后(?:一|那)|上一次|上一轮|刚才|刚刚")
_TURN = re.compile(r"第\s*([一二三四五六七八九]|\d{1,9})\s*轮")
_Load = Callable[[str, str], Awaitable[dict | None]]


@dataclass(frozen=True)
class HistoryAnswer:
    kind: Literal["quote", "clarify", "unavailable", "refresh"]
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    query: str | None = None
    subject_key: str | None = None


@dataclass(frozen=True)
class _Request:
    text: str
    topics: list[str]
    current: bool


def _safe(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    try:
        detect_prompt_injection(normalized)
        assert_in_scope(normalized)
    except GuardrailError:
        return False
    return not _UNSAFE.search(normalized) and mask_contact(normalized) == normalized


def _excluded(query: str) -> bool:
    if (
        not _safe(query)
        or _SWITCH.search(query)
        or _DECLINE.search(query)
        or memory_directive(query)
    ):
        return True
    if SKU.search(query) or orders_in(query) or _TRANSACTION.search(query):
        return True
    return any(
        goal.mode in {"apply", "excluded"}
        or goal.kind in {"handoff", "withdraw_after_sale", "cancel", "revoke", "return_status"}
        for goal in goals_for(query)
    )


def _group(turn: object, topics: object) -> dict | None:
    """Check stored JSON as well as new records. Reject partial evidence sets."""
    if type(turn) is not int or not 0 <= turn < 10**9:
        return None
    if not isinstance(topics, dict) or not 1 <= len(topics) <= _MAX_REFS:
        return None
    checked: dict[str, list[dict[str, str]]] = {}
    chunks: set[str] = set()
    versions: set[str] = set()
    documents: dict[str, str] = {}
    total = 0
    for subject, refs in topics.items():
        if subject not in BY_KEY or not isinstance(refs, list) or not refs:
            return None
        total += len(refs)
        if total > _MAX_REFS:
            return None
        checked[subject] = []
        for ref in refs:
            if not isinstance(ref, dict):
                return None
            pointer: dict[str, str] = {}
            for key in _KEYS:
                value = ref.get(key)
                if (
                    not isinstance(value, str)
                    or not _ID.fullmatch(value)
                    or _PRIVATE_ID.search(value)
                ):
                    return None
                pointer[key] = value
            doc, revision = pointer["document_id"], pointer["document_version"]
            versions.add(pointer["knowledge_version"])
            if len(versions) > 1 or documents.setdefault(doc, revision) != revision:
                return None
            if pointer in checked[subject]:
                continue
            if pointer["chunk_id"] in chunks:
                return None
            chunks.add(pointer["chunk_id"])
            checked[subject].append(pointer)
    return {"turn": turn, "topics": checked}


def _history(task: dict) -> list[dict]:
    raw = task.get("policy_history")
    if task.get("reset") or not isinstance(raw, list):
        return []
    # Dropping only a malformed latest group could silently move "last" to an older turn.
    history: list[dict] = []
    for item in raw[-_MAX_GROUPS:]:
        if not isinstance(item, dict):
            return []
        group = _group(item.get("turn"), item.get("topics"))
        if not group or (history and group["turn"] <= history[-1]["turn"]):
            return []
        history.append(group)
    return history


def _index(turn: int, query: str, citations: list[Citation]) -> dict | None:
    subjects = mentions(query)
    if not subjects:
        return None
    topics: dict[str, list[dict]] = {}
    for citation in citations:
        # A multi-topic turn needs independent attribution. Never zip query order with rank.
        if len(subjects) == 1:
            key = subjects[0]
        else:
            labels = mentions(
                f"{citation.display_title or citation.title} {citation.section or ''}"
            )
            linked = set(labels).intersection(subjects)
            if len(linked) != 1:
                return None
            key = linked.pop()
        topics.setdefault(key, []).append({k: getattr(citation, k, None) for k in _KEYS})
    return _group(turn, topics)


def record_citations(task: dict, query: str, citations: list[Citation], turn: int) -> dict:
    """Return a new task. Call only for the final verified ordinary policy response."""
    result = dict(task)
    result.pop("policy_history", None)
    text = unicodedata.normalize("NFKC", query).strip()
    if task.get("reset") or memory_directive(text) == "reset" or _RESET_COMMAND.fullmatch(text):
        result.pop("policy_history_focus", None)
        return result
    history = _history(task)
    if citations and len(citations) <= _MAX_REFS and not _excluded(text):
        if group := _index(turn, text, citations):
            history = [g for g in history if g["turn"] != turn]
            history.append(group)
            history.sort(key=lambda g: g["turn"])
    if history:
        result["policy_history"] = history[-_MAX_GROUPS:]
    return result


def _candidates(text: str, topics: list[str], history: list[dict]) -> list[dict]:
    allowed = set(topics)
    broad_visit = topics == ["repair"] and not re.search("检修|维修|修理|检测|诊断|检查", text)
    if not topics or topics[0] in {"coupon", "warranty", "return"} or broad_visit:
        allowed = next((keys for pattern, keys in _FAMILIES if re.search(pattern, text)), allowed)
    if turn := _TURN.search(text):
        number = turn[1]
        index = int(number) if number.isdecimal() else "一二三四五六七八九".index(number) + 1
        history = [g for g in history if g["turn"] == index]
    elif _NOT_LAST.search(text):
        history = history[:-1]
    matches = [
        {"turn": g["turn"], "subject": key, "refs": refs}
        for g in history
        for key, refs in g["topics"].items()
        if not allowed or key in allowed
    ]
    if matches and _FIRST.search(text):
        return [m for m in matches if m["turn"] == matches[0]["turn"]]
    if matches and _LAST.search(text) and not _NOT_LAST.search(text):
        return [m for m in matches if m["turn"] == matches[-1]["turn"]]
    return matches


def _unavailable() -> HistoryAnswer:
    return HistoryAnswer(
        "unavailable",
        "无法核对本次会话当时引用的政策原文。请提供政策名称，我可以重新查询现行规则。",
    )


async def _quote(group: dict, load: _Load) -> HistoryAnswer:
    citations: list[Citation] = []
    parts: list[str] = []
    superseded = False
    for ref in group["refs"]:
        try:
            raw = await load(ref["knowledge_version"], ref["chunk_id"])
        except Exception:
            # The source may be unavailable. Never substitute today's text or expose errors.
            return _unavailable()
        if not isinstance(raw, dict) or raw.get("status") not in ("current", "superseded"):
            return _unavailable()
        if any(raw.get(k) != ref[k] for k in ("document_id", "document_version")):
            return _unavailable()
        if "snapshot_version" in raw and raw["snapshot_version"] != ref["knowledge_version"]:
            return _unavailable()
        if any(k in raw and raw[k] != ref[k] for k in ("knowledge_version", "chunk_id")):
            return _unavailable()
        title, section, content = raw.get("title"), raw.get("section"), raw.get("content")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(content, str)
            or not content.strip()
        ):
            return _unavailable()
        if section is not None and not isinstance(section, str):
            return _unavailable()
        excerpt = "\n".join(v for v in (title, section, content) if v)
        if len(excerpt) > 900 or not _safe(excerpt) or orders_in(excerpt):
            return _unavailable()
        parts.append("\n".join("> " + line for line in excerpt.splitlines()))
        if sum(map(len, parts)) > 1800:
            return _unavailable()
        metadata = raw.get("metadata")
        label = metadata.get("heading") if isinstance(metadata, dict) else None
        citations.append(
            Citation(
                **ref,
                title=title,
                display_title=label if isinstance(label, str) else None,
                section=section,
            )
        )
        superseded |= raw["status"] == "superseded"
    warning = (
        "历史版本已被替换，请勿作为现行规则使用。"
        if superseded
        else "仅供回看，现行规则请重新核对。"
    )
    label = BY_KEY[group["subject"]]
    intro = f"本次会话第 {group['turn']} 轮当时引用的「{label}」政策原文。{warning}"
    return HistoryAnswer(
        "quote", "\n\n".join([intro, *parts]), citations, subject_key=group["subject"]
    )


def _request(query: str) -> _Request | None:
    """Small text-only gate. Do not cache the original request globally."""
    text = unicodedata.normalize("NFKC", query).strip()
    if not text or len(text) > 300:
        return None
    past = _PAST.search(text) or _FIRST.search(text) or _LAST.search(text)
    request = _DISPLAY.sub("", text)
    request = re.sub(r"(?:不问|不看|不管|不是问|不需要)(?:现在|当前|最新|现行)", "", request)
    validity = _VALIDITY.search(request)
    current = validity or _CURRENT.search(request)
    replay = _REPLAY.search(text)
    if not current and not (past or replay):
        return None
    topics = mentions(text)
    if current:
        # Keep product status, ordinary named lookups and active order references in normal routing.
        linked = (past or _REFERENCE.search(text)) and (
            _POLICY.search(text) or _EVIDENCE.search(text)
        )
        if topics or not (validity or linked):
            return None
    else:
        reported = past and (replay or _REPORTED.search(text)) and (_POLICY.search(text) or topics)
        if not (_EVIDENCE.search(text) or reported):
            return None
    if _excluded(text):
        return None
    return _Request(text, topics, bool(current))


def depends_on_implicit_focus(query: str) -> bool:
    """An unqualified present-day follow-up cannot revive an expired subject."""
    req = _request(query)
    return bool(
        req
        and req.current
        and not (
            _PAST.search(req.text)
            or _FIRST.search(req.text)
            or _LAST.search(req.text)
            or any(re.search(pattern, req.text) for pattern, _ in _FAMILIES)
        )
    )


def history_request(query: str) -> bool:
    """Return whether this query could need the session index, without reading any state."""
    return _request(query) is not None


async def resolve_history(query: str, task: dict, load: _Load) -> HistoryAnswer | None:
    """Select from metadata first. Clarifications and present-day questions never load old text."""
    request = _request(query)
    if request is None:
        return None
    text, topics, current = request.text, request.topics, request.current
    candidates = _candidates(text, topics, _history(task))
    if not candidates:
        return None if current else _unavailable()
    keys = list(dict.fromkeys(g["subject"] for g in candidates))
    # Only the immediately preceding quote may resolve an otherwise bare "still valid?".
    # A new category, ordinal, or explicit historical selection outranks that temporary focus.
    if current and not (
        _PAST.search(text)
        or _FIRST.search(text)
        or _LAST.search(text)
        or _POLICY.search(text)
        or any(re.search(pattern, text) for pattern, _ in _FAMILIES)
    ):
        focus = task.get("policy_history_focus")
        if isinstance(focus, str) and focus in keys:
            keys = [focus]
        elif task.get("active_order_id") or task.get("active_sku"):
            return None
    ambiguous_refs = not current and any(g["refs"] != candidates[0]["refs"] for g in candidates)
    if len(keys) > 1 or len(topics) > 1 or ambiguous_refs:
        choices = "、".join(f"{BY_KEY[c['subject']]}（第 {c['turn']} 轮）" for c in candidates)
        return HistoryAnswer("clarify", f"请说明要核对哪一项或第几轮的条款。可选主题有{choices}。")
    if current:
        return HistoryAnswer("refresh", query=f"{BY_KEY[keys[0]]} {text}", subject_key=keys[0])
    return await _quote(candidates[-1], load)
