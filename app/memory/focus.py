"""Session-local reference resolution. The database owns order and case facts."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.core.statement import item_count_question
from app.core.task import (
    AFTER_SALE_QUESTION,
    ORDER_REF,
    REDUCE_SCOPE,
    SKU,
    STOP_ACTION,
    goals_for,
    orders_in,
    resolve_task,
    uncertain_order,
    unresolved_reference,
)
from app.core.time import utcnow
from app.memory.constraints import prior_reference
from app.memory.directives import account_transition, memory_directive
from app.memory.recall import RecallMode, explicit_lookup, single_case_matches, suggest_cases
from app.memory.subjects import policy_memory
from app.repositories.models import CaseRow, OrderRow, PendingActionRow, ProductRow
from app.services.catalogue import select_request, shown_sku
from app.services.eligibility import current_product_change

SWITCH = re.compile(
    r"(?:另[一外]?[笔个张]?单|另(?:一|外一?)?[笔个张]?订单|换(?:一|个|一笔|到|另一|个新)?(?:个|笔|张)?(?:订单|单)|"
    r"另[一外]?笔(?=.{0,8}(?:啥|状态|进度|发货|支付|查|怎么样|付|快递))|不是[这那]个单|换(?:一|另[一外]?)笔|别的订单|其他订单|不是.{0,5}(?:这单|那单|刚才的订单)|(?:跟|和).{0,6}(?:那单|这单|订单).{0,3}(?:没关系|无关))"
)
RESUME = re.compile(
    r"接着|继续|之前|前面|刚才|先前|回到|上次|上一[笔个单]|原来|没办完|续办|接续|接上|往下|下一步|恢复原"
)
REQUEST = re.compile(
    r"提交|(?:继续|接着|接续|接上).{0,14}(?:办|处理|申请|走|退货)|续办|申请退货|帮我退货|往下办|走下一步|退货(?:申请)?.{0,7}继续(?:吧|[，,。！!]|$)"
)
NEGATED = re.compile(
    r"不要|不用|先不|不想|别|撤回|取消|暂不|停止|不办|算了|不提交|不申请|拒绝|否认|不了|放弃"
)
PRODUCT_READ = re.compile(
    r"库存|价格|价钱|单价|售价|多少钱|多少元|多少[件个]|多少(?:现)?货|几件|有货|还剩几|余货|有现货|还有吗|剩余|卖完|现价|卖多少"
)
SKU_ONLY = re.compile(r"(?i)^(?:查(?:询|一下)?|看下|看看)?\s*SKU-[A-Z0-9_-]+[。！？?]?$")
PRODUCT_HINT = re.compile(
    r"耳机|杯子|马克杯|T恤|短袖|衣服|定制杯|手表|鞋子|手机|平板|电脑|冰箱", re.I
)
REF = ORDER_REF
CANCEL_PENDING = re.compile(
    r"(?:先|暂时|暂|还是)?(?:别|不(?:用|要|必|再|想)?)(?:再|帮我|给我|替我)?(?:办|操作|提交|处理|执行|确认|退了|退啦)"
    r"|^(?:那|就|先|还是)?算了[。！!，, ]*$|(?:撤销|撤回)(?:刚才的|这个)?(?:操作|确认|卡片)"
)
FRESH_TASK = {"source": "none", "goals": []}


def live_focus(previous: dict[str, Any], settings: Settings, now: float) -> dict[str, Any]:
    stamp = previous.get("focus_time")
    if not isinstance(stamp, int | float) or not 0 <= now - stamp < settings.focus_ttl_seconds:
        return {}
    if previous.get("idle_turns", 0) > settings.focus_idle_turns:
        return {}
    return previous


def record_focus(task: dict, previous: dict, revision: int, now: float) -> None:
    if not (
        task.get("active_order_id")
        or task.get("active_sku")
        or task.get("shown_skus")
        or task.get("order_candidates")
    ):
        return
    if task.get("source") in {"explicit", "case", "sku_explicit", "catalog"}:
        task.update(focus_turn=revision, focus_time=now, idle_turns=0)
    else:
        task.update(
            focus_turn=previous.get("focus_turn", revision),
            focus_time=previous.get("focus_time", now),
            idle_turns=previous.get("idle_turns", 0) + 1 if task.get("source") == "none" else 0,
        )


def pause_focus(previous: dict, settings: Settings) -> dict:
    """A public lookup ages current references. It cannot pick an order or revive a case."""
    prior = live_focus(previous, settings, utcnow().timestamp())
    task: dict[str, Any] = {
        k: prior[k]
        for k in (
            "active_order_id",
            "active_sku",
            "shown_skus",
            "order_candidates",
            "case_id",
            "case_version",
            "case_line",
            "verified",
            "missing",
            "stage",
            "focus_time",
            "focus_turn",
            "refund_scope_required",
            "recall_after",
        )
        if k in prior
    }
    task.update(source="none", goals=[])
    if prior:
        task["idle_turns"] = prior.get("idle_turns", 0) + 1
    if previous.get("subject"):
        slot = previous["subject"]
        task["subject"] = {**slot, "idle": slot.get("idle", 0) + 1}
    return task


def wants_case(query: str) -> bool:
    return bool(
        re.search("退货|售后", query)
        and RESUME.search(query)
        and REQUEST.search(query)
        and not NEGATED.search(query)
        and not re.search(
            "如何|怎么|是否|可以|能否|[?？吗]|几天|要多久|进度|状态|如果|条件|规则|政策|假如|要是|的话",
            query,
        )
        and not any(
            g.kind in {"handoff", "cancel", "refund", "refund_status", "logistics"}
            or g.mode == "excluded"
            for g in goals_for(query)
        )
    )


async def restore_case(
    db: AsyncSession,
    uid: str,
    sid: str,
    query: str,
    ids: list[str],
    *,
    after: datetime | None = None,
    mode: RecallMode = "assignment",
    current_order: str | None = None,
) -> tuple[dict, str, str | None]:
    # Do not use the most recent order as a tiebreaker. All writes still require a fresh card.
    candidates = select(CaseRow).where(
        CaseRow.user_id == uid,
        CaseRow.session_id == sid,
        CaseRow.stage == "needs_information",
        CaseRow.goal == "return",
        CaseRow.order_id.is_not(None),
    )
    if ids:
        candidates = candidates.where(CaseRow.order_id == ids[0])
    elif after is not None:
        candidates = candidates.where(CaseRow.created_at > after)
    cases = list(await db.scalars(candidates.limit(2)))
    if len(cases) > 1 and not ids:
        hint = await suggest_cases(db, uid, sid, query, after=after, mode=mode)
        if hint:
            return dict(FRESH_TASK), query, hint
    if len(cases) != 1:
        return dict(FRESH_TASK), query, "请核对要继续办理的退货订单号，或在原服务单中查看进度。"
    case = cases[0]
    if not ids and current_order and current_order != case.order_id and not prior_reference(query):
        return (
            {**FRESH_TASK, "require_return_target": True},
            query,
            "当前查看的订单与待补充的退货订单不同，请说明要继续的退货订单号。",
        )
    if mode == "assignment" and not await single_case_matches(db, query, case):
        return dict(FRESH_TASK), query, "暂时无法核对这笔退货，请提供对应的完整订单号和要退的商品。"
    task = {
        "source": "case",
        "active_order_id": case.order_id,
        "case_id": case.case_id,
        "case_version": case.version,
        "stage": case.stage,
        "goals": [{"kind": "resume", "mode": "apply", "when": "always"}],
    }
    return task, query, None


async def resolve_product(
    db: AsyncSession, query: str, previous: dict, skus: list[str]
) -> tuple[dict, str, str | None]:
    # A unique product name/tag can establish focus. Never guess between two products.
    source = "sku_explicit"
    if not skus:
        names = set(m.group() for m in PRODUCT_HINT.finditer(query))
        if names:
            source = "catalog"
            from sqlalchemy import or_

            candidates = await db.scalars(
                select(ProductRow)
                .where(
                    or_(
                        *(
                            col.contains(term, autoescape=True)
                            for col in (ProductRow.name, ProductRow.tags)
                            for term in names
                        )
                    )
                )
                .limit(2)
            )
            if len(names) == 1:
                skus = [p.sku for p in candidates]
        elif previous.get("active_sku"):
            source = "sku_reference"
            skus = [previous["active_sku"]]
    if len(skus) != 1:
        return dict(FRESH_TASK), query, "你想查询哪件商品？请提供一个商品编号（SKU）。"
    return (
        {
            "active_sku": skus[0],
            "source": source,
            "goals": [{"kind": "product", "mode": "read", "when": "always"}],
        },
        query,
        None,
    )


# One short-lived typed slot for an explicit whole-order request. The next
# message must be *only* an ID with optional neutral filler. Never retain
# arbitrary messages, conditional instructions, amounts, line choices or PII.
_DRAFT = re.compile(
    r"^(?>(?:你好|您好|劳驾|我需要|我想|我要|麻烦您|麻烦|请|帮忙|帮我|给我|替我|为我|办理|提交|申请|发起|"
    r"我有|有|要|一张|一份|确认卡|谢谢(?:你|您)?(?:啦|了)?|"
    r"整单|全额|整笔|这笔|这个|这单|一单|一个|一笔|把|的|订单|来|取消|退款|[!！。 ，,])){1,32}$"
)
_SUPPLY = re.compile(
    r"^(?:找到了|查到了|麻烦了|谢谢|好的|是的|就是|哦|嗯)?[\s，,。]*(?:我的|这笔|这个)?"
    r"(?:订单号码?|单号|订单编号|订单|号码|编号)?(?:为|是|如下|就是)?[\s：:#]*"
    r"(?P<oid>ORD[-_]?\d{3,28}|\d{10,32})[\s，,。!！]*"
    r"(?:谢谢(?:你|您)?(?:啦|了)?|(?:请|麻烦)(?:给我)?(?:出|发|生成)(?:一)?(?:张|份)?确认卡)?[。!！\s]*$",
    re.I,
)


def missing_order_slot(text: str, goal: str, revision: int) -> dict[str, Any] | None:
    """Eligible for a proposal only when the entire request has a known scope."""
    if goal not in {"cancel", "refund"} or not _DRAFT.fullmatch(text.strip()):
        return None
    if {g.kind for g in goals_for(text) if g.mode == "apply"} != {goal}:
        return None
    if goal == "refund" and not re.search("整单|全额|整笔", text):
        # A missing scope can request clarification, never a whole-order card.
        goal = "refund_scope"
    return {"operation": goal, "revision": revision, "at": utcnow().timestamp()}


def supplied_order(previous: dict, query: str, revision: int, now: float, ttl: int) -> str | None:
    slot = previous.get("awaiting_order")
    match = _SUPPLY.fullmatch(query.strip())
    if not match or not isinstance(slot, dict) or slot.get("revision") != revision - 1:
        return None
    stamp = slot.get("at")
    if not isinstance(stamp, int | float) or not 0 <= now - stamp < min(ttl, 180):
        return None
    kind = slot.get("operation")
    if kind in ("cancel", "refund", "refund_scope") and orders_in(query) == [match["oid"].upper()]:
        return str(kind)
    return None


async def focus_for_turn(
    db: AsyncSession,
    *,
    sid: str,
    uid: str,
    query: str,
    previous: dict,
    revision: int,
    settings: Settings,
) -> tuple[dict, str, str | None]:
    now = utcnow().timestamp()
    prior = live_focus(previous, settings, now)
    ids = orders_in(query)
    skus = list(dict.fromkeys(s.upper() for s in SKU.findall(query)))
    goals = goals_for(query)
    fresh = dict(FRESH_TASK)
    directive = memory_directive(query)
    if directive == "reset":
        note = (
            "本次会话已停止沿用旧订单和商品，旧确认卡已失效。聊天记录和已提交的申请仍保留。"
            "请在客户端完成账号操作，登录后重新提供完整订单号。"
            if account_transition(query)
            else "已清除本次会话的指代信息，旧的待确认操作已失效。聊天记录、订单和已提交的售后仍保留。再次办理请提供完整订单号。"
        )
        return {**fresh, "reset": True, "recall_after": now}, query, note
    product_change = bool(
        prior.get("case_id")
        and prior.get("stage") == "needs_information"
        and current_product_change(query)
    )
    if directive == "attribute" and not product_change:
        return (
            pause_focus(previous, settings),
            query,
            "本轮不沿用这项信息，不会修改订单。如需更改已保存的信息，请到相应设置中核对。",
        )
    if directive in {"explain", "keep"}:
        note = (
            "本轮没有重置会话。清除会话指代会停止自动沿用之前的订单，未提交的确认卡会失效。"
            "聊天记录、订单及已提交的申请会保留。"
            if directive == "explain"
            else "好的，本轮不会重置会话。办理时仍需要核对订单。"
        )
        return pause_focus(previous, settings), query, note
    if directive == "missing":
        return (
            pause_focus(previous, settings),
            query,
            "请从原订单详情核对完整订单号，再告诉我需要办理的事项。",
        )
    if (
        not ids
        and item_count_question(query)
        and re.search("不记得|不清楚|不知道|每个订单|哪些订单", query)
    ):
        return fresh, query, "请提供要统计的完整订单号，暂不合并不同订单。"
    if uncertain_order(query) or unresolved_reference(query):
        return fresh, query, "请核对并提供本次要处理的完整订单号。"
    stamp = previous.get("recall_after")
    cutoff = (
        datetime.fromtimestamp(stamp, UTC)
        if isinstance(stamp, int | float) and 0 < stamp <= now
        else None
    )
    if stamp and cutoff is None and not ids and (explicit_lookup(query) or wants_case(query)):
        return fresh, query, "请核对并提供本次要处理的完整订单号。"
    if not ids and SWITCH.search(query) and not any(g.kind == "handoff" for g in goals):
        return fresh, query, "请提供另一笔订单的订单号，避免继续使用之前的订单。"
    if (
        len(ids) <= 1
        and (
            CANCEL_PENDING.search(query)
            or STOP_ACTION.search(query)
            or (REDUCE_SCOPE.search(query) and not item_count_question(query))
        )
        and not any(
            g.mode in {"apply", "excluded"} or g.kind in {"handoff", "withdraw_after_sale"}
            for g in goals
        )
        and not AFTER_SALE_QUESTION.search(query)
        and (not ids or ids[0] == previous.get("active_order_id"))
    ):
        active = await db.scalar(
            select(PendingActionRow.action_id)
            .where(
                PendingActionRow.session_id == sid,
                PendingActionRow.user_id == uid,
                PendingActionRow.status == "pending",
            )
            .limit(1)
        )
        if active:
            return (
                {**fresh, "retract": True, "changed_scope": bool(REDUCE_SCOPE.search(query))},
                query,
                None,
            )
    # Generic payment windows are policy questions. A personal progress
    # check, a reference or an application always takes precedence.
    if (
        product_change
        and prior.get("active_order_id")
        and prior.get("verified")
        and (not ids or ids == [prior["active_order_id"]])
        and not any(
            g.mode in {"apply", "excluded"} or g.kind not in {"order", "return"} for g in goals
        )
        and not re.search(
            "另一单|换一单|政策|规则|继续办理|别办|不退了|申请退货|我要退|帮我退", query
        )
        and ("提交" not in query or re.search("不是要|不是让|不提交|不要提交|别提交", query))
    ):
        # Repeating the same order or naming an SKU does not authorize a return.
        # process() verifies ownership and the exact line before any amendment.
        return {**prior, "source": "reference", "review_fact": True, "goals": []}, query, None
    timeline = (
        not ids
        and not skus
        and not re.search(
            "这单|刚才|我[的这已上有]|本单|帮|申请|单号|进度|状态|哪一笔|刚|还没|还未|查|订单|是否到账",
            query,
        )
        and bool(
            re.search("银行卡|储蓄卡|信用卡|支付宝|微信|通常|一般|规则|时效", query)
            and re.search(
                "退款.{0,18}(?:几天|工作日|多久|多长时间|时效).{0,4}(?:到账|退回)|退款.{0,10}到账.{0,8}(?:时间|时效)",
                query,
            )
        )
        and all(
            g.kind == "refund_status" or g.kind == "refund" and g.mode == "consult" for g in goals
        )
    )
    if timeline:
        return (
            {
                **fresh,
                "policy_only": True,
                "subject": {"key": "refund", "at": now, "turn": revision, "idle": 0},
                "subject_use": "explicit",
            },
            query,
            None,
        )
    if settings.direct_catalog_workflow and not ids and not goals and select_request(query):
        return (
            {
                "source": "none",
                "goals": [{"kind": "recommendation", "mode": "read", "when": "always"}],
            },
            query,
            None,
        )
    slots, topic_query, ask = policy_memory(
        query, goals, previous, now=now, revision=revision, settings=settings
    )
    if ask and not prior.get("active_sku") and not prior.get("active_order_id"):
        return {**fresh, **slots}, query, ask
    if slots.get("subject_reset") and ask:
        return {**fresh, **slots}, query, ask
    if (
        slots.get("subject_use") == "explicit"
        and not ids
        and not skus
        and (
            slots["subject"]["key"]
            in {
                "gift_wrap",
                "size",
                "privacy",
                "payment",
                "install",
                "repair",
                "split",
                "operator",
                "complaint",
                "delivery",
                "remote",
                "pickup",
                "cod",
                "new_coupon",
                "shipping_coupon",
            }
            and not any(g.mode in {"apply", "excluded"} or g.kind == "handoff" for g in goals)
        )
        and not (prior.get("active_order_id") and REF.search(query))
    ):
        if slots["subject"]["key"] in {
            "size",
            "privacy",
            "delivery",
            "complaint",
            "remote",
            "operator",
            "pickup",
            "cod",
            "new_coupon",
            "shipping_coupon",
        }:
            slots["policy_only"] = True
        return {**fresh, **slots}, topic_query, None
    if slots.get("subject_use") == "followup":
        # A policy continuation can never become a write or select an order.
        return {**fresh, **slots}, topic_query, None
    if (
        len(ids) <= 1
        and not skus
        and wants_case(query)
        and not (not ids and re.search(r"(?i)ORD[-_]?\d+", query))
    ):
        # Repeating a continuation supplies no new evidence. Do not use a
        # missing/expired focus as permission to select a different order.
        if not ids and previous.get("require_return_target"):
            return fresh, query, "请说明要继续的退货订单号，或在原服务单中选择继续办理。"
        task, resolved, clarify = await restore_case(
            db,
            uid,
            sid,
            query,
            ids,
            after=cutoff,
            mode=settings.recall_mode,
            current_order=prior.get("active_order_id"),
        )
        # A lookup of the same active case must not silently accept a changed
        # version or line after a failed correction. Recheck both under lock.
        if (
            task.get("case_id")
            and task["case_id"] == prior.get("case_id")
            and task.get("active_order_id") == prior.get("active_order_id")
        ):
            task.update(
                {
                    key: prior[key]
                    for key in ("case_line", "case_version", "missing")
                    if key in prior
                }
            )
    elif not ids and not skus and explicit_lookup(query):
        hint = await suggest_cases(db, uid, sid, query, after=cutoff, mode=settings.recall_mode)
        return fresh, query, hint or "请提供要继续办理的订单号，或在原服务单中查看进度。"
    elif (
        not ids
        and not goals
        and not slots.get("subject")
        and not re.search(
            "多长时间|规则|收取|收费|期限|赔付|预约|退订|多久|保费|保修|质保|怎么|多少钱能|费率|政策|满多少|售后",
            query,
        )
        and not re.search(
            "推荐|政策|保修|保价|价保|差价|优惠券|会员|积分|运费|折扣|满减|充值|活动|发票|到货通知",
            query,
        )
        and (PRODUCT_READ.search(query) or SKU_ONLY.fullmatch(query))
    ):
        shown = shown_sku(query, prior) if settings.direct_catalog_workflow else None
        if shown is not None:
            if not shown or (skus and skus != shown):
                return fresh, query, "请提供要查询的商品编号（SKU），暂时无法确定你指的是哪一款。"
            if not skus and PRODUCT_HINT.search(query):
                return fresh, query, "请直接提供商品编号（SKU），避免查错商品。"
            task, resolved, clarify = await resolve_product(db, query, prior, shown)
            task["source"] = "sku_reference"
        else:
            task, resolved, clarify = await resolve_product(db, query, prior, skus)
    else:
        if skus and not ids and not REF.search(query):
            prior = {}
        task, resolved, clarify = resolve_task(query, prior)
        if skus and not ids and len(skus) == 1 and not goals:
            task["source"] = "sku_explicit"
        if (
            not ids
            and not task.get("active_order_id")
            and REF.search(query)
            and not clarify
            and not any(g.kind == "handoff" for g in goals)
        ):
            clarify = "请提供要处理的订单号。"
    if task.get("active_order_id") and task["source"] != "none":
        order = await db.get(OrderRow, task["active_order_id"])
        if not order or order.user_id != uid:
            return fresh, query, "订单不可用，请核对订单号。"
        task["verified"] = True
        supplied = supplied_order(previous, query, revision, now, settings.focus_ttl_seconds)
        if supplied and task["source"] == "explicit" and not clarify and not skus:
            if supplied == "refund_scope":
                task["refund_scope_required"] = True
                task["goals"] = []
                clarify = (
                    "已核对订单号。请说明要申请整单退款，还是只退部分商品或费用。尚未提交任何申请。"
                )
            else:
                task["supplied_goal"] = supplied
    if (
        prior.get("refund_scope_required")
        and task.get("active_order_id") == prior.get("active_order_id")
        and task.get("verified")
        and any(g.kind == "refund" and g.mode == "apply" for g in goals)
        and not re.search("整笔|整单|全额|全部|部分|只退|运费|邮费|差价|元|块", query)
    ):
        task["refund_scope_required"] = True
        task["goals"] = []
        clarify = "请先说明是申请整单退款还是只退部分，暂未发起操作。"
    if task["source"] == "none":
        task.update(slots)
    if (
        settings.direct_catalog_workflow
        and prior.get("shown_skus")
        and not ids
        and not skus
        and not goals
        and task.get("source") in {"none", "sku_reference"}
        and not clarify
        and not slots.get("subject")
    ):
        task["shown_skus"] = prior["shown_skus"]
    if goals and any(g.kind == "handoff" for g in goals):
        task.pop("shown_skus", None)
        task.pop("active_sku", None)
    record_focus(task, prior, revision, now)
    return task, resolved, clarify
