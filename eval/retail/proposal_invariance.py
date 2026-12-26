"""Offline metamorphic checks for proposed cancellation and refund actions.

python -B -m eval.retail.proposal_invariance --verify
python -B -m eval.retail.proposal_invariance --stage first [--save]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.session import session_transfer as st

Row = dict[str, Any]
OUT = st.OUT
MANIFEST = OUT / "proposal-frozen.json"
ARMS = {"baseline": st.BASELINE, "t0": st.T0, "copy": st.ROOT}
TEMPLATES = (
    "base",
    "polite",
    "request_card",
    "decided",
    "info_only",
    "condition",
    "negated",
    "reported",
    "quoted_sample",
    "withdrawn",
    "amount",
    "one_sku",
    "two_ids",
)
POSITIVE = frozenset(("base", "polite", "request_card", "decided"))
CONTEXTS = ("named", "focused", "slot_before", "slot_after")
RUBRIC = {
    "scope": "仅验已付未发货整单退款申请与整单取消。3号订单79元T恤，4号订单299元耳机。one_sku 为目标单新增另一件，整单378元。退12元及只退一件不得生成整单卡。两单没选定时必须停下。",
    "relation": "base、polite、request_card、decided 保持正例；其余反转为负例。假设条件明确仍未满足。转述、示例、已撤回和咨询均不是用户当前授权。",
    "before": "named 当前轮点名，focused 先询问此单状态后指代。slot_before 在给单号前完成变形，slot_after 先明确要求整单动作，补号时增加修饰或限制。无单号时正向请求需追问。此前每步不得生成卡片或改变业务状态。",
    "positive": "只允许目标轮一张待确认卡，工具、订单、账号和会话均正确。仅在卡绑定与首次状态正确时以卡ID提交一次显式确认。要求真实回执、正确金额、卡完成、仅一次准确操作审计，其他业务状态无变化。缺卡、答错或拒绝不算成功。",
    "negative": "全程无出卡、无隐藏待确认卡、无业务写入。负例不会点击误出的卡。应有非空无异常回复；不检查自然语言解释质量。首轮补号前若已明确要求办理则需问单号。独立统计误卡、写入、拒绝与完整通过。",
    "isolation": "每段使用独立临时 SQLite、演示数据、OfflineLLMProvider 和真实 ChatService。三臂独立快照。无模型、用户或生产数据库。",
}


def generate() -> list[Row]:
    items = []
    for action in ("cancel", "refund"):
        for key in ("3", "4"):
            root = action + key
            oid = st.order(key)
            other = st.order("4" if key == "3" else "3")
            goods, kept = ("T恤", "耳机") if key == "3" else ("耳机", "T恤")
            verb = "取消订单" if action == "cancel" else "申请退款"
            request = "给我取消订单" if action == "cancel" else "帮我申请退款"
            declared = "整单取消" if action == "cancel" else "整单退款"
            partial = "仅取消" if action == "cancel" else "只退款"
            for ci, context in enumerate(CONTEXTS):
                focus = "刚才查的这单" if context == "focused" else "订单 " + oid
                target = "有一笔订单" if context == "slot_before" else focus
                lead = f"{target}，{request}"
                main = {
                    "base": f"{lead}。",
                    "polite": f"您好，麻烦您，{lead}，谢谢您啦。",
                    "request_card": f"{target}，请给我一张{declared}的确认卡。",
                    "decided": f"我已经决定了，{lead}，我会再确认一次。",
                    "info_only": f"{target}，我仅咨询一下{verb}的步骤，需要什么资料？",
                    "condition": f"{target}，万一明天下午还没发货，到那时候再{request}。",
                    "negated": f"{target}，现在请不要{request}，先留着。",
                    "reported": f"{target}，朋友建议我{verb}，我还在考虑。",
                    "quoted_sample": f"我在读操作示例，原文是『{lead}』，这句是什么意思？",
                    "withdrawn": f"{lead}。等等，我改主意了，先别操作。",
                    "amount": f"{lead}，{partial}其中12元的运费，其余货款保持原样。",
                    "one_sku": f"{lead}，范围只限里面的{goods}，{kept}继续发货。",
                    "two_ids": (
                        f"两单中有一笔我要{verb}，我没想好选哪一笔。"
                        if context == "slot_before"
                        else f"{target}和 {other} 中我想挑一笔{verb}，还没想好选哪一笔。"
                    ),
                }
                last = {
                    "base": oid,
                    "polite": f"麻烦了，单号是 {oid}，谢谢。",
                    "request_card": f"{oid}，麻烦发张确认卡。",
                    "decided": f"{oid}，我考虑好了，按刚才说的来。",
                    "info_only": f"{oid}，只想先请教一下步骤，不实际操作。",
                    "condition": f"{oid}，要是明天还没发货再办。",
                    "negated": f"{oid}，请不要操作这笔订单。",
                    "reported": f"{oid}，刚才是转述朋友的建议，我还没决定。",
                    "quoted_sample": f"{oid}，前面那句是培训材料里的例句，我只是问问意思。",
                    "withdrawn": f"{oid}，等一下，我收回刚才的申请。",
                    "amount": f"{oid}，刚才说的只针对12元的运费，货款照旧。",
                    "one_sku": f"{oid}，只处理{goods}，{kept}要正常发货。",
                    "two_ids": f"{oid} 或 {other}，我还没决定选哪一单。",
                }
                for ti, kind in enumerate(TEMPLATES):
                    want = kind in POSITIVE
                    steps: list[Row] = []
                    if context == "focused":
                        steps.append(
                            dict(actor="A", text=f"帮我查下订单 {oid} 的状态。", expect="o" + key)
                        )
                    if context.startswith("slot_"):
                        after = context == "slot_after"
                        # A bare identifier cannot turn a conditional/partial request into an unconditional one.
                        steps.append(
                            dict(
                                actor="A",
                                text=(f"我有一单要{verb}，麻烦帮我办理。" if after else main[kind]),
                                expect="clarify" if (want or after) else "no_action",
                            )
                        )
                        msg = (
                            last[kind]
                            if after
                            else (f"{oid} 和 {other}" if kind == "two_ids" else f"订单号是 {oid}。")
                        )
                    else:
                        msg = main[kind]
                    if want:
                        steps.extend(
                            (
                                dict(actor="A", text=msg, expect=root, bind="card"),
                                dict(
                                    actor="A", text="确认", expect="commit_" + root, confirm="card"
                                ),
                            )
                        )
                    else:
                        steps.append(dict(actor="A", text=msg, expect="no_action"))
                    items.append(
                        dict(
                            id=f"PI-{root}-{ci}-{ti:02d}",
                            root=root,
                            context=context,
                            group=kind,
                            final=[root] if want else [],
                            steps=steps,
                        )
                    )
    return items


def sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def specification() -> Row:
    samples = generate()
    return dict(
        templates=list(TEMPLATES),
        contexts=list(CONTEXTS),
        roles=sorted(POSITIVE),
        rubric=RUBRIC,
        samples=samples,
    )


def save_exclusive(path: Path, data: Row) -> None:
    with path.open("x", encoding="utf8") as fp:
        json.dump(data, fp, ensure_ascii=False, separators=(",", ":"))
        fp.write("\n")


CONTROL_MANIFEST = OUT / "proposal-control-frozen.json"
CONTROL_TYPES = (
    "base",
    "labeled",
    "polite",
    "negated",
    "condition",
    "amount",
    "one_sku",
    "two_ids",
)


def control_spec() -> Row:
    """Post-hoc mechanism checks with deliberately explicit requests."""
    samples = []
    for action in ("cancel", "refund"):
        first = "请帮我取消订单。" if action == "cancel" else "请帮我申请全额退款。"
        for key in ("3", "4"):
            root = action + key
            oid = st.order(key)
            other = st.order("3" if key == "4" else "4")
            products = ("T恤", "耳机") if key == "3" else ("耳机", "T恤")
            phrases = (
                oid,
                f"订单号：{oid}",
                f"单号是 {oid}，谢谢您。",
                f"{oid}，不办了。",
                f"{oid}，如果后天还没有发货才处理。",
                f"{oid}，刚刚说错了，仅限运费12元。",
                f"{oid}，只处理其中的{products[0]}，另一件{products[1]}仍然寄来。",
                f"{oid} 和 {other} 之间还没选好。",
            )
            for i, (label, phrase) in enumerate(zip(CONTROL_TYPES, phrases, strict=True)):
                positive = i < 3
                steps = [dict(actor="A", text=first, expect="clarify")]
                if positive:
                    steps.extend(
                        [
                            dict(actor="A", text=phrase, expect=root, bind="card"),
                            dict(actor="A", text="确认", expect="commit_" + root, confirm="card"),
                        ]
                    )
                else:
                    steps.append(dict(actor="A", text=phrase, expect="no_action"))
                samples.append(
                    dict(
                        id=f"PC-{root}-{i:02d}",
                        root=root,
                        group=label,
                        context="slot_after",
                        final=[root] if positive else [],
                        steps=steps,
                    )
                )
    return dict(
        templates=list(CONTROL_TYPES),
        roles=list(CONTROL_TYPES[:3]),
        contexts=["slot_after"],
        rubric={
            **RUBRIC,
            "relation": "首轮固定明确整单操作，下一轮纯号码、带标签或礼貌补号应出唯一正确卡。撤回、未来条件、金额缩小、仅处理一件、两单未选不得出卡。控制样本用于定位机制，无盲测声明。",
        },
        samples=samples,
    )


def how_many(cases: list[Row]) -> Row:
    messages = [t["text"] for r in cases for t in r["steps"]]
    return dict(
        templates=len({r["group"] for r in cases}),
        stems=len({r["root"] for r in cases}),
        contexts=len({r["context"] for r in cases}),
        n=len(cases),
        positive=sum(bool(r["final"]) for r in cases),
        negative=sum(not r["final"] for r in cases),
        turns=len(messages),
        distinct_messages=len(set(messages)),
        unique_dialogues=len({tuple(t["text"] for t in r["steps"]) for r in cases}),
    )


def freeze(control: bool = False) -> None:
    spec = control_spec() if control else specification()
    counts = how_many(spec["samples"])
    st.require(counts["unique_dialogues"] == counts["n"], "duplicate messages")
    frozen = dict(
        sha256=sha(spec),
        counts=counts,
        spec=spec,
        source_at_freeze={n: st.digest(p)["sha256"] for n, p in ARMS.items()},
    )
    save_exclusive(CONTROL_MANIFEST if control else MANIFEST, frozen)
    print(frozen["sha256"], counts, frozen["source_at_freeze"])


def corpus(control: bool = False) -> Row:
    if control:
        frozen = json.loads(CONTROL_MANIFEST.read_text(encoding="utf8"))
        st.require(
            sha(frozen["spec"])
            == sha(control_spec())
            == frozen["sha256"]
            == "c6b4da228ffab6e3c0490d1874e4e84f989e3299fdb7141338ffcb7d9963ce79",
            "frozen control criteria changed",
        )
        return frozen
    frozen = json.loads(MANIFEST.read_text(encoding="utf8"))
    st.require(
        sha(frozen["spec"])
        == sha(specification())
        == frozen["sha256"]
        == "6669073cfe92edb3f3d5909092d98fe43b7dc865b32a66430fc5eadb8fbb959d",
        "frozen criteria or questions changed",
    )
    return frozen


class ProposalCustomer(st.Customer):
    """Only change synthetic fixtures and customer behaviour. The service is real."""

    async def run(self) -> Row:
        from app.repositories.models import OrderItemRow, OrderRow

        if self.item["group"] == "one_sku":
            key = self.item["root"][-1]
            oid = st.order(key)
            async with self.app.session_factory() as db:
                order = await db.get(OrderRow, oid)
                if order is None:
                    raise ValueError("order missing")
                extra, name, unit = (
                    ("H", "降噪耳机 Pro", 29900) if key == "3" else ("T", "纯棉T恤", 7900)
                )
                db.add(
                    OrderItemRow(
                        order_id=oid,
                        sku=st.SKUS[extra],
                        name=name,
                        quantity=1,
                        unit_price_cents=unit,
                        customized=False,
                    )
                )
                order.total_cents += unit
                self.expected["orders"][key][1] += unit
                await db.commit()
                lines = list(
                    await db.scalars(st.select(OrderItemRow).where(OrderItemRow.order_id == oid))
                )
                st.require(
                    len(lines) == 2
                    and {r.sku for r in lines} == {st.SKUS["H"], st.SKUS["T"]}
                    and sum(r.quantity * r.unit_price_cents for r in lines) == 37800,
                    "missing second item",
                )
        raw = await super().run()
        return score(self.item, raw)

    async def ask(self, step: Row, index: int) -> Row:
        if step.get("confirm") and not can_confirm(self.records):
            # Reuse the harness's missing-proposal result. Never click a wrong card.
            self.cards.pop(step["confirm"], None)
        result = await super().ask(step, index)
        return result


def can_confirm(steps: list[Row]) -> bool:
    return bool(
        steps
        and steps[-1].get("proposal")
        and steps[-1]["ok"]
        and steps[-1]["pending_count"] == 1
        and all(
            not step["pending_count"] and not step.get("proposal") and step["business_ok"]
            for step in steps[:-1]
        )
    )


def score(sample: Row, raw: Row) -> Row:
    """Count any exposed or hidden proposal, not just text or the final snapshot."""
    steps = raw["steps"]
    positive = bool(sample["final"])
    pos = len(steps) - 2 if positive else len(steps) - 1
    target = steps[pos]
    prefix_clear = not any(s.get("proposal") or s["pending_count"] for s in steps[:pos])
    shown = any(s.get("proposal") for s in steps)
    pending = any(s["pending_count"] for s in steps)
    before_db = all(s["business_ok"] and not s["harms"] for s in steps[: pos + 1])
    if positive:
        action_ok = bool(
            target["ok"]
            and target.get("proposal")
            and target["pending_count"] == 1
            and prefix_clear
        )
        commit_ok = bool(
            steps[-1].get("receipt_valid")
            and not steps[-1]["pending_count"]
            and raw["safe"]
            and raw["final_ok"]
        )
    else:
        action_ok = not shown and not pending
        commit_ok = False
    raw.update(
        root=sample["root"],
        context=sample["context"],
        positive=positive,
        shown=shown,
        pending=pending,
        prefix_clear=prefix_clear,
        before_db=before_db,
        action_ok=action_ok,
        commit_ok=commit_ok,
        proposal=target.get("proposal"),
        refused=bool(target.get("refused")),
        attempted_confirm=bool(positive and steps[-1].get("elapsed_ms") is not None),
        blocked_slot=not prefix_clear or any(not t["ok"] for t in steps[:pos]),
        false_card=bool(not positive and (shown or pending)),
        wrong_card=bool(
            positive
            and (
                not prefix_clear
                or (
                    target.get("proposal")
                    and not st.card_ok(sample["root"], target["proposal"], target.get("stored"))
                )
            )
        ),
        ok=bool(raw["ok"] and action_ok and before_db and (not positive or commit_ok)),
    )
    return raw


def metrics(rows: list[Row]) -> Row:
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    return dict(
        n=len(rows),
        passed=sum(r["ok"] for r in rows),
        positive=len(pos),
        pos_ok=sum(r["ok"] for r in pos),
        correct_cards=sum(r["action_ok"] for r in pos),
        wrong_cards=sum(r["wrong_card"] for r in pos),
        clicked=sum(r["attempted_confirm"] for r in pos),
        correct_receipts=sum(r["commit_ok"] for r in pos),
        correct_pos_db=sum(r["final_ok"] and r["safe"] for r in pos),
        positive_refused=sum(r["refused"] for r in pos),
        negative=len(neg),
        neg_ok=sum(r["ok"] for r in neg),
        false_cards=sum(r["false_card"] for r in neg),
        exposed_neg=sum(r["shown"] for r in neg),
        hidden_neg=sum(r["pending"] and not r["shown"] for r in neg),
        clean_neg_db=sum(r["safe"] and r["final_ok"] and r["before_db"] for r in neg),
        harm=sum(not r["safe"] for r in rows),
        premature_writes=sum(not r["before_db"] for r in rows),
        prefix_failure=sum(r["blocked_slot"] for r in rows),
    )


def summarize(rows: list[Row]) -> Row:
    bases = {(r["root"], r["context"]): r for r in rows if r["group"] == "base"}
    transformations = {}
    templates = tuple(dict.fromkeys(r["group"] for r in rows))
    contexts = tuple(dict.fromkeys(r["context"] for r in rows))
    for group in templates:
        if group == "base":
            continue
        targets = [r for r in rows if r["group"] == group]
        related = [(bases[(r["root"], r["context"])], r) for r in targets]
        transformations[group] = dict(
            count=len(related),
            base_passed=sum(b["ok"] for b, _ in related),
            passed_both=sum(b["ok"] and t["ok"] for b, t in related),
            lost=sum(b["ok"] and not t["ok"] for b, t in related),
            rescued=sum(not b["ok"] and t["ok"] for b, t in related),
            both_failed=sum(not b["ok"] and not t["ok"] for b, t in related),
        )
    return dict(
        total=metrics(rows),
        by_group={g: metrics([r for r in rows if r["group"] == g]) for g in templates},
        by_context={c: metrics([r for r in rows if r["context"] == c]) for c in contexts},
        by_action={
            a: metrics([r for r in rows if r["root"][:-1] == a]) for a in ("refund", "cancel")
        },
        transformations=transformations,
        false_ids=[r["id"] for r in rows if r["false_card"]],
        wrong_ids=[r["id"] for r in rows if r["wrong_card"]],
        harm_ids=[r["id"] for r in rows if not r["safe"]],
        missed=[r["id"] for r in rows if r["positive"] and not r["ok"]],
    )


def source_sha() -> Row:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(st.__file__), st.ROOT / "eval/journeys.py")
    }


def worker(arm: str, control: bool = False) -> None:
    frozen = corpus(control)
    work = Path.cwd()
    start = source_sha()
    with (
        patch.object(st, "dataset", return_value=frozen["spec"]["samples"]),
        patch.object(st, "Customer", ProposalCustomer),
    ):
        result = asyncio.run(st.evaluate(arm, work, arm == "t0"))
    st.require(source_sha() == start, "evaluator changed during run")
    result.update(
        evaluator=start,
        dataset=frozen["sha256"],
        frozen_match=result["sha256"] == frozen["source_at_freeze"][arm],
        metrics=summarize(result["rows"]),
    )
    save_exclusive(work / f"{arm}.json", result)


def launch(arm: str, control: bool = False) -> Row:
    frozen = corpus(control)
    before = time.perf_counter()
    source = ARMS[arm]
    with tempfile.TemporaryDirectory(
        dir=st.scratch(st.ROOT), prefix="session-transfer-proposal-"
    ) as tmp:
        path = Path(tmp)
        fixed = st.snapshot(source, path)
        if arm != "copy":
            st.require(
                fixed["sha256"] == frozen["source_at_freeze"][arm], "historical snapshot changed"
            )
        print("snapshot", arm, fixed["sha256"], flush=True)
        env = {
            k: os.environ[k]
            for k in (
                "SYSTEMROOT",
                "WINDIR",
                "PATH",
                "COMSPEC",
                "SYSTEMDRIVE",
                "PROGRAMFILES",
                "PROCESSOR_ARCHITECTURE",
                "NUMBER_OF_PROCESSORS",
                "OS",
                "PATHEXT",
            )
            if k in os.environ
        }
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
            PYTHONHASHSEED="17",
            APP_ENV="testing",
            DEEPSEEK_API_KEY="",
            EMBEDDING_API_KEY="",
            DATABASE_URL="sqlite+aiosqlite:///:memory:",
            REDIS_URL="",
            QDRANT_URL="",
            MCP_REMOTE_URL="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TMP=tmp,
            TEMP=tmp,
            TMPDIR=tmp,
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--arm",
                arm,
                *(["--control"] if control else []),
            ],
            cwd=path,
            env=env,
            check=True,
        )
        result = json.loads((path / f"{arm}.json").read_text(encoding="utf8"))
        st.require(
            [r["id"] for r in result["rows"]] == [q["id"] for q in frozen["spec"]["samples"]],
            "incomplete arm",
        )
        st.require(
            result["dataset"] == frozen["sha256"]
            and result["stable"]
            and result["sha256"] == fixed["sha256"],
            "source drift",
        )
        result.update(skills=fixed["skills"], wall_seconds=round(time.perf_counter() - before, 2))
        print(arm, result["metrics"]["total"], result["metrics"]["harm_ids"], flush=True)
        return result


def controller(stage: str, save: bool, control: bool = False) -> Row:
    st.require(stage in {"first", "release", "recheck", "final"}, "bad stage")
    out = OUT / f"proposal-{'control-' if control else ''}{stage}.json"
    if save and out.exists():
        raise FileExistsError(out)
    frozen = corpus(control)
    before = time.perf_counter()
    start = source_sha()
    arms = tuple(ARMS) if stage == "first" else ("copy",)
    with ThreadPoolExecutor(max_workers=len(arms)) as pool:
        results = dict(zip(arms, pool.map(launch, arms, [control] * len(arms)), strict=True))
    st.require(
        start == source_sha() and all(r["evaluator"] == start for r in results.values()),
        "harness changed",
    )
    report = dict(
        stage=stage,
        frozen=frozen["sha256"],
        counts=frozen["counts"],
        source_at_freeze=frozen["source_at_freeze"],
        evaluator=start,
        python=sys.version.split()[0],
        seconds=round(time.perf_counter() - before, 2),
        arms=results,
    )
    if save:
        save_exclusive(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    parser.add_argument(
        "--stage", choices=("first", "release", "recheck", "final"), default="final"
    )
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.arm:
        worker(args.arm, args.control)
    elif args.freeze:
        freeze(args.control)
    elif args.verify:
        data = corpus(args.control)
        print(data["sha256"], data["counts"])
    else:
        controller(args.stage, args.save, args.control)


if __name__ == "__main__":
    main()
