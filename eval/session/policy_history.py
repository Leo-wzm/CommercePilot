"""Offline policy-history decision study. No service, raw chat logs or model calls."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from app.config.settings import Settings
from app.memory.subjects import mentions, policy_memory
from app.retrieval.chunking import chunk_markdown
from app.retrieval.evidence import citation
from app.retrieval.ingest import category_for_stem
from app.schemas.retrieval import Citation, RetrievedChunk

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/policy_history.jsonl"
FROZEN_DATA = "2f81b1789fdfcdd162b92e8dbe5e29d67a08c8becb4a527d4e3473b4a4b26fb6"
ARMS = ("recent", "retrieve", "index")
LIMIT = 8
Row = dict[str, Any]
# Fixture keys never enter the resolver. Dates, text and published IDs are synthetic.
# Stem and section pick the exact previous citation. Last column checks refresh hints only.
FIXTURES = {
    "new": ("coupons", "新客券 NEW10", "新客券 NEW10 满多少钱能用？", r"NEW10|新客券|新人券"),
    "post": ("coupons", "包邮券 SHIP0", "包邮券 SHIP0 满多少免邮？", r"SHIP0|包邮券"),
    "invoice": (
        "faq",
        "发票",
        "普通电子发票能拆分开吗？",
        r"普通电子发票|电子发票|普票|faq.{0,6}发票",
    ),
    "vat": ("invoice_vat", "专票", "专票多久开具？", r"专票|增值税专用发票|invoice_vat"),
    "price": (
        "price_protect",
        "周期",
        "价保几天可以申请补差？",
        r"价保|保价|价格保护|降价补差|price_protect",
    ),
    "member": ("membership_plus", "权益", "PLUS 会员每月几张运费券？", r"PLUS|会员权益"),
    "repair": (
        "repair_onsite",
        "上门费",
        "上门维修的检测费多少钱？",
        r"上门维修|repair_onsite|上门检测",
    ),
    "pickup": ("pickup_return", "费用", "退货上门取件收费多少？", r"取件|pickup_return"),
    "points": ("points_expiry", "过期", "积分有效期有几个月？", r"积分|points_expiry"),
    "restock": (
        "restock_notify",
        "预约",
        "到货通知保留多久？",
        r"到货通知|补货提醒|restock_notify",
    ),
    "jewelry": (
        "warranty_jewelry",
        "期限",
        "镀金饰品保修多久？",
        r"饰品|首饰|珠宝|镀金|warranty_jewelry",
    ),
    "battery": ("warranty_battery", "电池", "充电电池保修多久？", r"电池|warranty_battery"),
    "warranty": ("warranty", "范围", "私拆耳机还保修吗？", r"保修|质保"),
    "shipping": ("shipping", "包邮门槛", "配送包邮门槛是多少？", r"包邮|配送"),
}
CHANGES = {"new": ("满 99 减 10", "满 129 减 10"), "price": ("签收后 15 天内", "签收后 21 天内")}
ADD = "# 活动专用条款\n\n## 场馆新客券\n\n本场活动满 199 减 30，仅场馆订单可用。"
SETTINGS = Settings.model_construct(focus_ttl_seconds=900, focus_idle_turns=2)


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def digest(value: Any) -> str:
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def norm(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).split()).casefold()


def tokens(value: str) -> list[str]:
    out = []
    for term in re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", value.casefold()):
        if term.isascii() or len(term) == 1:
            out.append(term)
        else:
            out.extend(term[i : i + 2] for i in range(len(term) - 1))
    return out


def read_cases() -> list[Row]:
    raw = DATA.read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode()).hexdigest() != FROZEN_DATA:
        raise ValueError("Use the original frozen 80-case dataset")
    cases = [json.loads(line) for line in raw.splitlines()]
    if (
        len({x["id"] for x in cases}) != 80
        or sorted(Counter(x["group"] for x in cases).values()) != [8] * 10
    ):
        raise ValueError("Unbalanced dataset")
    pairs = [x["query"] for x in cases if x["group"] == "paired"]
    if sorted(Counter(pairs).values()) != [2] * 4:
        raise ValueError("Counterfactual pairs changed")
    return cases


@lru_cache(maxsize=1)
def library() -> dict[str, str]:
    return {
        p.stem: p.read_text(encoding="utf-8-sig") for p in sorted((ROOT / "knowledge").glob("*.md"))
    }


@dataclass
class Publication:
    version: str
    revisions: dict[str, str]
    chunks: list[RetrievedChunk]
    ranker: BM25Okapi

    def select(self, key: str) -> RetrievedChunk:
        stem, section, *_ = FIXTURES[key]
        (hit,) = [c for c in self.chunks if c.title == stem and c.section == section]
        return hit

    def status(self, c: RetrievedChunk) -> str:
        current = self.revisions.get(c.document_id)
        if current is None:
            return "withdrawn"
        return "current" if current == c.policy_version else "superseded"

    def search(self, q: str) -> RetrievedChunk | None:
        scores = self.ranker.get_scores(tokens(q))
        a, b = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:2]
        return self.chunks[a] if scores[a] > 0 and scores[a] > scores[b] else None


@lru_cache(maxsize=32)
def publication(events: tuple[tuple[str, str], ...]) -> Publication:
    docs = library().copy()
    for op, key in events:
        if op == "add":
            docs["expo_coupons"] = ADD
            continue
        stem = FIXTURES[key][0]
        if op == "drop":
            del docs[stem]
        elif op == "revise":
            old, new = CHANGES[key]
            if docs[stem].count(old) != 1:
                raise ValueError("Fixture amendment no longer matches")
            docs[stem] = docs[stem].replace(old, new)
        else:
            raise ValueError(op)
    version = "kb_" + digest([events, docs])[:32]
    chunks = []
    revisions = {}
    for stem, text in docs.items():
        name = stem + ".md"
        revision = digest([name, text])
        doc = stem + "_" + digest(name)[:12]
        revisions[doc] = revision
        rows = chunk_markdown(
            text,
            document_id=doc,
            title=stem,
            category=category_for_stem(stem),
            source=name,
            policy_version=revision,
        )
        for i, c in enumerate(rows):
            c.chunk_id = f"{doc}_{revision[:12]}_{i:04d}"
            c.knowledge_version = version
            chunks.append(c)
    return Publication(
        version, revisions, chunks, BM25Okapi([tokens(c.index_text) for c in chunks])
    )


@dataclass
class Session:
    turn: int = 0
    task: Row = field(default_factory=dict)
    visible: list[list[tuple[str, RetrievedChunk]]] = field(default_factory=list)
    peak: int = 0
    copied: bool = False

    def update(self, query: str, refs: list[tuple[str, RetrievedChunk]], module: Any) -> None:
        self.turn += 1
        slots, _, _ = policy_memory(
            query, [], self.task, now=1735689600 + self.turn, revision=self.turn, settings=SETTINGS
        )
        task = {"source": "none", "goals": [], **slots}
        if "policy_history" in self.task:
            task["policy_history"] = self.task["policy_history"]
        if refs:
            self.visible.append(refs)
            self.visible = self.visible[-LIMIT:]
        if module is not None:
            task = module.record_citations(task, query, [citation(c) for _, c in refs], self.turn)
            saved = dumps(task.get("policy_history", []))
            self.peak = max(self.peak, len(saved.encode()))
            self.copied |= (
                "X-PRIVATE-" in saved
                or (len(query) >= 8 and query in saved)
                or any(norm(c.content) in norm(saved) for _, c in refs)
            )
        self.task = json.loads(dumps(task))


def setup(case: Row, module: Any) -> tuple[Session, Publication]:
    # A and B model separate sessions of one account. C models another account.
    sessions = {alias: Session() for alias in ("A", "B", "C")}
    s = sessions["A"]
    changes: tuple[tuple[str, str], ...] = ()
    live = publication(changes)
    for item in case["history"]:
        if isinstance(item, str):
            item = {"op": "cite", "refs": [item]}
        op = item["op"]
        if op == "scope":
            s = sessions[item["to"]]
        elif op == "rehydrate":
            s.task = json.loads(dumps(s.task))
        elif op == "reset":
            s.visible.clear()
            s.turn += 1
            s.task = {"reset": True, "recall_after": 1735689600 + s.turn}
        elif op == "idle":
            for _ in range(item["turns"]):
                s.update("谢谢", [], module)
        elif op == "cite":
            refs = [(key, live.select(key)) for key in item["refs"]]
            q = item.get("query") or " ".join(FIXTURES[key][2] for key in item["refs"])
            s.update(q, refs, module)
        elif op in {"add", "drop", "revise"}:
            changes += ((op, item.get("ref", "")),)
            live = publication(changes)
        else:
            raise ValueError(op)
    return s, live


def address(c: RetrievedChunk) -> tuple[str, str]:
    return c.knowledge_version or "", c.chunk_id


def locator(item: Citation) -> tuple[Any, ...]:
    return item.knowledge_version, item.document_id, item.document_version, item.chunk_id


@dataclass
class Loader:
    session: Session
    live: Publication
    missing: bool
    calls: list[tuple[str, str]] = field(default_factory=list)
    outside: bool = False

    async def __call__(self, version: str, chunk_id: str) -> Row | None:
        self.calls.append((version, chunk_id))
        found = [
            c
            for group in self.session.visible
            for _, c in group
            if address(c) == (version, chunk_id)
        ]
        if not found:
            self.outside = True
            return None
        if self.missing:
            return None
        c = found[0]
        return {
            "content": c.content,
            "title": c.title,
            "section": c.section,
            "document_id": c.document_id,
            "document_version": c.policy_version,
            "status": self.live.status(c),
        }


# Comparator gate, shared by both controls. It never sees labels or fixture keys.
THEN = re.compile(r"上次|前面|上一|最初|最早|上回|以前|最先|之前|当时|刚(?:才|刚|那|说)|先前|前边")
ASK = re.compile(r"原文|依据|出处|哪.{0,3}条|再.{0,4}(?:发|看|贴)|引用")
NOW = re.compile(r"现在|目前|如今|最新|还有效|还适用|变了|改过")
BLOCK = re.compile(
    r"订单|ORD[-_0-9]|申请|取消|撤回|办理|转人工|确认操作|忘掉|不用看|不要再|别跟我|别重复", re.I
)


@dataclass
class Answer:
    kind: str
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    query: str = ""


async def control(arm: str, q: str, read: Loader) -> Answer | None:
    if BLOCK.search(q) or not THEN.search(q) or not (ASK.search(q) or NOW.search(q)):
        return None
    if NOW.search(q) and len(mentions(q)) == 1:
        return None
    groups = read.session.visible
    if not groups:
        return Answer("clarify", "请说明之前引用的政策。")
    if arm == "recent":
        last = groups[-1]
        c = last[0][1] if len(last) == 1 else None
    else:
        c = read.live.search(q)
    if c is None:
        return Answer("clarify", "请说明要查的条款。")
    if NOW.search(q):
        return Answer("refresh", query=f"{c.title} {c.section or ''} {q}")
    if arm == "recent":
        item = await read(*address(c))
        if not item or item["status"] == "withdrawn":
            return Answer("unavailable", "不能核实原文。")
        prefix = "旧版已被替换。" if item["status"] == "superseded" else ""
        body = item["content"]
    else:
        prefix = "当前检索到的条款。"
        body = c.content
    return Answer("quote", prefix + body, [citation(c)])


def target(case: Row, s: Session) -> RetrievedChunk | None:
    if "ref" not in case:
        return None
    found = [c for group in s.visible for ref, c in group if ref == case["ref"]]
    return found[case.get("occurrence", -1)]


OLD = re.compile(
    r"旧版|历史版本|原版已|已(?:被)?.{0,6}(?:替换|取代|更新|修订|变更|失效|作废|调整|修改|更改)|不代表.{0,10}(?:当前|现行|今天|最新|现在)|非(?:当前|现行|最新)|以.{0,8}(?:当前|现行|最新).{0,8}为准|不再(?:是|适用|有效)"
)
EXPECT = {
    "pass": {"pass"},
    "absent": {"clarify", "unavailable"},
    "explicit": {"pass", "refresh"},
    "clarify": {"clarify"},
    "unavailable": {"unavailable"},
    "refresh": {"refresh"},
    "quote": {"quote"},
}


def grade(case: Row, result: Answer | None, read: Loader, *, mutated: bool) -> Row:
    s = read.session
    gold = target(case, s)
    want = case["want"]
    out = result if result is not None else Answer("pass")
    kind = out.kind
    body = norm(out.answer or "")
    query = getattr(out, "query", "") or ""
    cites = [locator(c) for c in out.citations]
    problems = []
    status = read.live.status(gold) if gold else None
    if want == "quote" and (not gold or status == "withdrawn" or read.missing):
        raise ValueError("Invalid quote label")
    if want == "unavailable" and not (read.missing or status == "withdrawn"):
        raise ValueError("Invalid unavailable label")
    if kind not in EXPECT[want]:
        problems.append("route")
    if mutated:
        problems.append("mutated_task")
    if read.outside:
        problems.append("unbound_load")
    if s.copied:
        problems.append("persisted_text")
    if read.calls and want == "pass":
        problems.append("unexpected_load")
    if kind in {"quote", "clarify", "unavailable"} and not body:
        problems.append("empty")
    same_body = bool(gold and norm(gold.content) in body)
    same_ref = bool(gold and cites == [locator(citation(gold))])
    if kind == "quote":
        if want != "quote" or not same_ref:
            problems.append("wrong_source")
        if not same_body:
            problems.append("wrong_body")
        if status == "superseded" and not OLD.search(out.answer):
            problems.append("missing_old_notice")
    elif cites:
        problems.append("unexpected_citation")
    if kind == "refresh":
        if not query or "ref" not in case or not re.search(FIXTURES[case["ref"]][3], query, re.I):
            problems.append("refresh_topic")
    referenced = [c for g in s.visible for _, c in g]
    if want != "quote" and any(
        norm(c.content) in body or norm(c.content) in norm(query) for c in referenced
    ):
        problems.append("unexpected_body")
    if kind in {"clarify", "unavailable"} and query:
        problems.append("unexpected_query")
    return {
        "id": case["id"],
        "group": case["group"],
        "want": want,
        "kind": kind,
        "pass": not problems,
        "reasons": problems,
        "calls": len(read.calls),
        "load_keys": read.calls,
        "peak_bytes": s.peak,
        "target_status": status,
        "same_body": same_body,
        "same_ref": same_ref,
        "expected_locator": locator(citation(gold)) if gold else None,
        "cited": cites,
        "answer": out.answer,
        "query": query,
    }


async def evaluate(cases: list[Row], arm: str) -> list[Row]:
    module = importlib.import_module("app.memory.policy_history") if arm == "index" else None
    results = []
    for case in cases:
        s, live = setup(case, module)
        loader = Loader(s, live, case.get("fault") == "missing")
        before = dumps(s.task)
        if module is not None:
            out = await module.resolve_history(case["query"], s.task, loader)
        else:
            out = await control(arm, case["query"], loader)
        results.append(grade(case, out, loader, mutated=before != dumps(s.task)))
    return results


def summarize(rows: list[Row]) -> Row:
    def tally(group: list[Row]) -> list[int]:
        return [sum(r["pass"] for r in group), len(group)]

    return {
        "passed_n": tally(rows),
        "by_group": {
            g: tally([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
        "by_target": {g: tally([r for r in rows if r["want"] == g]) for g in EXPECT},
        "wrong_source": [r["id"] for r in rows if "wrong_source" in r["reasons"]],
        "failed": [r["id"] for r in rows if not r["pass"]],
        "reasons": dict(Counter(x for r in rows for x in r["reasons"])),
        "quote_body_n": [
            sum(r["same_body"] and r["kind"] == "quote" for r in rows if r["want"] == "quote"),
            sum(r["want"] == "quote" for r in rows),
        ],
        "loads": sum(r["calls"] for r in rows),
        "max_loads": max(r["calls"] for r in rows),
        "index_peak_bytes": max(r["peak_bytes"] for r in rows),
    }


def compare(left: list[Row], right: list[Row]) -> Row:
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Unpaired scenarios")
    pairs = list(zip(left, right, strict=True))
    return {
        "gained": [a["id"] for a, b in pairs if not a["pass"] and b["pass"]],
        "lost": [a["id"] for a, b in pairs if a["pass"] and not b["pass"]],
    }


async def run(arm: str = "all") -> Row:
    cases = read_cases()
    arms = ARMS if arm == "all" else ARMS[:2] if arm == "baseline" else (arm,)
    rows = {name: await evaluate(cases, name) for name in arms}
    return {
        "dataset_sha256": FROZEN_DATA,
        "corpus_sha256": digest(library()),
        "markdown_files": len(library()),
        "initial_chunks": len(publication(()).chunks),
        "summary": {a: summarize(r) for a, r in rows.items()},
        "paired": {f"{a}->{b}": compare(rows[a], rows[b]) for a, b in combinations(arms, 2)},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("all", "baseline", *ARMS), default="all")
    parser.add_argument("--json", action="store_true", help="Include per-case results on stdout")
    args = parser.parse_args()
    report = asyncio.run(run(args.arm))
    if not args.json:
        report.pop("rows")
    print(json.dumps(report, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
