"""Offline SKU-filter study. No model calls, real customers or application DB.

python -B -m eval.retail.catalog_study --retail-db eval/.tmp/public-retail/db.json --splits dev base public open blind fresh keyword
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

from sqlalchemy import JSON, Column, MetaData, String, Table, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.repositories.models import ProductRow
from app.repositories.order_repository import OrderRepository, escape_like
from app.schemas.agent import ToolResult
from app.schemas.order import Product
from app.tools.base import ToolContext
from app.tools.product_tools import RecommendInput, RecommendProductsTool

EVAL = Path(__file__).resolve().parents[1]
DATA = EVAL / "dataset"
PUBLIC_SHA = "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765"
METHODS = (
    "tool",
    "production",
    "stock_after3",
    "stock_before3",
    "stock_stable",
    "bounds",
    "facets_after5",
    "facets",
    "diverse",
    "spoken",
    "spoken_diverse",
)
# Only the experiment has normalized variant facts. Production tags need enrichment.
FACT = Table(
    "catalog_facts",
    MetaData(),
    Column("sku", String, primary_key=True),
    Column("family", String, nullable=False),
    Column("attrs", JSON, nullable=False),
)
CTX = ToolContext(user_id="fixture", session_id="fixture", trace_id="fixture")
Row = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(name: str) -> list[Row]:
    return [
        json.loads(line)
        for line in (DATA / f"catalog_{name}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def public_products(path: Path) -> list[Row]:
    if digest(path) != PUBLIC_SHA:
        raise ValueError("Unexpected τ² snapshot. Verify upstream.json")
    products = json.loads(path.read_bytes(), parse_float=Decimal)["products"]
    rows = []
    for p in products.values():
        for v in p["variants"].values():
            cents = Decimal(v["price"]) * 100
            if cents != int(cents):
                raise ValueError("catalog money must be in minor units")
            rows.append(
                dict(
                    pool="retail",
                    sku=v["item_id"],
                    category=p["name"],
                    name=p["name"],
                    family=p["name"],
                    price_cents=int(cents),
                    inventory=int(v["available"]),
                    attrs={k.casefold(): value for k, value in v["options"].items()},
                )
            )
    return rows


@dataclass
class Request:
    scope: str | None = None
    low: int = 0
    high: int = 10**12
    qty: int = 1
    grouped: bool = False
    need: dict[str, set[str]] = field(default_factory=dict)
    avoid: dict[str, set[str]] = field(default_factory=dict)
    clarify: str | None = None


def number(text: str) -> int:
    if re.fullmatch(r"[0-9]{1,8}(?:\.[0-9]{1,2})?", text):
        return int(Decimal(text) * 100)
    # Only unambiguous, conventional Chinese whole amounts. "一百二" is ambiguous.
    digits = dict(zip("零一二三四五六七八九", range(10), strict=True))
    digits["两"] = 2
    total = 0
    digit = 0
    last = 10000
    zero = False
    for char in text:
        if char == "零":
            if not total or digit or zero:
                raise ValueError("amount")
            zero = True
        elif char in digits:
            if digit:
                raise ValueError("amount")
            digit = digits[char]
        else:
            unit = {"十": 10, "百": 100, "千": 1000}.get(char, 0)
            if not unit or unit >= last or (not digit and total):
                raise ValueError("amount")
            total += (digit or 1) * unit
            last = unit
            digit = 0
            zero = False
    if not text or (last in (1000, 100) and digit and not zero) or (zero and not digit):
        raise ValueError("amount")
    return (total + digit) * 100


_AMOUNT = r"(?:[0-9]{1,8}(?:\.[0-9]{1,2})?|[零一二两三四五六七八九十百千]+)"
_RANGE = re.compile(rf"(?:预算|价格)?({_AMOUNT})(?:元|块)?(?:到|至|–|-|~)({_AMOUNT})(?:元|块)?")
_PRICE = re.compile(
    rf"(不低于|不高于|不超过|别超过|不超|最多|至少|低于|高于|预算|under|over|at most|at least)?\s*(\$?)({_AMOUNT})(?:元|块钱|块)?(以内|以下|内|以上)?",
    re.I,
)
_OPERATORS = {
    "不低于": ">=",
    "至少": ">=",
    "以上": ">=",
    "at least": ">=",
    "高于": ">",
    "over": ">",
    "低于": "<",
    "under": "<",
}


def budgets(req: Request, text: str, usd: bool) -> str:
    def interval(m: re.Match[str]) -> str:
        if usd:
            raise ValueError("currency")
        req.low = max(req.low, number(m[1]))
        req.high = min(req.high, number(m[2]))
        return " "

    def bound(m: re.Match[str]) -> str:
        if bool(m[2]) != usd:
            raise ValueError("currency")
        if m[1] and m[4] and m[1] != "预算":
            raise ValueError("compound amount")
        if not (m[1] or m[4]):
            raise ValueError("amount missing operator")
        op = _OPERATORS.get(m[4] or m[1].lower(), "<=")
        n = number(m[3])
        if op.startswith(">"):
            req.low = max(req.low, n + (op == ">"))
        else:
            req.high = min(req.high, n - (op == "<"))
        return " "

    return _PRICE.sub(bound, _RANGE.sub(interval, text))


_QUANTITY = re.compile(r"([1-9][0-9]?|[一二两三四五六七八九十]{1,3})([件个副台只支对])")
_GROUP = re.compile("一共|总计|加起来|合计|总价|总预算")
_EXCLUDE_AFTER = re.compile(
    r"(黑|白|蓝|红|绿|灰|粉|紫|黄)(?:色)?的?(?:不要|不考虑|就算了|除外|不行)"
)
_EXCLUDE_BEFORE = re.compile(
    r"(?:别(?:给我)?(?:推荐|选|看)|别要|不考虑|不要|排除|不要选|不能是)(黑|白|蓝|红|绿|灰|粉|紫|黄)(?:色|的)"
)
_SHORT_COLOR = re.compile(r"([黑白蓝红绿灰粉紫黄])(?=的|款)")


def normalize(req: Request, text: str) -> str:
    """Conservative recognition of bounded, traceable shopping requirements."""
    if re.search(
        r"上下|出头|差不多|[十百千万]多|左右|大概|起步|接近|附近|折扣|折后|满减|优惠|券|美元|日元|美金|人民币以外|总共.{0,5}款",
        text,
    ):
        raise ValueError("approximation or unsupported price")
    text = re.sub(r"一些|随便|稍微|一下|一样|一款", "", text)
    text = re.sub(
        r"(?:颜色|款式|型号|材质)?(?:最好|尽量|优先)(?:同色|同款|纯棉|涤纶|红色|白色|蓝色|黑色|有线|无线|同一个颜色|同一种颜色)(?=$|[，。！？、,])",
        "",
        text,
    )

    parts = _QUANTITY.findall(text)
    if len(parts) > 1:
        raise ValueError("quantity ambiguity")
    grouped = bool(_GROUP.search(text))
    single = bool(re.search("单价|单件|每件|每个", text))
    if parts:
        req.qty = number(parts[0][0]) // 100
        if req.qty > 1 and (single == grouped):
            raise ValueError("unit vs bundle")
        text = _QUANTITY.sub("", text)
    elif grouped:
        raise ValueError("unknown quantity")
    req.grouped = grouped
    text = _GROUP.sub("", text)
    text = re.sub("单件|单价|每件|每个", "", text)
    text = re.sub(
        r"(?:预算|价格)(?=不超过|不高于|不低于|至少|最多|低于|高于|别超过|不超)", "", text
    )
    text = re.sub("不能超过|不能高于|控制在|至多|不得超过|别高于|最高|上限", "不超过", text)
    text = re.sub("最少|最低|起码|不能低于|不得低于", "不低于", text)
    text = re.sub("有现货|现货|有货|可以买到|有库存|在售|买得到|别给我看没货的", "", text)
    text = re.sub("没有线|不用插线|不带线", "无线", text)
    text = re.sub("大红色", "红色", text)
    text = _EXCLUDE_AFTER.sub(r"不要\1色", text)
    text = _EXCLUDE_BEFORE.sub(r"不要\1色", text)
    text = _SHORT_COLOR.sub(r"\1色", text)
    text = re.sub(r"别(?:给我)?(?:推荐|选|看)|不想要|不需要|不要选|请勿推荐", "不要", text)
    text = re.sub("价格不限|颜色无所谓|颜色不限|材质不限|最近|目前|现在|其他|别的", "", text)

    text = re.sub(
        r"(?:上班|上课|通勤|工作|学习|日常|公司|办公室|家里|宿舍|办公室里)(?:用|用的|穿|穿的|戴|戴的)?",
        "",
        text,
    )
    text = re.sub(
        "之间|价格范围|给我|你们|还买得到|在卖|今天|日常|平时|喝茶|喝水|打算|需用|想用", "", text
    )
    return text


def is_filler(rest: str) -> bool:
    # No arbitrary substring discard. Only an allowlist of request particles.
    polite = r"麻烦|帮忙|帮我|请问|请|给我|让我|你们|你家|我想要|我想|有啥|有没有|还有|什么|现在|能不能|可以|能|吗|吧|啊|呀|呢|下|都行|都|也行|其他|就"
    browse = r"推荐|选购|选|挑选|挑|看看|看点|看|购买|想买|买|想要|需要|要|不同品类|有现货|商品|必须|满足|可选|便宜点|贵点|便宜|价格|日常|通勤|办公室|办公|日常|用的|用|给|有|的|是|件|个|款|在|了|点|[，,。？！!？?、；;：:\s]"
    return not re.sub(polite + "|" + browse, "", rest)


class ReadFilters:
    """Small positive grammar over the tools' actual category/query payloads."""

    def __init__(self, rows: list[Row]):
        self.usd = rows[0]["pool"] == "retail"
        self.scopes = {r[k] for r in rows for k in ("family", "category")}
        self.categories = {r["category"] for r in rows}
        self.families = {r["family"]: r["category"] for r in rows}
        lexicon: dict[str, tuple[str, str]] = {s: ("family", s) for s in self.families}
        lexicon.update({s: ("category", s) for s in self.categories})
        if not self.usd:
            for k, values in {
                "color": "红色 蓝色 黑色 白色 绿色 灰色 黄色 紫色 藏蓝 粉色",
                "material": "玻璃 陶瓷 不锈钢 塑料 纯棉 涤纶 皮革",
                "connectivity": "有线 无线",
            }.items():
                lexicon.update({v: (k, v) for v in values.split()})
            for synonym, preferred in {
                "衣服": "上衣",
                "短袖": "上衣",
                "杯子": "水杯",
                "T恤": "上衣",
                "带线": "有线",
            }.items():
                if preferred in lexicon:
                    lexicon[synonym] = lexicon[preferred]
        self.lexicon = lexicon
        terms = "|".join(re.escape(k) for k in sorted(lexicon, key=lambda k: (-len(k), k)))
        self.facet = re.compile(rf"(不要|排除|不考虑|不能是|不是|不含|除了|别要)?({terms})")
        self.english = re.compile(r"(?<!\S)(not\s+)?([a-zA-Z]+)=([a-zA-Z0-9%\-\.]+)(?!\S)")

    def parse(self, args: RecommendInput, *, spoken: bool = False) -> Request:
        req = Request(scope=args.category or None)
        text = args.query.strip()
        try:
            if req.scope and req.scope not in self.scopes:
                raise ValueError("category")
            if self.usd:

                def bind(m: re.Match[str]) -> str:
                    key = m[2].lower()
                    dest = req.avoid if m[1] else req.need
                    if key in dest:
                        raise ValueError("repeated attribute")
                    dest[key] = {m[3]}
                    return " "

                text = self.english.sub(bind, text)
            if spoken and not self.usd:
                text = normalize(req, text)
            text = budgets(req, text.replace("一些", ""), self.usd)
            if req.grouped:
                req.low = (req.low + req.qty - 1) // req.qty
                req.high = req.high // req.qty
            if self.usd:
                if text.strip():
                    raise ValueError("unknown expression")
                return req
            start = 0
            prev_key = ""
            neg = False
            rest = ""
            for m in self.facet.finditer(text):
                join = text[start : m.start()]
                key, value = self.lexicon[m[2]]
                continuation = key == prev_key and join in ("或", "或者", "和", "、")
                if m[1] or not continuation:
                    neg = bool(m[1])
                if not continuation:
                    rest += join
                if key in ("category", "family") and not neg:
                    if not req.scope or req.scope == value or self.families.get(value) == req.scope:
                        req.scope = value
                    elif self.families.get(req.scope) != value:
                        raise ValueError("multiple scopes")
                else:
                    dest = req.avoid if neg else req.need
                    if key in dest and not neg and join not in ("或", "或者"):
                        raise ValueError("multiple positive values")
                    dest.setdefault(key, set()).add(value)
                prev_key = key
                start = m.end()
            rest += text[start:]
            rest = re.sub(
                r"价格不限|推荐|不同品类|想要|看看|看点|随便|有现货|商品|必须|一些|便宜点|的|价格|[，,。？！?、\s]",
                "",
                rest,
            )
            if rest and not (spoken and is_filler(rest)):
                raise ValueError("unknown expression")
            if not (req.scope or args.query):
                raise ValueError("empty input")
        except ValueError as exc:
            req.clarify = str(exc)
        return req


class LegacyRecommend(RecommendProductsTool):
    """Frozen baseline from before product_recommendation.py. Same DB session and schema."""

    async def execute(self, parsed: RecommendInput, context: ToolContext) -> ToolResult:
        query = parsed.category or parsed.query or "热销"
        products = await self.repository.search_products(query)
        return ToolResult(
            name=self.name,
            success=True,
            output={"products": [p.model_dump() for p in products[:3]]},
        )


class MeteredRepository(OrderRepository):
    rows_loaded: int = 0

    async def search_products(self, query: str, *, limit: int = 5) -> list[Product]:
        products = await super().search_products(query, limit=limit)
        self.rows_loaded = len(products)
        return products


@dataclass
class Result:
    skus: list[str]
    loaded: int
    clarification: str | None = None


async def execute(db: AsyncSession, parser: ReadFilters, method: str, args: Row) -> Result:
    if method not in METHODS:
        raise ValueError(method)
    if method in {"tool", "stock_after3", "production"}:
        repo = MeteredRepository(db)
        if method == "production":
            answer = await RecommendProductsTool(repo).run(args, CTX)
            ids = [p["sku"] for p in answer.output["products"]]
            return Result(ids, len(ids), answer.output.get("clarification"))
        answer = await LegacyRecommend(repo).run(args, CTX)
        return Result(
            [p["sku"] for p in answer.output["products"] if method == "tool" or p["inventory"] > 0],
            repo.rows_loaded,
        )
    parsed = RecommendInput.model_validate(args)
    term = parsed.category or parsed.query or "热销"
    like = f"%{escape_like(term)}%"
    original = or_(
        ProductRow.name.ilike(like), ProductRow.category.ilike(like), ProductRow.tags.ilike(like)
    )
    stmt = select(ProductRow).where(ProductRow.inventory > 0)
    if method in {"stock_before3", "stock_stable"}:
        stmt = stmt.where(original)
        if method == "stock_stable":
            stmt = stmt.order_by(ProductRow.price_cents, ProductRow.sku)
    else:
        req = parser.parse(parsed, spoken=method.startswith("spoken"))
        if req.clarify:
            return Result([], 0, req.clarify)
        stmt = stmt.join(FACT, FACT.c.sku == ProductRow.sku).where(ProductRow.inventory >= req.qty)
        if req.scope in parser.categories:
            stmt = stmt.where(ProductRow.category == req.scope)
        elif req.scope:
            stmt = stmt.where(FACT.c.family == req.scope)
        stmt = stmt.where(ProductRow.price_cents.between(req.low, req.high))
        if method == "facets_after5":
            first_five = select(ProductRow.sku).where(original).limit(5).correlate(None)
            stmt = stmt.where(ProductRow.sku.in_(first_five))
        if method != "bounds":
            # JSON key lookup is bound data. Unknown facts fail both positive and negative filters.
            for values, exclude in ((req.need, False), (req.avoid, True)):
                for key, opts in sorted(values.items()):
                    col = {"family": FACT.c.family, "category": ProductRow.category}.get(key)
                    if col is None:
                        col = FACT.c.attrs[key].as_string()
                    test = col.in_(sorted(opts))
                    stmt = stmt.where(~test if exclude else test)
        ascending = (ProductRow.price_cents, ProductRow.sku)
        if method.endswith("diverse"):
            depth = func.row_number().over(partition_by=FACT.c.family, order_by=ascending)
            stmt = stmt.order_by(depth)
        stmt = stmt.order_by(*ascending)
    found = (await db.scalars(stmt.limit(3))).all()
    # Materialize the same user-visible product fields as the real tool.
    records = [
        Product(
            sku=row.sku,
            name=row.name,
            category=row.category,
            price_cents=row.price_cents,
            inventory=row.inventory,
            tags=row.tags.split(",") if row.tags else [],
            description=row.description,
        ).model_dump()
        for row in found
    ]
    return Result([p["sku"] for p in records], len(records))


def violations(row: Row, gold: Row) -> list[str]:
    """Independent oracle on the original Python facts. Never used by execute()."""
    bad = []
    if row["inventory"] < gold.get("qty", 1):
        bad.append("stock")
    if not gold.get("min", 0) <= row["price_cents"] <= gold.get("max", 10**12):
        bad.append("price")
    scope = gold["scope"]
    if scope == "?":
        bad.append("clarify")
    elif scope not in ("*", row["category"], row["family"]):
        bad.append("scope")
    for attr, valid in gold.items():
        if attr in {"scope", "min", "max", "qty"}:
            continue
        key = attr.removeprefix("!")
        val = row.get(key, row["attrs"].get(key))
        if val is None or (val in valid) == attr.startswith("!"):
            bad.append("exclude" if attr.startswith("!") else "require")
    return bad


def grade(rows: dict[str, Row], gold: Row, result: Result) -> Row:
    ids = result.skus
    if len(set(ids)) != len(ids) or len(ids) > 3 or not set(ids) <= rows.keys():
        raise AssertionError("duplicate, unknown SKU or excessive output")
    eligible = [p for p in rows.values() if not violations(p, gold)]
    fault = {s: bad for s in ids if (bad := violations(rows[s], gold))}
    valid = [rows[s] for s in ids if s not in fault]
    complete = len(valid) == min(3, len(eligible)) and not fault
    # Empty results on an ambiguous request must be an explicit request for clarification.
    ok = complete and (bool(result.clarification) == (gold["scope"] == "?"))
    objective = min(3, len({r["family"] for r in eligible}))
    diversity = len({r["family"] for r in valid})
    extra = sum(r["price_cents"] for r in valid) - sum(
        sorted(r["price_cents"] for r in eligible)[: len(valid)]
    )
    return dict(
        skus=ids,
        complete=ok,
        available=len(eligible),
        violations=fault,
        valid=len(valid),
        clarify=result.clarification,
        loaded=result.loaded,
        needs_clarification=gold["scope"] == "?",
        family_target=objective,
        families=diversity,
        extra_cents_if_complete=extra if ok and eligible else None,
    )


def columns(row: Row) -> Row:
    tags = row.get("tags", ",".join(f"{k}={v}" for k, v in row["attrs"].items()))
    if row["pool"] == "retail":
        tags += ",currency=USD"
    if len(tags) > 256:
        raise ValueError("fixture tags too long")
    return {
        **{k: row[k] for k in ("sku", "name", "category", "price_cents", "inventory")},
        "tags": tags,
        "description": row.get("description", ""),
    }


async def replay(rows: list[Row], items: list[Row], repeats: int) -> dict[str, dict[str, Row]]:
    lookup = {r["sku"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate SKU")
    parser = ReadFilters(rows)
    answers: dict[str, dict[str, Row]] = {i["id"]: {} for i in items}
    for reverse in [False, True]:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        try:
            products = list(reversed(rows)) if reverse else rows
            async with engine.begin() as conn:
                await conn.run_sync(cast(Table, ProductRow.__table__).create)
                await conn.run_sync(FACT.create)
                await conn.execute(
                    cast(Table, ProductRow.__table__).insert(), [columns(r) for r in products]
                )
                await conn.execute(
                    FACT.insert(), [{k: r[k] for k in ("sku", "family", "attrs")} for r in products]
                )
            async with AsyncSession(engine, autoflush=False) as db:
                for iteration in range(1 if reverse else repeats + 1):
                    for i, item in enumerate(items):
                        shift = (i + iteration) % len(METHODS)
                        for method in METHODS[shift:] + METHODS[:shift]:
                            start = time.perf_counter_ns()
                            result = await execute(db, parser, method, item["args"])
                            elapsed = round((time.perf_counter_ns() - start) / 1e6, 4)
                            runs = answers[item["id"]]
                            if reverse:
                                scores = grade(lookup, item["gold"], result)
                                runs[method].update(
                                    reversed_skus=result.skus,
                                    reversed_complete=scores["complete"],
                                    unstable=result.skus != runs[method]["skus"],
                                )
                            elif iteration == 0:
                                runs[method] = {**grade(lookup, item["gold"], result), "ms": []}
                            else:
                                if runs[method]["skus"] != result.skus:
                                    raise AssertionError("unstable within fixed catalog")
                                runs[method]["ms"].append(elapsed)
        finally:
            await engine.dispose()
    return answers


def summary(records: dict[str, dict[str, Row]], method: str) -> Row:
    runs = [values[method] for values in records.values()]
    possible = [r for r in runs if r["available"]]
    ambiguous = [r for r in runs if r["needs_clarification"]]
    empty = [r for r in runs if not r["available"] and not r["needs_clarification"]]
    spread = [r for r in runs if r["family_target"] > 1]
    ms = sorted(t for r in runs for t in r["ms"])
    violations_per_task = Counter(
        v for r in runs for v in {x for labels in r["violations"].values() for x in labels}
    )
    return dict(
        n=len(runs),
        pass_count=sum(r["complete"] for r in runs),
        n_possible=len(possible),
        filled=sum(r["complete"] for r in possible),
        any_valid=sum(r["valid"] > 0 for r in possible),
        silence=sum(not r["skus"] for r in possible),
        n_empty=len(empty),
        correct_empty=sum(r["complete"] for r in empty),
        n_ambiguous=len(ambiguous),
        clarified=sum(r["complete"] for r in ambiguous),
        wrong_suggestion=sum(bool(r["violations"]) for r in runs),
        violations=dict(sorted(violations_per_task.items())),
        offered=sum(len(r["skus"]) for r in runs),
        valid=sum(r["valid"] for r in runs),
        loaded=sum(r["loaded"] for r in runs),
        n_diversity=len(spread),
        full_diversity=sum(r["complete"] and r["families"] == r["family_target"] for r in spread),
        family_count=sum(r["families"] for r in spread),
        extra_cents_on_complete_diverse=sum(r["extra_cents_if_complete"] or 0 for r in spread),
        order_sensitive=sum(r["unstable"] for r in runs),
        reversed_pass=sum(r["reversed_complete"] for r in runs),
        warm_ms_median=round(statistics.median(ms), 3),
        warm_ms_p95=ms[math.ceil(0.95 * len(ms)) - 1],
        failures=[key for key, value in records.items() if not value[method]["complete"]],
    )


async def run(splits: list[str], retail_db: Path | None, repeats: int) -> Row:
    rows: dict[str, list[Row]] = defaultdict(list)
    for row in load_rows("products"):
        rows[row["pool"]].append(row)
    if {"public", "base", "keyword"}.intersection(splits):
        if not retail_db:
            raise ValueError("public split needs --retail-db")
        rows["retail"] = public_products(retail_db)
    sources = [
        Path(__file__),
        *(DATA / f"catalog_{s}.jsonl" for s in ["products", *splits]),
        *(
            EVAL.parent / p
            for p in [
                "app/repositories/order_repository.py",
                "app/tools/product_tools.py",
                "app/repositories/product_recommendation.py",
            ]
        ),
    ]
    hashes = {p.name: digest(p) for p in sources}
    if {"public", "base", "keyword"}.intersection(splits):
        hashes["db.json"] = PUBLIC_SHA
    output: Row = {"hashes": hashes, "repeats": repeats, "pools": {}, "summary": {}, "records": {}}
    for name, products in rows.items():
        output["pools"][name] = {
            "variants": len(products),
            "families": len({p["family"] for p in products}),
            "stocked": sum(p["inventory"] > 0 for p in products),
        }
    for split in splits:
        tasks = load_rows(split)
        if len({t["id"] for t in tasks}) != len(tasks):
            raise ValueError("duplicate id")
        results: dict[str, dict[str, Row]] = {}
        for pool in sorted({t["pool"] for t in tasks}):
            records = await replay(rows[pool], [t for t in tasks if t["pool"] == pool], repeats)
            results.update(records)
        output["records"][split] = results
        output["summary"][split] = {method: summary(results, method) for method in METHODS}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--retail-db", type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["dev", "open", "public", "base", "blind", "fresh", "keyword"],
        default=["dev", "open"],
    )
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--report", type=str)
    args = parser.parse_args()
    outcome = asyncio.run(run(args.splits, args.retail_db, args.repeats))
    if args.report:
        if not re.fullmatch(r"catalog[a-zA-Z0-9_-]*\.json", args.report):
            parser.error("catalog*.json file name required")
        dest = EVAL / "reports" / "persistent" / args.report
        with dest.open("x", encoding="utf-8") as f:
            json.dump(outcome, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
    print(outcome["pools"])
    for name, scores in outcome["summary"].items():
        print(
            name,
            "pass/n, possible filled/n, wrong suggestions, violations, order-sensitive, p95 ms",
        )
        for method, d in scores.items():
            print(
                method,
                d["pass_count"],
                d["n"],
                d["filled"],
                d["n_possible"],
                d["wrong_suggestion"],
                d["violations"],
                d["order_sensitive"],
                d["warm_ms_p95"],
            )
        print("facets failures", scores["facets"]["failures"])
        print("spoken failures", scores["spoken"]["failures"])
        print("production failures", scores["production"]["failures"])


if __name__ == "__main__":
    main()
