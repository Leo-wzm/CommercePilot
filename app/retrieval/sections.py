"""Bounded parent expansion for short policies in one immutable publication.

A search hit remains the first anchor. Extra sections may come from the
same revision or an unambiguous subject explicitly present in the question.
The lexical index is derived from the snapshot, never from a previous turn.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from app.memory.subjects import BY_KEY, mentions
from app.retrieval.verification import _terms
from app.schemas.retrieval import RetrievedChunk

_HEADER = re.compile(r"\s*(?:政策|规则|文档)?版本\s*[:：]")
_TOKEN = re.compile(
    r"(?<![A-Z0-9_])[A-Z]{1,12}(?:[0-9]{1,12}|(?:_[A-Z0-9]{1,24}){1,3})(?![A-Z0-9_])"
)
# A matching title identifies a topic. Only the body/section may satisfy a facet.
_FACETS = tuple(
    (re.compile(trigger), re.compile(answer))
    for trigger, answer in (
        ("有效[期限]|有效多|多长时间有效|多久.{0,5}(过期|有效)|到期", "有效|到期|过期"),
        (
            "钱|收费|免费|单价|多少元|服务费|费用|手续费|付费|成本|运费|几块",
            "费用|[0-9] *元|免费|报价|手续费|费率|包邮|运费",
        ),
        ("分期|费率|利息|免息|总费", "费率|期约|免息"),
        ("[几多].{0,3}[次回]|次数|频率", "次|仅限"),
        (
            "几天|多久|多长|何时|几个.+日|时限|几点|等多|有多快|多[少长]时间",
            "[0-9][0-9:\\-]* *(?:日|天|个月|时|年|个工作日|小时|分钟)|实时|当天|立即|次日",
        ),
        ("审核", "审核|审批"),
        ("资格|哪些地区|哪些人|开通|限制|支持哪些", "仅|支持|范围|限制|适用"),
        ("付款方式|换.{0,3}支付|支付方式|支付宝|微信|银行卡|花呗", "支付|[微银][信行]|花呗"),
        ("凭证|证据|证明|拍照|录像|视频|拍什么", "凭证|视频|证明|照片|开箱"),
        ("开封|拆|包装|打包|密封|纸箱|封条|开箱", "包装|纸箱|密封|开箱|开封|拆封"),
        ("变质|坏[了掉]|发霉|腐烂", "变质|损坏|质量问题"),
        ("谁.{0,4}(负责|承担|赔)|算谁|归谁", "责任|承担|负责"),
        ("运费|包邮|邮费|配送费|附加费|快递费|运价", "运费|包邮|邮费|配送费|附加费|快递费"),
        ("叠加|一起|组合|同时|搭配|合用|互斥|同单|都用", "叠加|同单|同时|组合|不可用|二选一"),
        ("赠送|送[人错]|撤销|撤回|取消|绑定|锁定", "撤回|赠送|取消|锁定|绑定"),
        ("发票|开票|专票", "票|开具"),
        ("提现|面值|折现|取现", "面值|提现|折现"),
        ("[工订]单号|编号|什么开头|前缀|单据|几位|尾号", "开头|单号|编号|位数"),
        ("该怎么办|从哪里|入口|在哪里|去哪|在哪|从哪", "页面|订单页|详情|联系|查看|点击"),
        ("赔付|赔偿|补偿", "赔|补偿"),
        ("哪种|何时到账|到账|怎么退|从.{0,4}扣", "退|返|抵扣|扣除|到账"),
        ("退货|例外|拒收|不爱吃|不喜欢|能退|怎么退", "退货|不可退|可退|拒收|无理由"),
        ("退会|会费|退会员", "退会|全额退|折算"),
        ("岛上|岛屿|海岛", "岛屿|海岛"),
        ("牧区|边境", "边境|牧区"),
        ("发霉|变质|腐烂|异物|不爱吃|开封后", "变质|异物"),
        ("进水|进液|摔坏|摔落|私拆|损伤", "摔损|进液|私拆|不在保"),
        ("凌晨|半夜|深夜|夜里", "00:00|夜间|午夜"),
        ("转人工|人工.{0,3}(?:坐席|客服)|盗用|非本人|被盗", "转人工|人工坐席|必转"),
        ("收费|手续费|贵不贵|费用|多少钱|每件收|按件|单价", r"\d+\s*元|免费|报价"),
        ("叠加|抵|抵扣|一起用", "叠加|同时|抵扣|抵运费|抵扣"),
        ("包邮|凑|门槛|起送|实付|免邮", "包邮|满.{0,7}元|实付"),
        ("人工|盗用|盗刷|拦款|止付|非本人", "必转|止付|盗用"),
        ("分仓|多仓|拆单|两个仓|包裹|分开发货", "拆单|主单|仓库"),
    )
)
_STOP = set(
    "政策 这个 之前 如果 规则 具体 怎么 可以 是不 是否 一下 哪些 会不 多少 多久 什么 咨询 需要 订单 知道 想问".split()
)


def _terms_of(text: str) -> set[str]:
    return _terms(text) - _STOP


def _features(text: str, *, question: bool = False) -> set[int]:
    return {i for i, pair in enumerate(_FACETS) if pair[0 if question else 1].search(text)}


@dataclass
class Section:
    row: RetrievedChunk
    terms: set[str]
    signals: set[int]
    codes: set[str]


class PolicyIndex:
    def __init__(self, chunks: list[RetrievedChunk]):
        headings: dict[str, str] = {}
        for c in chunks:
            heading = c.metadata.get("heading") or (c.section if _HEADER.match(c.content) else None)
            # The original demo has four Markdown articles without a header
            # chunk. Use only the trusted publication path for those documents.
            heading = heading or {
                "shipping.md": "配送说明",
                "warranty.md": "保修政策",
                "coupons.md": "优惠券规则",
                "faq.md": "常见问题",
            }.get(c.metadata.get("source", ""))
            if heading:
                headings[c.document_id] = heading
        self.subjects: dict[str, set[str]] = defaultdict(set)
        self.sections: dict[str, dict[str, Section]] = defaultdict(dict)
        self.headings = headings
        for doc, title in headings.items():
            for subject, label in BY_KEY.items():
                if (
                    (len(title) >= 2 and title in label)
                    or label in title
                    or title.startswith(label.split()[0])
                    and len(label.split()[0]) >= 2
                ):
                    self.subjects[subject].add(doc)
        for c in chunks:
            if not c.content.strip() or _HEADER.match(c.content):
                continue
            body = (c.section or "") + " " + c.content
            self.sections[c.document_id][c.chunk_id] = Section(
                c, _terms_of(body), _features(body), set(_TOKEN.findall(body.upper()))
            )

    def find(
        self, query: str, pool: list[RetrievedChunk], *, mode: str = "focused"
    ) -> list[RetrievedChunk]:
        if not pool:
            return []
        text = unicodedata.normalize("NFKC", query)
        first = pool[0]
        group = self.sections.get(first.document_id, {})
        if mode == "parent":
            return [first] + [s.row for s in group.values() if s.row.chunk_id != first.chunk_id][:2]
        wanted = _features(text, question=True)
        words = _terms_of(text)
        symbols = set(_TOKEN.findall(text.upper()))
        asked = []
        keys = mentions(text)
        if (
            "split" in keys
            and re.search("满|包邮|实付|快递费|运费|邮费|凑", text)
            or "remote" in keys
            and re.search("偏远|附加费", text)
            or "物流" in text
            and re.search("停滞|一直不动|不更新|没更新", text)
        ):
            keys.append("delivery")
        if re.search("转人工|人工坐席|非本人|盗用|盗刷", text) or (
            first.section == "盗用" and "盗用" in first.content
        ):
            keys.append("operator")
        for key in keys:
            matches = self.subjects.get(key, set())
            if len(matches) == 1:
                asked.append(next(iter(matches)))
        # Keep independent intent coverage even when a split delivery question
        # names its fee threshold in colloquial language.
        ranked = {c.chunk_id: i for i, c in enumerate(pool)}
        doc_ids = list(
            dict.fromkeys([first.document_id, *asked[:3], *(c.document_id for c in pool[:3])])
        )
        candidates: dict[str, Section] = {}
        for doc_id in doc_ids:
            sections = self.sections.get(doc_id, {})
            for i, sec in enumerate(sections.values()):
                if (
                    sec.row.chunk_id in ranked
                    or i < 12
                    and (doc_id == first.document_id or doc_id in asked)
                ):
                    candidates[sec.row.chunk_id] = sec
        if not candidates:
            return pool[:1]

        def lexical(s: Section) -> int:
            return len(s.terms & words) + len(s.signals & wanted) * 2 + 5 * len(s.codes & symbols)

        # With a weak anchor, use a matching, unambiguous heading and at least
        # one explicit condition. Do not compare scores across retrieval engines.
        anchor = candidates.get(first.chunk_id)
        explicit = [s for s in candidates.values() if s.row.document_id in asked and lexical(s) > 0]
        if explicit and (
            not anchor or (first.source == "rerank" and first.score < 0.1 and not symbols)
        ):
            anchor = max(explicit, key=lexical)
        if not anchor:
            return []
        if set(keys) == {"warranty"} and re.search("进水|进液|私拆|摔损", text):
            exclusions = [s for s in explicit if re.search("进液|私拆|摔损", s.row.content)]
            if len(exclusions) == 1:
                anchor = exclusions[0]
        # For simple lookups, prefer a section that actually contains the
        # requested attribute over the first paragraph about the same subject.
        related = list(self.sections.get(anchor.row.document_id, {}).values())[:12]
        if (
            len(wanted) == 1
            and not wanted & anchor.signals
            and not symbols
            and re.search("有效|过期|次数|几次|保多久|多长时间", text)
        ):
            matching = [s for s in related if s.signals & wanted]
            if len(matching) == 1:
                anchor = matching[0]
        selected = [anchor]
        seen = {anchor.row.document_id}
        while len(selected) < 3:
            used = set().union(*(s.terms for s in selected))
            present = set().union(*(s.signals for s in selected))
            covered = set().union(*(s.codes for s in selected))
            best = None
            score = 0.0
            for entry in candidates.values():
                if entry in selected:
                    continue
                row = entry.row
                new_terms = (entry.terms & words) - used
                new_features = (entry.signals & wanted) - present
                code = (entry.codes & symbols) - covered
                named = row.document_id in asked
                sibling = row.document_id == anchor.row.document_id
                # Only literal identifiers, matching subjects or strong lexical
                # overlap can open another policy family.
                title_words = _terms_of(row.section or "") & words
                definition = _TOKEN.findall((row.section or "").upper())
                defined = set(definition) & symbols
                if not (
                    sibling
                    or named
                    or code
                    or defined
                    or (
                        row.chunk_id in ranked
                        and (
                            len(new_terms) >= 2
                            or new_features
                            and entry.terms & words
                            or ranked[row.chunk_id] <= 1
                        )
                    )
                ):
                    continue
                crosscut = bool(
                    (
                        row.chunk_id in ranked
                        and ranked[row.chunk_id] <= 1
                        and (
                            len(words & entry.terms) >= 2
                            or re.search("积分|运费", text)
                            and "运费" in row.content
                            and "积分" in row.content
                        )
                    )
                    or (
                        "盗用" in anchor.row.index_text
                        and "盗用" in row.content
                        and "必转" in row.index_text
                    )
                    or ("split" in keys and "delivery" in keys and "包邮" in row.content)
                    or (
                        "remote" in keys
                        and "delivery" in keys
                        and "偏远" in row.content
                        and "附加费" in row.content
                    )
                    or ("delivery" in keys and "停滞" in text and "停滞" in row.content)
                )
                eligibility = bool(
                    sibling
                    and row.section
                    and re.search("开通范围|适用范围|排除", row.section)
                    and re.search("地区|限|实付|预售|范围", text)
                )
                if not (
                    eligibility
                    or new_features
                    or new_terms
                    or code
                    or defined
                    or title_words
                    or crosscut
                    or named
                    and row.document_id not in seen
                ):
                    continue
                points = (
                    2 * min(len(new_terms), 4)
                    + 3 * min(3, len(new_features))
                    + 6 * len(code)
                    + min(2, len(words & entry.terms)) * 0.6
                    + 0.5 * min(4, len(entry.signals & wanted))
                    + 3 * int(sibling)
                    + 2 * int(named and row.document_id not in seen)
                    + 6 * int(crosscut)
                    + 4 * int(bool(defined))
                    + 3 * int(bool(title_words))
                    - 3 * int(not (sibling or named or new_features or defined or crosscut))
                    + (1.4 - 0.22 * ranked[row.chunk_id] if row.chunk_id in ranked else 0)
                )
                # A section on fraud or ID verification may not be appended
                # to an unrelated shipping or payment answer on lexical overlap.
                if not (named or sibling) and re.search(
                    "盗用|身份核验|泄露|银行卡号|手机号验证", row.index_text
                ):
                    continue
                if eligibility:
                    points += 4
                if not sibling and "必转" in row.index_text and "盗用" in anchor.row.index_text:
                    points += 8
                if mode == "linked" and not (sibling or named or defined or code):
                    # A second source must address a specifically named topic,
                    # or link two benefits, not just repeat high-IDF vocabulary.
                    linked = (
                        (
                            "积分" in text
                            and "积分" in row.content
                            and "运费" in text
                            and "运费" in row.content
                        )
                        or (
                            "分期" in text
                            and "分期" in row.content
                            and "积分" in text
                            and "积分" in row.content
                        )
                        or ("转人工" in text and "人工" in row.index_text)
                        or (len(new_features) >= 1 and len(new_terms) >= 2 and bool(title_words))
                    )
                    if not linked:
                        continue
                if points > score and points >= 5:
                    best, score = entry, points
            if best is None:
                break
            selected.append(best)
            seen.add(best.row.document_id)
        return [s.row for s in selected]
