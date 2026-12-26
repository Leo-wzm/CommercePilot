"""Finite support obligations for retail policy questions.

A trigger describes what evidence to look for, never its value. Only the
pinned publication may contribute text. The search is a single bounded
second pass over the short list of sections indexed by obligation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.agents.nodes.policy_gaps import missing_fields
from app.retrieval.sections import PolicyIndex
from app.schemas.retrieval import RetrievedChunk


@dataclass(frozen=True)
class Obligation:
    name: str
    when: tuple[str, ...]
    section: str
    body: str
    replace: str = ""

    def requested(self, text: str) -> bool:
        return all(re.search(t, text, re.I) for t in self.when)

    def fits(self, c: RetrievedChunk) -> bool:
        return bool(
            re.search(self.section, c.section or "") and re.search(self.body, c.content, re.I)
        )


# The exception to a broad entitlement takes priority over its default period.
# If a publication removes the exception, do not infer it from this table.
OBLIGATIONS = (
    Obligation(
        "价保适用范围",
        (
            "价保|保价|同款.{0,7}降价|降价.{0,6}补差",
            "定[制做]|秒杀|跨境|海淘|直播|礼品卡|预售|会员|PLUS|定金",
        ),
        "排除|例外|限制|范围",
        "价保|保价",
        "周期",
    ),
    Obligation(
        "跨境退换与运费",
        ("跨境|海外购|海淘", "退|售后|质量|故障|坏|无理由"),
        "售后|退换",
        "跨境|保税仓",
    ),
    Obligation(
        "投诉及争议的人工接管",
        (
            "盗用|盗刷|非本人|被人拿|投诉|争议",
            "机器人|坐席|人工|自助|接手|没结|未结|未完|闭环|没处理",
        ),
        "必转|转人工",
        "盗用|投诉|争议",
    ),
    Obligation(
        "包装破损与费用退还",
        ("礼盒|包装|打包|贺卡", "压|破|坏|受损|退费|能退|退.{0,3}费|退还|补寄"),
        "售后|破损",
        "包装费|包装材料",
    ),
    Obligation(
        "礼品包装费及开票",
        (
            "礼盒|包装|打包|贺卡",
            "[价费]格|多少钱|收费|每件|贺卡|专票|普票|开票|发票|几块|几元|字数",
        ),
        "费用|发票",
        "包装费|贺卡",
    ),
    Obligation(
        "尺码表测量标准",
        ("胸围|肩宽|腰围|衣长|袖长|尺码表", "[SML]|恤|多少|标准|厘米|cm|量"),
        "测量|尺码表",
        "胸围|肩宽|腰围|衣长",
    ),
    Obligation(
        "换货误差和运费",
        ("尺码|尺寸|胸围|肩宽|误差|量.{0,5}厘米", "邮费|换货|费用|负责|寄回|运费|来回|误差"),
        "误差|尺码",
        "运费|免费换",
    ),
    Obligation(
        "定制品的印刷质量",
        ("印错|漏印|印刷|色差|印反|印歪|图案|错字|印.{0,4}错", "定[制做]|文案|确认稿|印|质量"),
        "色差|印刷|质量",
        "漏印|印刷|图案",
    ),
    Obligation(
        "库存预占与未付取消",
        (
            "没付|未付|未支付|忘.{0,5}付|没来得及付|没付款|提交|预占|还没.{0,4}付",
            "留|多久|锁|保|库存|自动|取消",
        ),
        "支付|库存",
        "自动取消.*预占|未支付.*库存",
    ),
    Obligation(
        "已付与未付的促销价",
        ("活动|促销|返场|大促", "结束|过了|来不及|过期|错过", "付|结算"),
        "返场|结束|结算",
        "支付|结算",
    ),
    Obligation(
        "冷链验收凭证",
        ("生鲜|冷链", "凭证|视频|开箱|当场|验收|证明|上报|举证"),
        "拆封|凭证|签收",
        "冷链.*视频|生鲜.*视频",
    ),
    Obligation(
        "分仓订单运费",
        ("拆单|拆成|两个仓|两仓|分仓|多仓|不同仓", "邮费|运费|包邮|满额|两趟"),
        "多仓|拆单",
        "运费",
    ),
    Obligation(
        "未发货子单的取消",
        ("拆单|拆成|两个仓|两仓|分仓|多仓|子单|部分发货", "取消|撤销|不要了|不想要"),
        "部分发货|拆单",
        "取消",
    ),
    Obligation(
        "促销叠券例外",
        ("店铺券|平台券|SHOP50", "大促|活动|店铺券|SHOP50", "用|同时|一起|叠|选|搭"),
        "大促|促销",
        "平台券",
    ),
    Obligation(
        "秒杀可用券种", ("秒杀", "优惠券|券|SHIP0|NEW10|SHOP50|免邮"), "秒杀", "券|SHIP0|NEW10"
    ),
    Obligation(
        "会员运费券同单组合",
        ("PLUS|会员", "NEW10|新客券", "同|叠|合|一起|搭|都|共"),
        "叠加|同单",
        "NEW10.*运费|运费.*NEW10",
    ),
    Obligation(
        "赠礼撤回及密钥锁定",
        ("礼品卡|礼卡|卡密", "错|撤|锁|转赠|送人|送出去"),
        "绑定|撤回|错误",
        "卡密|锁定",
    ),
    Obligation(
        "礼品卡期限与限制",
        ("礼品卡|礼卡", "有效|过期|用多久|面值|提现|取现|兑换现金|多长时间"),
        "面值|期限",
        "有效|过期|提现",
    ),
    Obligation(
        "回呼时效与号码",
        ("回呼|回拨|回电", "排队|等|电话|打|来电|号码|时间|多久"),
        "排队|回呼",
        "回呼|回电",
    ),
    Obligation(
        "改派的限制",
        ("改派|改地址|换地址|修改.{0,4}地址", "运单|已发货|拦截|揽收|跨省|同城|发出"),
        "揽收|改派",
        "改派",
    ),
    Obligation(
        "上门取件费用",
        ("取件|上门收", "运费|收费|钱|扣|费用|免费|承担|付|退费"),
        "费用|取件费",
        "取件费|取件免费",
    ),
    Obligation(
        "退款时效和渠道",
        ("退款|退回|退钱", "到账|银行卡|微信|支付宝|原路", "时间|多久|到账|几天|小时|快|何时"),
        "原路|到账",
        "退款.*原路|银行卡",
    ),
    Obligation(
        "专票可开金额",
        ("专票|增值税", "抵扣|运费|礼品卡|[优折]惠券|实付|票额|商品款"),
        "不可开|限制|金额",
        "专票",
    ),
    Obligation(
        "定制品券与积分限制",
        ("定[制做]|刻[字名]|印字", "新客券|品类券|NEW10|积分|抵扣"),
        "券|抵扣",
        "定制.*积分|定做.*积分",
    ),
)
_VERSION = re.compile(
    r"(?:政策|规则|文档)?版本\s*[:：]\s*(20\d\d)[./-](1[012]|0?[1-9])(?:[-.]?[vV](\d+))?"
)
_YEAR = re.compile(
    r"(?<!\d)(20\d\d)(?:\s*年|[-./])\s*(?:(初|底|末|上半年|下半年|[春冬秋夏]季)|([零一二三四五六七八九十\d]{1,2})\s*(?:月份?|[./-]|(?=版)))?"
)
_MONTHS = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二")
_CURRENT = re.compile(
    "按.{0,10}(?:现有|现行|当前|现在|通用|最新|一般)|问.{0,6}(?:现在|通用|现行)|以.{0,4}(?:现在|现行|最新).{0,4}为准|目前.{0,3}(?:规则|规定)"
)
_EVENT = re.compile(
    "双十一|双十二|黑五|春节|元旦|年货节|618|六一八|五一|国庆|中秋|圣诞|端午|会员日|暑假|寒假"
)
_AMBIGUOUS = re.compile(
    "去年|前年|上一版|过去那版|老版|旧版|历史版|原版|上季度|当年|上个月|下一版|下个季度|之前版本|未来|明年"
)


def period_gap(text: str, versions: set[tuple[int, int, int]], evidence: str) -> str | None:
    if _CURRENT.search(text):
        return None
    event = _EVENT.search(text)
    match = _YEAR.search(text)
    indication = re.search(
        "政策|当[时年]|版|专场|那场|那天|规则|条款|按.{0,8}年|旧账|那会|那[个一]?[轮期]|标准|公告|试行|限时|细则|那[一]?次|那时候|专场",
        text,
    )
    # Explicit dates can qualify a fee or a deadline without the noun "policy".
    # "2021年购买，按现行规则…" is covered by the _CURRENT exception above.
    dated_terms = re.search(
        r"运费|起送|免邮|包邮|手续费|费用|费率|积分|折扣|折[扣价]|退换|退货|退款|换货|质保|保修|开票|[发到]货|时效|天数|要多久",
        text,
    )
    if match and (indication or dated_terms):
        year = int(match[1])
        month = match[3]
        n = (
            _MONTHS.index(month) + 1
            if month in _MONTHS
            else int(month)
            if month and month.isdigit()
            else None
        )
        rev = re.search(r"(?i)(?<![A-Za-z])v(\d{1,4})(?![A-Za-z0-9])", text)
        if (
            match[2]
            or not versions
            or not all(
                y == year and (n is None or n == m) and (not rev or v == int(rev[1]))
                for y, m, v in versions
            )
        ):
            period = (
                f"{year}年" + (match[2] or (f"{n}月" if n else "")) + (event[0] if event else "")
            )
            return f"{period}指定版本的适用条件"
    if event and (
        indication
        or re.search(
            "补券|额外|假期|承诺|加码|[时限]段|这次|调整|例外|专属|提前|优先|延长|当天|那晚|当晚|单独|[收发]货|放假|[增减]免|[周末]班",
            text,
        )
    ):
        if event[0] not in evidence and not (
            match and versions and match[3] and not re.search("专场|返场", text)
        ):
            return event[0] + "专场的活动、时限或优惠规则"
    if not match and _AMBIGUOUS.search(text) and indication:
        return "所问旧版或未来版本的规定"
    return None


# A missing relation is a joint predicate. Evidence for its terms in two
# independent clauses never proves an exception, entitlement or calculation.
_RELATIONS = (
    (
        (
            "退款|退回|退货|只退|怎么退",
            "部分|一件|一样|只退|其中|拆开|分摊",
            "礼品卡|优惠券|抵扣|退券",
        ),
        ("退款|退回|退货", "礼品卡|退券|优惠券", "部分|分摊|仅退"),
        "部分退款时的卡款分摊和优惠券返还方式",
    ),
    (
        ("订单|单子|取消", "退券|过期的?券|返券|退回.{0,4}券|券.{0,5}返还"),
        ("取消|退款", "券", "退回|退还|返还|恢复|有效期"),
        "取消或退款后的退券资格和有效期",
    ),
    (
        (
            "定[做制]|刻[名字]",
            "门槛|凑|计入|合计",
            "券",
            "普通|混|一起买|计入|算进|算入|商品款合计",
        ),
        ("定制", "门槛|凑单|计入"),
        "混合订单中定制款是否计入用券门槛",
    ),
    (
        (
            "两仓|多仓|分仓|拆单|子单",
            "取消|撤销|退掉",
            "重算|补[交缴扣收]|再扣|再收|不够|没满|重新",
        ),
        ("取消|撤销", "重算|补扣|重新"),
        "取消子单后是否重算并补扣运费",
    ),
    (
        ("保修|质保|起保", "重[新置算]|再次|二次|延续|顺延|延长"),
        ("期限|[保质]修", "重新|重算|顺延|延长"),
        "维修或调整后保修时间是否重新起算",
    ),
    (
        ("银|戒指|改围", "再次|第二次|二次|再改", "费|钱"),
        ("改围", "再次|第二次|二次"),
        "再次改围的计费规则",
    ),
    (
        ("检测|维修|上门", "二次|再次|第二趟|两次|再来|合并|合起来", "费用|钱|收费|还收|抵|还得收"),
        ("检测|维修", "合并|叠加|再次|二次"),
        "多次上门的收费和合并抵扣条件",
    ),
    (
        ("回[电呼拨]|来电", "漏接|没接|未接|重拨|打几次|再打|打几回"),
        ("回呼|来电", "重拨|未接|再次|没接"),
        "电话未接后是否重拨、次数和间隔",
    ),
    (
        ("起算|开始算|从哪.{0,6}算|计时", "投诉|升级"),
        ("投诉", "起算|开始算|计时"),
        "投诉升级后的时效起算点",
    ),
    (
        ("解冻|恢复账号|解除冻结|解封", "账号|止付|盗|冻结"),
        ("解冻|恢复账号|解除冻结|解封",),
        "账号解冻的时间及核验材料",
    ),
    (
        ("补寄|补发|[二再]次寄|另寄|再.{0,7}寄", "运费|邮费|谁.{0,4}付|另收|寄费", "包装|礼盒"),
        ("包装|礼盒", "运费|邮费|包邮|免费寄"),
        "补寄包装材料的运费承担方",
    ),
    (
        ("视频|照片|文件", "格式|多大|压缩|分辨率|大小|时长|多长.{0,3}视频"),
        ("文件|视频|照片", "格式|大小|压缩|分辨率|MB|GB"),
        "上传凭证的文件格式、大小或时长限制",
    ),
    (
        ("货到付款|当面付", "刷卡|银行卡|现金|扫码|转账|微信|支付宝"),
        ("货到付款|签收时", "刷卡|银行卡|现金|扫码|转账|微信|支付宝"),
        "货到付款现场能否使用指定支付渠道",
    ),
    (
        (
            "安装|取件|维修",
            "改期|改约|重新预约|调[整到]|换.{0,3}时间|改.{0,4}时间|改.{0,3}周末|改.{0,3}日期",
        ),
        ("预约|上门", "改期|重约|重新预约|改约"),
        "上门服务的改期入口和额外收费",
    ),
    (
        ("补寄|补发|错发.{0,3}件", "进度|运单号|物流号|新单号|编号|开头"),
        ("补发|补寄|错发|漏发", "进度|运单号|物流号|编号"),
        "补寄进度查询入口及单号格式",
    ),
    (
        ("换货|换款|换过", "换了|前两次|跨款|跨尺码|算在哪|新款", "次数|第几次|算.{0,4}款"),
        ("换货", "归属|累计|跨款|跨尺码"),
        "换款或换码后换货次数如何归属",
    ),
    (
        ("赔付券|补偿券|FRESH20|COMP10", "同单|一起|一块|同时|合用|叠|共用", "生鲜|投诉|补偿|变质"),
        ("券", "叠加|同时|同单|一起|共用"),
        "不同补偿券能否同单叠加使用",
    ),
    (
        ("补税|税款|关税|清关", "退税|退还|退款|能退|退吗|退回"),
        ("税", "退税|退还|退回|退补税|退税款"),
        "税款能否退回及申请材料和渠道",
    ),
    (
        ("补印|自费|自行|自己|垫付", "报销|报[几多]|赔多少|补偿"),
        ("报销|垫付",),
        "自行处理费用的报销资格、材料和金额",
    ),
    (
        ("监控|录像", "丢件|驿站|物流|门店|柜机|丢失"),
        ("监控|录像",),
        "监控录像的调取要求及保存时间",
    ),
    (
        ("肩宽|腰围|衣长|袖长", "标准|误差|厘米|尺码|公分"),
        ("肩宽|腰围|衣长|袖长",),
        "对应尺码的测量基准和误差",
    ),
    (
        (
            "周末|星期[天日六]|法定假日|节假日",
            "照常|加班|收费|上班|工作日|休息|[发派送]货|配送|安装|营业",
        ),
        ("周末|星期[天日六]|法定假日|节假日",),
        "周末或节假日的服务安排",
    ),
    (
        ("活动|专场|返场", "恢复|加码|延时|单独|几点|发几张|补券|退差额"),
        ("恢复|加码|延时|补券", "活动|专场"),
        "活动专场的额度、生效或恢复时间",
    ),
)


def _has(text: str, patterns: tuple[str, ...]) -> bool:
    return all(re.search(q, text, re.I) for q in patterns)


@dataclass(frozen=True)
class Support:
    clauses: list[RetrievedChunk]
    missing: tuple[str, ...]
    expanded: int
    obligations: int
    periods: dict[str, str]


class RetailScope:
    def __init__(self, bank: list[RetrievedChunk]):
        self.index = PolicyIndex(bank)
        self.by_id = {c.chunk_id: c for c in bank}
        if len(self.by_id) != len(bank):
            raise ValueError("ambiguous policy ids")
        self.by_document: dict[str, tuple[int, int, int]] = {}
        self.periods: dict[str, str] = {}
        for c in bank:
            stamp = _VERSION.match(c.content)
            if not stamp:
                continue
            date = (int(stamp[1]), int(stamp[2]), int(stamp[3] or 0))
            self.by_document[c.document_id] = date
            self.periods[c.document_id] = stamp[0]
        # Ambiguous aliases cannot add a clause that was not retrieved.
        self.links = {x: tuple(c for c in bank if x.fits(c)) for x in OBLIGATIONS}

    def resolve(
        self, query: str, pool: list[RetrievedChunk], *, extras: bool = True, gaps: bool = True
    ) -> Support:
        text = unicodedata.normalize("NFKC", query)
        if not pool or not all(c.chunk_id in self.by_id for c in pool):
            return Support([], ("可核对的完整政策",), 0, 0, {})
        linked = self.index.find(text, pool, mode="linked")
        obligations = [ob for ob in OBLIGATIONS if ob.requested(text)] if extras else []
        picks: dict[str, RetrievedChunk] = {}
        removed: set[str] = set()
        missing: list[str] = []
        for ob in obligations:
            matches = self.links[ob]
            chosen = [
                self.by_id[s.chunk_id]
                for s in (*linked, *pool)
                if self.by_id[s.chunk_id] in matches
            ]
            candidate = matches[0] if len(matches) == 1 else chosen[0] if chosen else None
            if candidate is None:
                missing.append(ob.name)
                continue
            picks[candidate.chunk_id] = candidate
            if ob.replace:
                removed.update(
                    c.chunk_id
                    for c in linked
                    if c.document_id == candidate.document_id
                    and c.section
                    and re.search(ob.replace, c.section)
                )
        priorities = [*picks.values(), *linked]
        # Avoid giving general domestic and cross-border return terms equal weight.
        if any("保税仓" in c.content and "跨境" in c.content for c in picks.values()):
            removed.update(
                c.chunk_id
                for c in linked
                if c.document_id not in {s.document_id for s in picks.values()}
                and re.search("质量问题|无理由|退货", c.content)
            )
        unique = list(dict.fromkeys(c.chunk_id for c in priorities if c.chunk_id not in removed))
        linked_ids = {c.chunk_id for c in linked}
        chosen_rows = [self.by_id[k] for k in unique[:4]]
        if len(picks) > 4:
            missing.append("本轮未能同时核实的多个条件")
        if gaps:
            content = [(c.section or "") + "\n" + c.content for c in chosen_rows]
            versions = {
                self.by_document[c.document_id]
                for c in chosen_rows
                if c.document_id in self.by_document
            }
            absent = period_gap(text, versions, "\n".join(content))
            if absent:
                missing.insert(0, absent)
            for trigger, need, label in _RELATIONS:
                if _has(text, trigger) and not any(_has(p, need) for p in content):
                    missing.append(label)
            # Dates are evaluated against actual version headers above. Reuse
            # only the independent field and code lookups from the first study.
            stripped = _AMBIGUOUS.sub("", _EVENT.sub("", _YEAR.sub("", text)))
            stripped = re.sub(
                "旧版|上一次|上一[轮版]|上次|以前的|当时|那天|上[个月季周回]|那[场轮]|下[次个]|周末|星期[六日]|法定假日|节假日",
                "",
                stripped,
            )
            for field in missing_fields(stripped, chosen_rows):
                if "指定历史版本" not in field and (
                    field != "再次发送或申请的间隔" or "补发" not in text
                ):
                    missing.append(field)
        return Support(
            chosen_rows,
            tuple(dict.fromkeys(missing))[:3] if gaps else (),
            sum(c.chunk_id not in linked_ids for c in chosen_rows),
            len(obligations),
            {
                c.document_id: self.periods[c.document_id]
                for c in chosen_rows
                if c.document_id in self.periods
            },
        )
