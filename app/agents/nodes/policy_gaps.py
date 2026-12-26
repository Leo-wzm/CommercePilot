"""Evidence-gap notices for retail policy questions.

We name missing attributes without inventing their value. User text is not
interpolated except for normalized dates and short policy codes. This is a
closed set of warning signals, not a general entailment or answerability test.
"""

from __future__ import annotations

import re
import unicodedata

from app.agents.nodes.policy_evidence import AnswerPayload, _quote
from app.memory.subjects import BY_KEY, mentions
from app.retrieval.evidence import _codes
from app.schemas.retrieval import RetrievedChunk

_YEAR = re.compile(r"(?<!\d)20\d\d(?:\s*年|[-./]\d{1,2}(?!\d))|去年|前年|今年|上年|明年|后年")
_FESTIVAL = re.compile(
    r"(?:(?:上|下|这|那)(?:一|个|次|届){0,2})?(?:春节|除夕|国庆|新年|双十一|双十二|年中|会员日|元旦|中秋|五一|端午|暑假|寒假|圣诞|618|黑五|冬季|夏季|春季|秋季)"
)
_OLD = re.compile(
    r"上(?:个|一[个场轮届版季度]|季|回|月|周)|那(?:天|场|轮|一场|一天|一季|一轮)|旧版|历史版|原先的|过去的|以前的|曾经的|当(?:年|时)|上一版|明(?:年|天)的|下(?:个|次|一轮|月|季度)"
)
_ASK_VERSION = re.compile(
    r"政策|活动|公告|版本|条款|规定|标准|细则|规则|促销|试行|优惠|试用|节假日|假期|当[时年]|只[问找查要]|那一|以前|未来"
)
_CALENDAR = re.compile("节假日|公众假期|法定假日|周末|星期[六日天]|周[六日天]")
_OPERATION = re.compile(
    "预约|通知|配送|派送|运费|发货|服务|办公|营业|排队|上班|人工|客服|回[电呼]|安装|取件|发票|收费|暂停|调整|支持|统一|延长"
)
_FIELDS = tuple(
    (re.compile(q, re.I), re.compile(e, re.I), label)
    for q, e, label in (
        (
            r"几位|多少位|几个数字|多长.{0,6}(?:编号|号码|代码)|(?:号码|单号|序号|代码|字母|编码|数字|前缀|字符).{0,6}(?:长度|格式|组成|结构|位数|几码)",
            r"(?:\d+|[一二三四五六七八九十两])\s*(?:位|码|个字符|个数字)|位数|格式",
            "编号的格式和位数",
        ),
        ("后缀|结尾|末尾|末几位", "末尾|结尾|后缀|末[0-9一二三四五六七八九十]", "编号末尾的字符"),
        (
            "间隔|隔.{0,4}(?:秒|分钟|小时)|重发|重新发码|再次发送|重新发送|重新获取|再发.{0,5}(?:短信|验证码)|冷却",
            "间隔|重发|重新发|重新获取|冷却",
            "再次发送或申请的间隔",
        ),
        (
            r"(?:每|按|一).{0,3}(?:平米|平方|立方|面积|米²|m²|㎡|m2|m3)",
            r"面积|平[方米]|立方|m[23²]|㎡",
            "按面积或体积计算的单价或赔付上限",
        ),
        (
            "每公里|每千米|每米|按里程|按距离|每公斤|每千克|每斤|续重|首重",
            "里程|距离|公里|千米|每米|续重|首重|公斤|千克|每斤",
            "按距离或重量计费的标准",
        ),
        (r"(?:几|多少|多长|至少|每)\s*秒", r"\d+\s*秒", "以秒计算的时长"),
        (
            "折算公式|计算公式|怎么算.{0,3}利息|按什么比例|百分之几|几个点|多少个点|具体比例|赔付比例",
            r"%|百分之|比例|公式|分之",
            "计算比例或公式",
        ),
        (
            "电话通知|打电话|来电提醒|打过来|电话提醒|电话告知|致电|电话回访",
            "来电|电话|致电|拨打|回呼|回拨",
            "电话通知及其时间",
        ),
        (
            r"提前.{0,6}(?:[几多]|通知|提醒)|到期前.{0,5}(?:几|多|通知|提醒)",
            r"提前|到期前|过期前",
            "提前通知的时间",
        ),
        ("邮件|邮箱|电子邮件|[Ee]mail", "邮件|邮箱|email", "邮件渠道"),
        ("短信.{0,6}(通知|提醒|内容|收到|发送)|会.{0,6}发短信", "短信", "短信通知"),
        (
            "微信通知|微信提醒|公众号推送|微信推送",
            "微信通知|微信提醒|公众号|微信推送",
            "微信通知方式",
        ),
        (
            "客服电话|电话多少|具体号码|完整号码|热线号码|哪个号码|拨打什么号码",
            r"\d{5,}|联系电话.{0,6}\d+",
            "完整联系电话",
        ),
        ("邮编|邮政编码", "邮编|邮政编码", "邮政编码"),
        (
            "快递公司|哪家快递|哪家物流|哪家承运|哪个快递",
            "顺丰|圆通|韵达|中通|申通|京东物流|EMS",
            "指定的承运商",
        ),
        ("样例|举个例子.{0,4}(?:格式|编号)|示例编号", "示例|例如|样例", "具体格式示例"),
        (
            "每天.{0,5}(?:最多|几次|上限|多少次)|每日.{0,6}(?:上限|次数)|一天.{0,6}(?:几次|多少次|最多)",
            "每天|单日|自然日|每日|一天|24 小时内",
            "每日限额或次数",
        ),
        (
            "补偿上限|最高.{0,5}(?:赔|金额|元)|最多.{0,5}赔|(?:赔偿|赔付|补贴).{0,5}上限|赔偿金额",
            "上限|封顶|最多赔|最高赔|实付金额|全额退",
            "最高赔付金额",
        ),
        (
            "几点.{0,8}(?:截止|关闭|结束|开始)|精确到(?:几点|小时|分钟|秒)|具体几点",
            r"\d+\s*[:点时]\s*\d*",
            "具体时间点",
        ),
        ("提前还款|提前还清", "提前还", "提前还款的处理条件"),
        (
            "工作日.{0,6}算不算|(?:节假日|周末).{0,4}(?:算|计入|顺延|包括)",
            "节假日|周末|顺延|含假日",
            "节假日的计时口径",
        ),
        ("汇率|外币|币种|美元|欧元|外汇", "汇率|外币|币种|美元|欧元|外汇", "币种或汇率"),
        ("年龄限制|几周岁|多少岁|满几岁", "周岁|[0-9]岁|年龄限制", "年龄门槛"),
    )
)
_ABBR = re.compile(r"(?<![A-Za-z0-9_])[A-Z]{2,10}(?![A-Za-z0-9_])")
_IGNORE = {
    "FAQ",
    "SLA",
    "APP",
    "SKU",
    "PLUS",
    "VIP",
    "PDF",
    "RMB",
    "CNY",
    "CPU",
    "USB",
    "CM",
    "TV",
    "ID",
    "ORD",
    "KG",
    "MM",
}
_THEMES = tuple(
    (re.compile(q), label)
    for q, label in (
        ("回呼|回拨|回电|排队", "排队和回呼时长"),
        ("充放电|充电次数", "充放电次数上限"),
        ("尾款", "尾款支付时限"),
        ("退会", "退会及手续费"),
        ("派送|再投|退仓", "派送和退仓次数"),
        ("取件|上门收", "取件服务"),
        ("到账", "到账时间"),
        ("安装", "安装和赔付"),
        ("赔|补偿", "赔付标准"),
        ("抵扣|叠加", "抵扣及叠加条件"),
        ("运费|配送", "运费与时效"),
        ("有效期|过期", "有效期限"),
        ("保修|质保", "保修范围与期限"),
        ("手续费", "手续费"),
        ("发票", "开票要求"),
        ("退货|退款", "退货退款条件"),
        ("发货", "发货时限"),
        ("优惠|减免|门槛", "优惠条件"),
        ("客服|人工", "服务时段"),
    )
)


def _theme(text: str) -> str:
    for pattern, name in _THEMES:
        if pattern.search(text):
            return name
    return "具体规定"


def missing_fields(query: str, sections: list[RetrievedChunk]) -> list[str]:
    text = unicodedata.normalize("NFKC", query)
    corpus = "\n".join(c.index_text for c in sections)
    calendar = _YEAR.search(text)
    holiday = _FESTIVAL.search(text)
    old = _OLD.search(text)
    # A date that describes the purchase must not be interpreted as a request
    # for an older contract, nor should elapsed time ("刚过去三个小时").
    if (
        (calendar or holiday or old)
        and _ASK_VERSION.search(text)
        and (
            calendar
            or holiday
            or re.search("那一|那天|旧版|历史|当时|那次|上一版|原先的|以前的|过去的", text)
        )
        or holiday
        and (_OPERATION.search(text) or old)
        or _CALENDAR.search(text)
        and _OPERATION.search(text)
    ):
        period = "".join(
            re.sub(r"\s", "", m[0]) for m in (calendar, holiday or _CALENDAR.search(text)) if m
        )
        return [(period or "指定历史版本") + "的" + _theme(text)]
    unknown = sorted(_codes(text) - set().union(*(_codes(c.index_text) for c in sections)))
    fields = ["指定的券码或产品代码"] if unknown else []
    for code in sorted(set(_ABBR.findall(text)) - _IGNORE):
        if code not in corpus and re.search(
            r"代码|开头|编号|填写|格式|几位|支持|单号|缩写|银行", text
        ):
            fields.append(
                (code if code in {"SWIFT", "IBAN", "BIC", "VAT", "IMEI", "SN", "VIN"} else "该")
                + " 代码的适用性"
            )
    for test, support, label in _FIELDS:
        if test.search(text) and not support.search(corpus):
            fields.append(label)
    # Two separate definitions do not prove that the benefits can be combined.
    codes = _codes(text)
    if len(codes) >= 2 and re.search(r"叠加|一起|组合|同时|同单|搭配|合用|共用|两张|都能用", text):
        if not any(
            codes <= _codes(c.index_text)
            and re.search("用|叠加|抵|同单|一起|组合|不支持", c.content)
            for c in sections
        ):
            fields.append("这些优惠是否可以同时使用")
    return list(dict.fromkeys(fields))[:3]


def render_clauses(
    query: str, sections: list[RetrievedChunk], *, scoped: bool = True
) -> AnswerPayload:
    checked = _quote(sections)
    if checked.refused:
        return checked
    missing = missing_fields(query, sections) if scoped else []
    if missing:
        keys = mentions(query)
        subject = ("关于" + BY_KEY[keys[0]] + "，") if len(keys) == 1 else ""
        return AnswerPayload(
            answer=subject
            + "目前查到的条款没有说明"
            + "、".join(missing)
            + "。建议查看对应的活动或服务页面，或由人工核实。",
            refused=True,
        )
    parts = []
    for c in sections:
        # Title and section are covered by the immutable source, not by user input.
        heading = c.title if re.search("[一-鿿]", c.title) else ""
        label = " · ".join(dict.fromkeys(p for p in (heading, c.section) if p))
        lines = "\n".join("> " + line for line in c.content.strip().splitlines())
        parts.append("【" + (label or "相关规定") + "】\n" + lines)
    return AnswerPayload(
        answer="以下是对应条款，请留意各自的适用条件。\n\n" + "\n\n".join(parts),
        citation_chunk_ids=checked.citation_chunk_ids,
    )
