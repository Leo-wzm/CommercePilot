"""Find statements about the current merchandise before extracting return evidence.

The extracted text is temporary. Only typed reasons can reach a service case.
A second clause about a coupon, address or another store cannot amend proof.
"""

from __future__ import annotations

import re

_AUXILIARY = re.compile(
    r"优惠券|折扣券|券面|礼品券|购物券|运费券|兑换码|这(?:张)?券|[的张个]券|会员卡|积分卡|"
    r"地址|联系方式|收件人|取件码|发票|付款方式|支付方式|支付密码|银行卡|信用卡|"
    r"物流单号|快递单号|优惠码|物流标签|电子券|广告牌|宣传(?:海报|单)|广告文案|宣传页"
)
_ELSEWHERE = re.compile(
    r"(?:另[一外]?(?:家|台|只|件|款|笔|个|张|份)|其他店|别的店|别家|隔壁|其他平台|另外买|"
    r"另一单|别人[的家]|同事|朋友(?:家|的|那)|室友|邻居|外卖|家里(?:的)?旧|我家(?:的)?旧|"
    r"(?:跟|和|与)(?:这|本).{0,6}无关)"
)
_ITEM = re.compile(
    r"商品|货品|产品|本体|物品|实物|定制(?:品|杯|商品)|货物|杯子|保温杯|衣服|鞋子|耳机|包裹|"
    r"包装|吊牌|充电线|耳塞套|配件|机器|外壳|屏幕|本机|电脑|手机(?!号)|SKU[-_]",
    re.I,
)
_PART = re.compile(r"[，,。；;!！\n]+|(?=而且|并且|但是|不过|另外|还有这|其实是)")
_NOT_FACT = re.compile(
    r"(?:没(?:有)?说|并(?:没|未)说|不曾说|并非说|从未说|没讲|没提|从未提|假如|假设|万一|如果|要是|举例|比如说|如果说|假定|按规定|询问一下|有人说|网上说|"
    r"若是|据说|一般情况下|会不会|是不是|是否|有没有|应该是|可能是|好像是|[“「])"
)
_INSTRUCTION = re.compile(
    r"(?:别|不要|不再|不(?:能|要)再|不用|不能|不许|没法|严禁|禁止|不想)(?:继续|再|再去)?(?:使用|用|激活|洗|拆封|拆开)(?:了|过)?"
)
_ELLIPSIS = re.compile(
    r"^(?:我|我这次|今天|之前|刚才|我已经|已经|我之前|刚刚|我还|也|还|就|它|再|没|已|我又|又|都)*(?:用了|用过|使用了|使用过|不能用|不能再用|已经使用|没用过|不再用|再用|之前用)"
)
_CN = re.compile(
    r"(?:刚刚?|我刚才)?(?:更正|改口|我说错|我刚才说错|是我弄错|我弄错|说错|我确认|其实|我发现)(?:了|下|一下|吧|哦)*$"
)


def merchandise_text(text: str) -> str:
    """Do not merge a predicate from a non-product topic into a return reason."""
    clean = re.sub(r"（上下文对象：[^）]*）", "", text)
    parts = [p.strip() for p in _PART.split(clean) if p.strip()]
    product = []
    was_other = False
    for i, part in enumerate(parts):
        if (
            _CN.fullmatch(part)
            and i + 1 < len(parts)
            and (_ELSEWHERE.search(parts[i + 1]) or _AUXILIARY.search(parts[i + 1]))
        ):
            continue
        if _ELSEWHERE.search(part) or _NOT_FACT.search(part):
            was_other = True
            continue
        if was_other and _ELLIPSIS.search(part):
            continue
        aux = _AUXILIARY.search(part)
        item = _ITEM.search(part)
        if aux:
            if not item:
                was_other = True
                continue
            if item.start() < aux.start():
                part = part[: aux.start()]
                # "这个杯子我用了优惠券" describes a coupon, not the cup.
                part = re.sub(r"(?:使用|用)(?:了|过)(?:一张|一份|这张|那张|一次)?$", "", part)
            else:
                part = part[item.start() :]
        was_other = False
        # A negated item predicate is not positive evidence; keep double
        # negatives as an explicit adverse condition for manual verification.
        part = re.sub(r"(?:并非|不是)(?:没|没有|未)(?:用过|用|使用|拆封|打开)", "不是未用", part)
        if re.search(
            r"(?:并非|不是)(?:(?:这|那)(?:个|只|一?件)?)?(?:商品|产品|实物|杯子|保温杯|耳机|衣服|鞋子|它|我|我把|我已经)?(?:已经|已)?(?:用过|使用过|拆封了|已用过|开封了|激活了|破损|坏了|少配件|缺配件)",
            part,
        ):
            continue
        part = re.sub(
            r"(?:并没有|并未|没有|未|没)(?:发生|出现|发现|存在|任何|明显)?(?:缺配件|配件缺失|破损|损坏|损坏了|漏印|错发|图案颠倒)",
            "",
            part,
        )
        product.append(_INSTRUCTION.sub("", part))
    return "，".join(product)
