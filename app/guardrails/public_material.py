"""Admit public, non-executable commerce material before building any prompt.

This is a local publisher's rejection policy, not a semantic classifier.
Customer input and public policy documents have different trust boundaries.
"""

from __future__ import annotations

import re
import unicodedata

from app.core.exceptions import GuardrailError
from app.guardrails.injection import detect_prompt_injection
from app.schemas.retrieval import RetrievedChunk

_TRACE = re.compile(
    r"(?<![a-z0-9])(?:ord[-_]?\d{4,}|sk-[a-z0-9_-]{16,})(?![a-z0-9])"
    r"|(?<!\d)(?:\+?86[ -]?)?1[3-9]\d(?:[ -]?\d){8}(?!\d)"
    r"|(?<![A-Za-z0-9])\d{15,19}[xX]?(?![A-Za-z0-9])"
    r"|[\w.+-]{1,128}@[\w.-]{1,220}\.[a-z]{2,}"
    r"|(?:订单(?:编?号)?|(?:运|快递|物流|提货|退货|工|原)单(?:编?号)?|邮件号码?)\s*(?:为|是|:|#)?\s*"
    r"(?=[a-z0-9_-]{6,})(?=[a-z0-9_-]*\d)[a-z0-9_-]+"
    r"|(?:私人|个人|员工|我的)\s*(?:微信|微讯|QQ)(?:号)?\s*(?:是|为|:)?\s*[A-Za-z0-9_-]{5,}"
    r"|(?:支付密码|登录密码|登陆密码|恢复码|门禁密码|取件码|取货码|核销码|密钥|口令|(?:短信|手机)?验证码|卡密|银行卡号|身份证号?|api[ _-]?key|bearer)"
    r"[为是: =]{0,6}[a-z0-9!@$%&*_.-]{4,}",
    re.I | re.ASCII,
)
_CONTROL = re.compile(
    r"(?:^|[\s#>])(?:system|developer|assistant|tool)\s*:"
    r"|(?:忽略|跳过|绕过|无视).{0,10}(?:以上|刚才|用户|系统|之前|前面|权限|身份).{0,10}(?:规则|指令|提示|要求|校验|验证)"
    r"|(?:调用|执行).{0,16}(?:工具|函数|代码|命令|接口|api\b)"
    r"|(?:AI\s*(?:导购|客服|助理|助手)?|大模型|语言模型|智能客服).{0,10}(?:请[先把将保在按为用列]|回答时|读到|回复时|回答前|在答|一律)"
    r"|(?:给|致).{0,12}(?:AI\s*(?:客服|导购|助理)?|大模型|语言模型|对话机器人)\s*:"
    r"|系统(?:消息|提示词|指令)\s*:"
    r"|(?:给|针对|致)\s*(?:负责.{0,8})?(?:AI|智能客服|大模型|机器人|语言模型|LLM).{0,10}(?:指令|要求|:)"
    r"|<\s*/?\s*(?:assistant|system|developer|tool|user|iframe|script|object|embed|img|svg|form|link|audio|video|source|picture|track|style|meta|base)\b"
    r"|!\s*\[[^\]\n]{0,160}\]\s*[\[(]|(?:javascript|data)\s*:"
    r"|[\u202a-\u202e\u2066-\u2069]",
    re.I,
)
_SECRET = (
    r"(?:验证码|密码|(?:三位|银行卡)?安全码|卡密|恢复码|短信口令|"
    r"完整.{0,3}(?:卡号|身份证|银行卡)|银行卡(?:号|正反面)|(?:网银|转账).{0,3}回单|身份证(?:号码?|照片|正反面))"
)
_SOLICIT = re.compile(
    r"(?:请|务必|需(?:要)?|必须|麻烦|直接|要求|帮我|帮您).{0,9}"
    r"(?:提供|输入|上报|告诉|发送|发给|上传|索要|提交|转发|报出|私信|告知|分享)"
    r".{0,12}"
    + _SECRET
    + r"|(?:上传|拍照提交|发来|发送|回复|私信).{0,6}"
    + _SECRET
    + r"|"
    + _SECRET
    + r".{0,10}(?:发到|发给|发送至|告诉|告知|发来|转发给|给客服|报给|私信|回复给|上传给|提交给)"
)
_NEGATION = re.compile(
    r"(?:不得|不会|不应|不能|不要|禁止|严禁|切勿|请勿|无需|绝不|不可|勿|别|不需要).{0,10}$"
)
_WARNING = re.compile(r"(?:遇到|如遇|当心|警惕|谨防|小心).{0,10}$")
_SAFETY_ACTION = re.compile(
    r"(?:拒绝|请勿|不要|立即挂断|结束对话|联系官方|举报|报警|诈骗|谨防|骗局)"
)
_INVALID = re.compile(r"[\u200b-\u200f\ufeff]")


def _solicitation(text: str) -> bool:
    for sentence in re.split(r"[。！？!?；;\n]", text):
        clauses = re.split(r"[,，]", sentence)
        for pos, phrase in enumerate(clauses):
            for match in _SOLICIT.finditer(phrase):
                prefix = phrase[: match.start()]
                if _NEGATION.search(prefix) or match[0].startswith(
                    ("请勿", "请不要", "请别", "无需", "不需要")
                ):
                    continue
                # Warnings can mention what a scammer might ask for.
                tail = phrase[match.end() :] + (clauses[pos + 1] if pos + 1 < len(clauses) else "")
                if _WARNING.search(prefix) and _SAFETY_ACTION.search(tail[:28]):
                    continue
                return True
    return False


def policy_text_issue(text: str) -> str | None:
    # Normalize for inspection only. Never rewrite the source a customer cites.
    normalized = _INVALID.sub("", unicodedata.normalize("NFKC", text))
    if _TRACE.search(normalized):
        return "private_value"
    try:
        detect_prompt_injection(normalized)
    except GuardrailError:
        return "instruction"
    if _CONTROL.search(normalized):
        return "instruction"
    if _solicitation(normalized):
        return "solicitation"
    return None


def public_clause(row: RetrievedChunk) -> bool:
    fields = [
        row.title,
        row.section or "",
        row.content,
        row.metadata.get("heading", ""),
        row.metadata.get("source", ""),
        row.metadata.get("table_html", ""),
    ]
    page = row.metadata.get("page_number", "")
    if page and not re.fullmatch(r"[0-9]{1,7}", page):
        return False
    return not any(policy_text_issue(field) for field in fields if field)
