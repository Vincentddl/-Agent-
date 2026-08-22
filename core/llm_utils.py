"""
LLM 返回内容解析工具 —— 被意图识别、记忆压缩、查询改写/重排、评测等模块共用。

为什么需要这一层：
  1. 返回结构不统一 —— 官方 SDK 返回 content block 列表，部分 Anthropic 兼容网关
     直接返回纯字符串或单个字典，调用方不应该为每种形态各写一遍解析。
  2. JSON 输出不可信 —— 即使 prompt 里写了"只返回 JSON"，模型仍可能包上 Markdown
     围栏、前面加一句解释、后面补充说明。这里统一做容错提取。

本模块只做纯解析，不发起任何网络请求，因此可以被单元测试直接覆盖。
"""
import json
import re
from typing import Any, Iterable, List, Type


# ── 文本提取 ──────────────────────────────────────────────────────────────────

def extract_text_content(content: Iterable[Any]) -> str:
    """
    从 Anthropic 风格的响应 content 中取出纯文本。

    兼容三种形态：
      - 纯字符串：部分兼容网关直接返回文本
      - 单个字典：取 text 或 content 字段
      - block 列表：官方 SDK 的标准结构，逐个取 text 类型的块

    多个文本块用换行拼接；tool_use、thinking 等非文本块会被跳过。
    """
    # 形态 1：已经是字符串，原样返回。
    if isinstance(content, str):
        return content

    # 形态 2：单个字典，text 和 content 两个字段名都兜住。
    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        return text if isinstance(text, str) else ""

    # 形态 3：block 列表（官方 SDK 的标准返回）。
    texts: List[str] = []
    for block in content or []:
        # 列表里混入字符串元素时直接收下。
        if isinstance(block, str):
            texts.append(block)
            continue

        # 对象形态用 getattr 取，字典形态再用 get 覆盖一次，两种都能解析。
        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        # type 缺失时按文本块处理；显式声明为其他类型（如 tool_use）的块跳过。
        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return "\n".join(t for t in texts if t)


# ── JSON 容错解析 ─────────────────────────────────────────────────────────────

def parse_json_payload(raw: str, expected_type: Type = dict) -> Any:
    """
    从模型输出中提取第一个符合 expected_type 的 JSON 值。

    能处理的脏输出：
      - ```json ... ``` Markdown 围栏包裹
      - JSON 前面有"分析如下："之类的解释文字
      - JSON 后面还跟着补充说明（raw_decode 只解析到合法结尾即停）
      - 开头带 UTF-8 BOM

    expected_type 用于约束顶层类型（dict 或 list），避免要对象却拿到数组。
    解析失败抛 ValueError，调用方据此重试一次或走降级分支。
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("LLM 返回内容为空")

    # BOM 不属于 Python 的空白字符，strip() 清不掉，这里显式去掉。
    text = raw.strip().lstrip("\\ufeff")

    # 有围栏时优先解析围栏内容，失败再退回整段原文。
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.I)
    candidates = [fenced.group(1).strip()] if fenced else []
    candidates.append(text)

    decoder = json.JSONDecoder()
    openers = ("{", "[")
    last_error: Exception | None = None
    for candidate in candidates:
        # 逐个尝试每一个可能的 JSON 起始位置，跳过前面的散文。
        for index, char in enumerate(candidate):
            if char not in openers:
                continue
            try:
                # raw_decode 允许尾部有多余内容，正好容忍 JSON 后面的补充说明。
                value, _ = decoder.raw_decode(candidate[index:])
                if not isinstance(value, expected_type):
                    raise TypeError(
                        f"LLM JSON 类型错误：期望 {expected_type.__name__}，实际 {type(value).__name__}"
                    )
                return value
            except (json.JSONDecodeError, TypeError) as ex:
                # 解析失败或类型不符都不立即放弃，继续往后找下一个候选 JSON。
                last_error = ex

    # 带上最后一次失败原因，便于日志排查究竟是格式问题还是类型问题。
    raise ValueError(f"未找到有效 JSON: {last_error or 'unknown error'}")
