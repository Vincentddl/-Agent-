"""
EchoMind 智能客服系统 — FastAPI 入口

这个文件主要负责“组装”系统，而不是实现每个模块的具体算法：
1. 读取环境变量并创建 Agent、记忆、知识库、监控等核心组件；
2. 声明前端/调用方可以访问的 HTTP API；
3. 把一次聊天请求依次交给记忆、意图识别、RAG 和 Agent 编排器；
4. 提供一个不经过 HTTP 的本地交互式 CLI。

推荐阅读顺序：文件底部的程序入口 → lifespan → /chat → 其他管理接口。

生词速查：
- API：程序之间约定好的调用入口；本文件中的 /chat、/health 都是 API。
- FastAPI：用于编写 Python Web API 的框架，负责接收请求和返回 JSON。
- Agent：能调用大模型和工具来完成某类任务的“智能处理单元”。
- Orchestrator：编排器，负责选择、调用和协调多个 Agent。
- LLM：Large Language Model，大语言模型。
- RAG：先检索相关资料，再让大模型依据资料生成回答。
- MCP：这里指统一描述、注册和调用外部工具的一套机制。
- Redis：高性能键值数据库，这里主要保存近期对话等工作记忆。
- ChromaDB：向量数据库，通过文本含义而不只是关键词查找相似资料。
"""
import asyncio
import logging
import os
import pathlib
import sys
import uuid
# async/await 表示异步执行：等待网络或数据库时可以处理其他请求，而不必阻塞线程。
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional


# api/main.py 位于项目的 api 子目录。这里把项目根目录加入模块搜索路径，
# 这样无论从项目根目录还是直接运行本文件，都能 import agents/core 等同级包。
_ROOT = str(pathlib.Path(__file__).parent.parent.resolve())
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import uvicorn  # 运行 FastAPI 应用的 ASGI Web 服务器
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware  # 控制浏览器是否允许跨域请求
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest  # 输出监控指标
from pydantic import BaseModel, Field  # 定义并校验请求/响应的数据结构

# 将项目 .env 中的配置加载到 os.environ，后面统一使用 os.getenv 读取。
load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BANNER = r"""
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
   ╔══════════════════════╗
   ║   EchoMind  v2.0     ║
   ║   智能客服 AI 系统    ║
   ╚══════════════════════╝
    ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ  ʕ•ᴥ•ʔ
"""

# ── 全局组件（lifespan 中初始化）─────────────────────────────────────────────
# 路由函数需要共享这些重量级对象，因此服务启动时只创建一次，而不是每个请求都创建。
# None 同时代表“尚未完成初始化”，各接口会据此返回 HTTP 503。
_orchestrator = None
_memory       = None
_tool_manager = None
_monitor      = None
_evaluator    = None
_skill_manager = None

def _anthropic_cfg() -> Dict[str, Any]:
    """
    集中读取 LLM 配置；API Key 缺失时让应用在启动阶段尽早失败。

    API Key 是调用模型服务时用于证明身份的密钥，不能提交到公开代码仓库。
    base_url 是模型服务的入口地址；为空时使用 SDK 的官方默认地址。
    """
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise RuntimeError("未设置 ANTHROPIC_API_KEY")
    cfg: Dict[str, Any] = {
        "api_key":  key,
        "model":    os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip(),
    }
    base_url = os.getenv("ANTHROPIC_BASE_URL", "").strip()
    if base_url:
        cfg["base_url"] = base_url
    return cfg


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    管理 FastAPI 的完整生命周期。

    yield 之前：服务启动，只执行一次，负责创建并连接所有核心组件。
    yield 之后：服务关闭，只执行一次，负责停止后台任务和释放外部连接。
    """
    # global 表示下面赋值的是文件顶部的共享变量，而不是函数内的同名局部变量。
    global _orchestrator, _memory, _tool_manager, _monitor, _evaluator, _skill_manager

    print(BANNER, flush=True)

    # 延迟导入：只有服务真正启动时才加载业务模块；导入 main.py 本身不会立刻
    # 建立 Redis/ChromaDB/LLM 等外部连接，也能降低循环导入的风险。
    from agents.agent_orchestrator import AgentOrchestrator, Request
    from core.intent_recognizer import IntentRecognizer
    from evaluation.evaluator import EndToEndEvaluator
    from mcp.knowledge_base import KnowledgeBase
    from mcp.tool_manager import MCPToolManager, Tool
    from memory.conversation_memory import MemoryManager
    from monitor.performance_monitor import PerformanceMonitor
    from core.skill_loader import SkillManager

    cfg = _anthropic_cfg()
    logger.info(f"模型: {cfg['model']}  base_url: {cfg.get('base_url', '(官方)')}")

    # 意图（intent）是用户真正想完成的事，例如“退款”“查询物流”或“转人工”。
    # Orchestrator 内部也会创建识别器，这里单独创建是为了提供给评测器 Evaluator。
    recognizer = IntentRecognizer(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # Skill：写给 Agent 的专项能力说明；调用 LLM 前会把相关 Skill 加入提示词（Prompt）。
    skills_dir = os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills"))
    _skill_manager = SkillManager(
        root_dir=skills_dir,
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    _skill_manager.load()

    # Agent 编排器（Orchestrator）：根据意图选择一个或多个专业 Agent，并汇总回答。
    _orchestrator = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=_skill_manager,
    )

    # 工作记忆：当前对话所需的短期信息，放在 Redis 中便于快速读写。
    # 情景记忆/用户画像：需要按语义长期检索的信息，放在 ChromaDB 中。
    _memory = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://redis:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    # MCP 工具管理器 + RAG 知识库（基于 ChromaDB 的真实检索）。
    # ToolManager 负责“如何调用工具”，KnowledgeBase 负责“如何存储和检索文档”。
    _tool_manager = MCPToolManager(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )
    kb = KnowledgeBase(
        chroma_host=os.getenv("CHROMA_HOST", "chromadb"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/app/data/chroma"),
    )
    logger.info(f"知识库已加载: {await kb.doc_count_async()} 个文档片段")

    def knowledge_fallback(params: Dict[str, Any], context: Optional[Dict[str, Any]], error: str):
        """知识库不可用时返回结构一致的降级结果，避免整次聊天直接失败。"""
        query = params.get("query", "")
        return [{
            "title": "知识库降级结果",
            "content": f"知识库暂时不可用，未能完成对“{query}”的语义检索。请稍后重试，或转人工客服确认。",
            "score": 0.0,
            "fallback": True,
            "error": error,
        }]

    # 将知识库包装为统一工具。Agent/主链路只认工具名 knowledge_search，
    # 不需要了解 ChromaDB 的实现细节。
    _tool_manager.register(Tool(
        name="knowledge_search",
        description="搜索知识库（基于 ChromaDB 向量检索）",
        handler=kb.search_handler,
        # schema（模式）描述工具允许接收哪些参数，便于调用前自动校验。
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["query"],
        },
        cache_ttl=300.0,       # TTL 是缓存有效期；相同检索结果缓存 5 分钟
        supports_rerank=True,  # rerank 是重排：召回后再按相关度重新排序
        fallback=knowledge_fallback,  # fallback 是主流程失败时采用的降级方案
    ))

    # Prometheus：采集请求次数、耗时、错误率等数值指标的监控系统。
    # webhook_url：发生告警时，向另一个系统主动发送 HTTP 通知的地址。
    prom_port = int(os.getenv("PROMETHEUS_PORT", "0")) or None
    _monitor = PerformanceMonitor(
        orchestrator=_orchestrator,
        tool_manager=_tool_manager,
        interval_s=float(os.getenv("MONITOR_INTERVAL", "10")),
        webhook_url=os.getenv("ALERT_WEBHOOK_URL") or None,
        prometheus_port=prom_port,
    )
    await _monitor.start()

    # Evaluator（评测器）：用固定问题检查意图识别和回答质量是否退步。
    _evaluator = EndToEndEvaluator(
        orchestrator=_orchestrator,
        recognizer=recognizer,
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        baseline_path=os.getenv("EVAL_BASELINE_PATH", "/app/data/eval/baseline.json"),
    )

    logger.info("EchoMind 已就绪")

    # yield 在此把控制权交给 FastAPI；服务运行期间会一直停留在这里。
    yield

    # 只有应用关闭时才会继续执行下面的清理逻辑。
    await _monitor.stop()
    if _memory is not None:
        await _memory.close()
    logger.info("EchoMind 已关闭")


# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="EchoMind 智能客服",
    version="2.0.0",
    lifespan=lifespan,  # 把上面的启动/关闭流程交给 FastAPI 管理
    docs_url="/docs",  # 启动后可通过 /docs 查看并调试全部 API
)

# CORS（跨域资源共享）决定网页能否请求另一个域名或端口上的后端。
# allow_origins=["*"] 适合本地演示；生产环境通常应改成明确的前端域名。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求/响应模型 ─────────────────────────────────────────────────────────────
# Pydantic 是数据校验库；模型既是参数说明，也是运行时校验规则，
# 并会被 FastAPI 转换成接口文档，自动显示在 /docs 中。
class ChatRequest(BaseModel):
    message:     str                   # 本轮用户输入
    user_id:     str = "anonymous"    # 用于跨会话关联同一用户的画像
    conv_id:     Optional[str] = None  # 为空时创建新会话；传回旧值可继续对话


class ChatResponse(BaseModel):
    # status 说明本轮是否发生降级；fallbacks 给出具体降级环节。
    status: str = "ok"
    fallbacks: List[str] = Field(default_factory=list)
    conv_id:     str
    response:    str
    intent:      str
    intent_group: str = "other"
    agent_type:  str
    agent_types: List[str] = Field(default_factory=list)
    primary_agent: str = ""
    supporting_agents: List[str] = Field(default_factory=list)
    routing_reason: str = ""
    routing_confidence: float = 0.0
    escalated:   bool
    latency_ms:  float
    knowledge_used: bool = False
    entities: Dict[str, List[str]] = Field(default_factory=dict)
    intent_confidence: float = 0.0
    intent_source_scores: Dict[str, float] = Field(default_factory=dict)
    matched_intents: List[str] = Field(default_factory=list)
    escalation_recommended: bool = False
    response_truncated: bool = False
    agent_fallback_used: bool = False


# ── 路由 ──────────────────────────────────────────────────────────────────────
# 路由（route）是“HTTP 方法 + URL”到 Python 函数的映射。
# 例如 @app.get("/health") 是装饰器，表示 GET /health 由 health() 处理。
@app.get("/health")
async def health():
    """健康检查：应用初始化完成后才返回正常状态和 Agent 统计。"""
    if _orchestrator is None:
        # HTTP 503 表示服务器存在，但它依赖的服务尚未准备好。
        raise HTTPException(503, "服务未就绪")
    return {"status": "ok", "agents": _orchestrator.get_stats()}


@app.get("/skills", tags=["Skills"])
async def skills_summary():
    """查看当前已加载的 Skills，便于确认热加载结果和排查解析错误。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    return _skill_manager.summary()


@app.post("/skills/reload", tags=["Skills"])
async def reload_skills():
    """运行时重新扫描 Skill 目录，不需要重启服务。"""
    if _skill_manager is None:
        raise HTTPException(503, "Skills 未初始化")
    _skill_manager.reload()
    if _orchestrator is not None:
        # reload 创建了最新技能集合，还要同步给正在处理请求的编排器。
        _orchestrator.set_skill_manager(_skill_manager)
    return _skill_manager.summary()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    主对话接口。完整流程：
      记忆读取 → 意图识别 → 按需检索知识库 → Agent 路由/执行 → 记忆写入

    FastAPI 会先把 JSON 请求体校验并转换成 ChatRequest，再调用此函数；
    返回的 ChatResponse 也会按 response_model 再校验一次。
    """
    if _orchestrator is None or _memory is None:
        raise HTTPException(503, "服务未就绪")

    from agents.agent_orchestrator import Request as OrcReq
    from memory.conversation_memory import MsgRole

    # UUID 是几乎不会重复的随机标识符。调用方不传 conv_id 就创建一个 UUID；
    # 继续对话时，应把响应中的 conv_id 原样传回。
    conv_id = req.conv_id or str(uuid.uuid4())

    # 1. 读取记忆上下文：可能包含近期消息、长期记忆和用户画像。
    mem_ctx = await _memory.get_context(req.user_id, conv_id, query=req.message)

    # Token 是模型处理文本的计量单位。这里只取最近 5 条消息，兼顾上下文和成本。
    history = [
        {"role": m.role.value, "content": m.content}
        for m in mem_ctx.recent_messages[-5:]
    ] if mem_ctx.recent_messages else None

    # 意图识别结果会影响后续是否检索知识库，以及由哪个 Agent 处理。
    intent_result = await _orchestrator.recognize_intent(req.message, history=history)

    # RAG（Retrieval-Augmented Generation，检索增强生成）：
    # 业务问题先查知识库，把查到的证据交给模型；寒暄等问题会直接跳过。
    knowledge_text, knowledge_used, rag_meta = await _build_knowledge_context(
        req.message,
        intent=intent_result.intent,
    )
    # 把“用户记忆”和“知识库证据”拼成一段上下文，一起交给 Agent。
    context_parts = [mem_ctx.to_prompt_text()]
    if knowledge_text:
        context_parts.append(knowledge_text)
    full_context = "\n\n".join(part for part in context_parts if part)

    # 将入口层的数据转换成编排器自己的 Request 对象。
    # 已识别出的意图和实体直接传入，避免编排器重复识别。
    orch_req = OrcReq(
        message=req.message,
        user_id=req.user_id,
        conv_id=conv_id,
        context=full_context,
        history=history,
        entities=intent_result.entities,
        intent=intent_result.intent,
        intent_group=intent_result.intent_group,
        urgency=intent_result.urgency,
        intent_confidence=intent_result.confidence,
        matched_intents=intent_result.matched_intents,
    )

    # 3. 编排器完成 Agent 选择、调用和结果汇总，返回统一执行结果。
    result = await _orchestrator.run(orch_req)

    # 4. 只有得到回答后才把用户消息和助手回答成对写入记忆。
    await _memory.add_message(req.user_id, conv_id, MsgRole.USER, req.message)
    await _memory.add_message(req.user_id, conv_id, MsgRole.ASSISTANT, result.response)

    # create_task 创建后台异步任务：用户画像分析继续运行，但 /chat 不等待它完成。
    asyncio.create_task(_memory.update_profile(req.user_id, conv_id))

    # 汇总各子系统的降级信号。即使某个环节失败，系统仍可能返回可用回答，
    # 此时 status=degraded，调用方可通过 fallbacks 判断具体原因。
    fallbacks = list(rag_meta.get("fallbacks", []))
    if intent_result.llm_failed:
        fallbacks.insert(0, "intent_pattern_fallback")
    if result.response_truncated:
        fallbacks.append("response_truncated")
    if result.agent_fallback_used:
        fallbacks.append("agent_fallback")
    if result.execution_failed:
        fallbacks.append("agent_execution_failed")

    # 将不同模块的结果整理成稳定的对外响应格式。
    return ChatResponse(
        # degraded 表示发生过降级，不等于完全失败；通常仍然有 response。
        status="degraded" if fallbacks else "ok",
        fallbacks=list(dict.fromkeys(fallbacks)),
        conv_id=conv_id,
        response=result.response,
        intent=result.intent.value if result.intent else "other",
        intent_group=intent_result.intent_group,
        agent_type=result.agent_type.value,
        agent_types=[agent_type.value for agent_type in result.agent_types],
        primary_agent=result.primary_agent.value if result.primary_agent else result.agent_type.value,
        supporting_agents=[agent_type.value for agent_type in result.supporting_agents],
        routing_reason=result.routing_reason,
        routing_confidence=result.routing_confidence,
        escalated=result.escalated,
        latency_ms=round(result.latency_ms, 1),  # latency 是端到端响应耗时
        knowledge_used=knowledge_used,
        entities=intent_result.entities,
        intent_confidence=round(intent_result.confidence, 4),
        intent_source_scores=intent_result.source_scores,
        matched_intents=[intent.value for intent in intent_result.matched_intents],
        escalation_recommended=result.escalation_recommended,
        response_truncated=result.response_truncated,
        agent_fallback_used=result.agent_fallback_used,
    )


async def _build_knowledge_context(
    message: str,
    intent=None,
    top_k: int = 3,
) -> tuple[str, bool, Dict[str, Any]]:
    """
    为 /chat 主链路构建 RAG 知识上下文。

    这里复用 MCPToolManager 的查询改写、并行召回、重排、fallback 能力。

    返回值依次是：可注入 Prompt 的知识文本、是否命中有效知识、检索元数据。
    检索失败会返回降级信息而不是向上抛异常，保证 /chat 尽量可用。
    """
    if _tool_manager is None:
        return "", False, {"fallbacks": ["knowledge_tool_unavailable"]}
    if not _should_use_knowledge(message, intent=intent):
        return "", False, {"fallbacks": []}
    try:
        # query rewrite（查询改写）把口语变成更适合搜索的表达；
        # 召回是先找出一批候选文档，重排是再把最相关的候选放到前面。
        result = await _tool_manager.search_with_rewrite("knowledge_search", message, top_k=top_k)
        if not result.success or not isinstance(result.data, list) or not result.data:
            return "", False, {"fallbacks": result.fallbacks or ["knowledge_search_fallback"]}

        # 将结构化检索结果整理成 LLM 容易理解的纯文本上下文。
        parts = ["[知识库检索结果]"]
        used = False
        for i, item in enumerate(result.data[:top_k], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "未命名文档"))
            content = str(item.get("content", "")).strip()
            score = item.get("score", "")
            if not content:
                continue
            used = True
            # 单条最多注入 600 字，避免知识库内容挤占过多模型上下文。
            parts.append(f"{i}. 标题: {title}\n   相关度: {score}\n   内容: {content[:600]}")

        if not used:
            return "", False, {"fallbacks": result.fallbacks}
        parts.append("请优先依据以上知识库内容回答；如果知识库内容不足，再结合通用客服能力说明。")
        return "\n".join(parts), True, {
            "query_rewritten": result.query_rewritten,
            "reranked": result.reranked,
            "fallbacks": result.fallbacks,
        }
    except Exception as ex:
        logger.warning(f"构建知识库上下文失败: {ex}")
        return "", False, {"fallbacks": ["knowledge_search_fallback"]}


def _should_use_knowledge(message: str, intent=None) -> bool:
    """跳过纯寒暄，业务类问题才检索知识库，避免无关 RAG 干扰回复。"""
    msg = (message or "").strip().lower()
    if not msg:
        return False
    # Enum（枚举）是值范围固定的类型；intent 也可能是普通字符串，
    # getattr(intent, "value", intent) 可以同时兼容两种形式。
    intent_value = getattr(intent, "value", intent)
    if intent_value in {"greeting", "feedback", "escalation", "human_handoff", "other"}:
        return False
    if intent_value in {
        "query", "request", "technical", "billing", "account", "complaint",
        "order_status", "logistics", "refund", "invoice", "payment_issue",
        "account_security", "technical_login", "technical_crash",
    }:
        return True
    greetings = {"你好", "您好", "嗨", "hi", "hello", "hey", "早上好", "晚上好"}
    if msg in greetings:
        return False
    business_keywords = [
        "退款", "订单", "物流", "配送", "发票", "扣款", "支付", "账单", "订阅",
        "登录", "报错", "错误", "崩溃", "会员", "积分", "账户", "密码", "地址",
        "refund", "order", "invoice", "payment", "error", "login",
    ]
    # 意图无法明确判断时，用长度和业务关键词做最后一层启发式兜底。
    return len(msg) >= 4 or any(kw in msg for kw in business_keywords)


@app.get("/monitor")
async def monitor_summary():
    """实时监控摘要：Agent 成功率、工具统计、告警、优化建议。"""
    if _monitor is None:
        raise HTTPException(503, "服务未就绪")
    return _monitor.summary()


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus 指标入口，返回机器可读取的监控文本。"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/search")
async def search(query: str, top_k: int = 5):
    """
    演示检索优化链路：查询改写 → 并行召回 → 重排 → Top-K。
    展示 MCP 工具调用的核心亮点。
    """
    if _tool_manager is None:
        raise HTTPException(503, "服务未就绪")
    # 查询参数是 URL 中 ? 后面的部分，例如 /search?query=退款&top_k=5。
    # query/top_k 没有放在 Pydantic 请求体中，所以 FastAPI 会把它们当查询参数。
    result = await _tool_manager.search_with_rewrite("knowledge_search", query, top_k=top_k)
    return {
        "query": query,
        "results": result.data,
        "query_rewritten": result.query_rewritten,
        "reranked": result.reranked,
        "fallbacks": result.fallbacks,
        "status": "degraded" if result.fallbacks else "ok",
    }


class DocInput(BaseModel):
    """单篇文档输入。"""
    title:   str
    content: str


class BatchDocInput(BaseModel):
    """批量文档导入请求体。"""
    documents: List[DocInput]


class EvalIntentInput(BaseModel):
    """意图识别评测用例。"""
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


class EvalDialogInput(BaseModel):
    """对话质量评测用例。question 单轮，turns 多轮。"""
    question: Optional[str] = None
    turns: Optional[List[str]] = None
    user_id: Optional[str] = None
    conv_id: Optional[str] = None


class EvalRunInput(BaseModel):
    """评测请求。为空时使用内置默认用例。"""
    intent_cases: Optional[List[EvalIntentInput]] = None
    dialog_cases: Optional[List[EvalDialogInput]] = None


@app.post("/knowledge/add", tags=["知识库"])
async def add_knowledge(body: BatchDocInput):
    """
    批量导入文档到知识库。

    文档会自动切片（每片 500 字）并存入 ChromaDB。
    Embedding（文本向量）是文本含义的数字表示，便于计算两段文字的语义相似度。

    示例请求体：
    ```json
    {
      "documents": [
        {"title": "退款政策", "content": "用户在购买后 7 天内可以申请无理由退款..."},
        {"title": "配送说明", "content": "标准配送 3-5 个工作日..."}
      ]
    }
    ```
    """
    # knowledge_search 的 handler 是 kb.search_handler（绑定方法），
    # __self__ 指向它所属的 KnowledgeBase 实例，这里复用该实例写入文档。
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    count = await kb.add_documents_async([{"title": d.title, "content": d.content} for d in body.documents])
    total = await kb.doc_count_async()
    return {"message": f"成功导入 {count} 个文档片段", "added_chunks": count, "total_chunks": total}


@app.post("/knowledge/upload", tags=["知识库"])
async def upload_knowledge(file: UploadFile = File(...)):
    """
    上传文件导入知识库。

    支持格式：
    - `.txt` / `.md`：整个文件作为一篇文档，文件名作为标题
    - `.json`：JSON 数组格式 `[{"title": "...", "content": "..."}, ...]`

    文件大小限制：10MB
    """
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__

    # I/O 指文件、网络等输入输出操作。UploadFile 使用异步读取，
    # 避免读取大文件时阻塞事件循环（负责调度异步任务的运行机制）。
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "文件大小超过 10MB 限制")

    text = content.decode("utf-8", errors="ignore")
    filename = file.filename or "unknown"

    # JSON 支持一次导入多篇文档；txt/md 作为单篇文档处理。
    if filename.endswith(".json"):
        import json as _json
        try:
            docs = _json.loads(text)
            if not isinstance(docs, list):
                raise HTTPException(400, "JSON 文件应为数组格式: [{title, content}, ...]")
        except _json.JSONDecodeError as e:
            raise HTTPException(400, f"JSON 解析失败: {e}")
    else:
        # txt / md：整个文件作为一篇文档
        title = filename.rsplit(".", 1)[0] if "." in filename else filename
        docs = [{"title": title, "content": text}]

    count = await kb.add_documents_async(docs)
    total = await kb.doc_count_async()
    return {
        "message": f"文件 {filename} 导入成功",
        "added_chunks": count,
        "total_chunks": total,
    }


@app.get("/knowledge/stats", tags=["知识库"])
async def knowledge_stats():
    """查看知识库统计信息（文档片段总数）。"""
    tool = _tool_manager._tools.get("knowledge_search") if _tool_manager else None
    if tool is None:
        raise HTTPException(503, "知识库未初始化")
    kb = tool.handler.__self__
    return {"total_chunks": await kb.doc_count_async()}


@app.post("/eval/run")
async def run_eval(body: Optional[EvalRunInput] = None):
    """运行内置评测用例，返回评测报告。"""
    if _evaluator is None:
        raise HTTPException(503, "服务未就绪")
    from evaluation.evaluator import DEFAULT_DIALOG_CASES, DEFAULT_INTENT_CASES, IntentTestCase

    # 调用方传了用例就使用自定义用例，否则使用项目内置的回归测试集。
    if body and body.intent_cases is not None:
        intent_cases = [
            IntentTestCase(
                message=c.message,
                expected_intent=c.expected_intent,
                context=c.context,
            )
            for c in body.intent_cases
        ]
    else:
        intent_cases = DEFAULT_INTENT_CASES

    if body and body.dialog_cases is not None:
        dialog_cases = [
            c.model_dump(exclude_none=True)
            for c in body.dialog_cases
        ]
    else:
        dialog_cases = DEFAULT_DIALOG_CASES

    report = await _evaluator.run(
        intent_cases=intent_cases,
        dialog_cases=dialog_cases,
    )
    return {
        "pass_rate":       report.pass_rate,
        "total":           report.total,
        "passed":          report.passed,
        "avg_scores":      report.avg_scores,
        "regressions":     report.regressions,
        "recommendations": report.recommendations,
        "results": [
            {
                "test_id": r.test_id,
                "passed": r.passed,
                "scores": r.scores,
                "detail": r.detail,
                "metadata": r.metadata,
            }
            for r in report.results
        ],
    }


# ── 交互式 CLI ────────────────────────────────────────────────────────────────
async def _cli():
    """
    CLI（Command-Line Interface，命令行界面）聊天模式。

    它直接在终端读取输入，不启动 FastAPI，因此需要自行初始化依赖。
    """
    print(BANNER)
    print("EchoMind CLI — 输入 quit 退出\n")

    from agents.agent_orchestrator import AgentOrchestrator, Request
    from memory.conversation_memory import MemoryManager, MsgRole
    from core.skill_loader import SkillManager

    # CLI 不会触发 FastAPI lifespan，因此这里单独创建 Skills、编排器和记忆管理器。
    cfg = _anthropic_cfg()
    skill_manager = SkillManager(
        root_dir=os.getenv("ECHOMIND_SKILLS_DIR", str(pathlib.Path(_ROOT) / "skills")),
        max_prompt_chars=int(os.getenv("ECHOMIND_SKILLS_MAX_PROMPT_CHARS", "5000")),
    )
    skill_manager.load()
    orch = AgentOrchestrator(
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
        skill_manager=skill_manager,
    )
    mem  = MemoryManager(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        chroma_host=os.getenv("CHROMA_HOST", "localhost"),
        chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
        chroma_path=os.getenv("CHROMA_PERSIST_DIRECTORY", "/tmp/chroma"),
        api_key=cfg["api_key"],
        base_url=cfg.get("base_url"),
        model=cfg["model"],
    )

    user_id, conv_id = "cli_user", str(uuid.uuid4())

    while True:
        try:
            msg = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见 ʕ•ᴥ•ʔ")
            break
        if not msg or msg.lower() in ("quit", "exit", "退出"):
            print("再见 ʕ•ᴥ•ʔ")
            break

        # CLI 的单轮流程是 HTTP /chat 的精简版：读记忆 → Agent 执行 → 写记忆。
        ctx = await mem.get_context(user_id, conv_id, query=msg)
        history = [
            {"role": m.role.value, "content": m.content}
            for m in ctx.recent_messages[-5:]
        ] if ctx.recent_messages else None
        req = Request(message=msg, user_id=user_id, conv_id=conv_id, context=ctx.to_prompt_text(), history=history)
        result = await orch.run(req)

        await mem.add_message(user_id, conv_id, MsgRole.USER, msg)
        await mem.add_message(user_id, conv_id, MsgRole.ASSISTANT, result.response)

        print(f"\nEchoMind [{result.agent_type.value}]: {result.response}\n")

    await mem.close()


# 只有执行 `python api/main.py` 时才进入这里；被 uvicorn 或测试代码 import 时不会执行。
if __name__ == "__main__":
    if "--cli" in sys.argv:
        # `python api/main.py --cli`：在终端中直接聊天。
        asyncio.run(_cli())
    else:
        # `python api/main.py`：启动 HTTP 服务。
        # Uvicorn 是运行 FastAPI 的服务器；"api.main:app" 表示加载本文件中的 app。
        # reload 是开发模式热重载：代码文件变化后自动重启服务。
        uvicorn.run(
            "api.main:app",
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("APP_ENV") == "development",
        )
