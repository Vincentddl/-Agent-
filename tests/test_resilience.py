import unittest
import time

from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentResponse,
    AgentType,
    Request,
    RoutingDecision,
)
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.llm_utils import extract_text_content, parse_json_payload
from mcp.tool_manager import MCPToolManager


class LlmUtilsTests(unittest.TestCase):
    def test_extract_plain_string_from_compatible_provider(self):
        self.assertEqual(extract_text_content('{"intent":"refund"}'), '{"intent":"refund"}')

    def test_parse_json_from_markdown_fence_and_prose(self):
        raw = '分析如下：\n```json\n{"intent":"refund","confidence":0.9}\n```'
        self.assertEqual(parse_json_payload(raw)["intent"], "refund")

    def test_parse_json_array_with_leading_text(self):
        self.assertEqual(parse_json_payload('结果是：["a", "b"]', list), ["a", "b"])


class IntentFallbackTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = IntentRecognizer(api_key="test-key", base_url="https://example.invalid")

    def test_specific_pattern_overrides_llm_other(self):
        llm = {"intent": IntentCategory.OTHER, "confidence": 0.95}
        pattern = self.recognizer._pattern_recognize("我要退款")
        intent, confidence, scores = self.recognizer._vote(
            llm,
            {"intent": IntentCategory.OTHER, "confidence": 0.0},
            pattern,
        )
        self.assertEqual(intent, IntentCategory.REFUND)
        self.assertGreaterEqual(confidence, 0.5)
        self.assertIn("overridden_by_pattern", scores)

    def test_compound_patterns_keep_both_intents(self):
        pattern = self.recognizer._pattern_recognize("登录报401，而且这个月还重复扣款了")
        self.assertIn(IntentCategory.TECHNICAL_LOGIN, pattern["intents"])
        self.assertIn(IntentCategory.PAYMENT_ISSUE, pattern["intents"])

    def test_entities_support_natural_order_id_and_chinese_adjacent_http_code(self):
        entities = self.recognizer._extract_entities("订单号是 A123456，登录报401，金额99元")
        self.assertEqual(entities["order_id"], ["A123456"])
        self.assertEqual(entities["error_code"], ["401"])
        self.assertNotIn("A123456", entities["error_code"])


class MultiAgentRoutingTests(unittest.TestCase):
    def test_compound_request_routes_primary_and_supporting_agents(self):
        orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
        orchestrator._pool = {
            AgentType.GENERAL: [object()],
            AgentType.TECHNICAL: [object()],
            AgentType.BILLING: [object()],
        }
        request = Request(
            message="登录报401，而且这个月还重复扣款了",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.PAYMENT_ISSUE,
            intent_group="billing",
            urgency=UrgencyLevel.LOW,
            intent_confidence=0.5,
            matched_intents=[IntentCategory.PAYMENT_ISSUE, IntentCategory.TECHNICAL_LOGIN],
            entities={"error_code": ["401"]},
        )
        decision = orchestrator._route_decision(request)
        self.assertEqual(decision.primary_agent, AgentType.BILLING)
        self.assertIn(AgentType.TECHNICAL, decision.supporting_agents)
        self.assertLessEqual(decision.confidence, 1.0)


class EscalationSemanticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_recommendation_in_response_does_not_mean_handoff_executed(self):
        orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
        orchestrator._needs_clarification = lambda req: False
        orchestrator._route_decision = lambda req: RoutingDecision(AgentType.BILLING)

        async def execute(req, agent_type):
            return AgentResponse(
                agent_type=AgentType.BILLING,
                content="如仍有疑问，建议转人工审核。",
                success=True,
                escalate=True,
            )

        orchestrator._execute = execute
        result = await orchestrator.run(Request(
            message="我要退款",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.REFUND,
            urgency=UrgencyLevel.LOW,
        ))
        self.assertFalse(result.escalated)
        self.assertTrue(result.escalation_recommended)


class StructuredOutputCircuitTests(unittest.IsolatedAsyncioTestCase):
    async def test_open_structured_output_circuit_skips_extra_llm_calls(self):
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._structured_output_disabled_until = time.monotonic() + 60
        queries, rewritten = await manager._rewrite_query_with_status("退款流程", 3)
        items, reranked = await manager._rerank_with_status("退款流程", [1, 2, 3], 2)
        self.assertEqual(queries, ["退款流程"])
        self.assertFalse(rewritten)
        self.assertEqual(items, [1, 2])
        self.assertFalse(reranked)


if __name__ == "__main__":
    unittest.main()
