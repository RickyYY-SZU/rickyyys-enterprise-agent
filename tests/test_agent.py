import pytest

pytest.importorskip("langgraph")
pytest.importorskip("qdrant_client")
from enterprise_agent.agent import EnterpriseAgent
from enterprise_agent.config import Settings
from enterprise_agent.knowledge import RetrievedChunk
from enterprise_agent.schemas import ChatRequest
from enterprise_agent.tickets import TicketStore


class FakeKnowledge:
    def search(self, query, limit=4, as_of=None):
        return (
            [
                RetrievedChunk(
                    id="1",
                    title="VPN排查",
                    source="internal://vpn",
                    content="检查客户端版本和网络后重新认证。",
                    score=0.88,
                )
            ]
            if "VPN" in query
            else []
        )


def agent(tmp_path):
    return EnterpriseAgent(
        Settings(llm_provider="local", min_relevance=0.2),
        FakeKnowledge(),
        TicketStore(tmp_path / "test.db"),
    )


def test_explicit_proposal_and_approval(tmp_path):
    a = agent(tmp_path)
    req = ChatRequest(
        query="VPN无法连接，请创建工单",
        auto_create_ticket=True,
        session_id="session",
        request_id="request-123",
        requester="tester",
    )
    r = a.run(req)
    assert r["sources"] and r["approval"] and not r["ticket"]
    assert a.tickets.metrics()["total"] == 0
    assert a.run(req)["approval"]["id"] == r["approval"]["id"]
    assert (
        a.workflow.decide(r["approval"]["id"], "session", "tester", True)["ticket"]["status"]
        == "open"
    )


def test_no_ticket_for_negation(tmp_path):
    a = agent(tmp_path)
    r = a.run(ChatRequest(query="VPN无法连接，但不要创建工单", auto_create_ticket=True))
    assert not r["approval"] and not r["ticket"]


def test_followup_after_restart(tmp_path):
    a = agent(tmp_path)
    a.run(ChatRequest(query="VPN无法连接", session_id="session"))
    a = agent(tmp_path)
    r = a.run(ChatRequest(query="还是不行", session_id="session"))
    assert r["sources"]


def test_smalltalk(tmp_path):
    r = agent(tmp_path).run(ChatRequest(query="你好"))
    assert r["intent"] == "smalltalk" and not r["sources"]
