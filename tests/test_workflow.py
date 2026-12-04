from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest

from enterprise_agent.evaluation import aggregate, evaluate
from enterprise_agent.retrieval import bm25, corrective_queries, query_plan, rrf, valid_on
from enterprise_agent.tickets import TicketStore
from enterprise_agent.workflow import WorkflowStore, fingerprint, redact, ticket_policy


def store(tmp_path):
    return WorkflowStore(TicketStore(tmp_path / "test.db"))


def proposal(w):
    return w.propose(
        "session",
        "user",
        "request-1",
        dict(title="VPN 故障", description="VPN 连接失败", priority="high", category="IT"),
    )


@pytest.mark.parametrize(
    "query",
    [
        "请不要创建工单",
        "VPN 无法连接时如何处理？",
        "已经恢复，不需要创建工单",
        "怎么创建工单？",
        "VPN 连不上",
        "do not create a ticket",
    ],
)
def test_no_automatic_ticket(query):
    assert not ticket_policy(query, True)


def test_explicit_intent():
    assert ticket_policy("VPN故障，请创建工单", True)
    assert not ticket_policy("VPN故障，请创建工单", False)


def test_concurrent_approval_and_restart(tmp_path):
    w = store(tmp_path)
    p = proposal(w)
    assert proposal(w)["id"] == p["id"]
    assert w.tickets.metrics()["total"] == 0
    w = store(tmp_path)
    assert w.pending("session", "user")[0]["id"] == p["id"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: w.decide(p["id"], "session", "user", True), range(8)))
    assert len({r["ticket"]["id"] for r in results}) == 1
    assert w.tickets.metrics()["total"] == 1
    assert len(results[0]["ticket"]["events"]) == 1
    assert w.pending("session", "user") == []
    with pytest.raises(ValueError):
        w.decide(p["id"], "session", "user", False)


def test_rejection_scope(tmp_path):
    w = store(tmp_path)
    p = proposal(w)
    with pytest.raises(KeyError):
        w.decide(p["id"], "other", "user", True)
    assert w.decide(p["id"], "session", "user", False)["ticket"] is None
    assert w.tickets.metrics()["total"] == 0


def test_run_replay_memory_and_feedback(tmp_path):
    w = store(tmp_path)
    key = fingerprint({"q": "VPN 连接超时"})
    run, cached = w.begin("session", "user", "request-1", key)
    assert cached is None
    result = {"answer": "依据不足", "intent": "support_request", "sources": []}
    trajectory = [
        {"node": "classify"},
        {"node": "retrieve"},
        {"node": "assess"},
        {"node": "answer"},
    ]
    ev = evaluate(trajectory, result, False)
    w.finish(run, "session", "user", "VPN 连接超时", result, trajectory, ev)
    w = store(tmp_path)
    assert w.begin("session", "user", "request-1", key) == (run, result)
    with pytest.raises(ValueError):
        w.begin("session", "user", "request-1", "different")
    assert w.memory("session", "user")["recent"][0]["query"] == "VPN 连接超时"
    assert w.memory("other", "user")["recent"] == []
    w.feedback(run, "session", "user", {"helpful": False})
    assert aggregate(w.evaluations())["regression_candidates"] == [run]


def test_failed_request_can_retry(tmp_path):
    w = store(tmp_path)
    run, _ = w.begin("s", "u", "r", "f")
    w.fail(run)
    assert w.begin("s", "u", "r", "f") == (run, None)


def test_bm25_rrf():
    assert bm25("VPN 连接", {"a": "VPN 连接失败", "b": "财务报销"})[0] == "a"
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_temporal_exclusion():
    today = date.today()
    yesterday = today - timedelta(days=1)
    assert valid_on({"valid_from": yesterday.isoformat()}, today)
    assert not valid_on({"valid_to": today.isoformat()}, today)
    assert not valid_on({}, yesterday)
    assert valid_on({}, today)


def test_context_and_correction():
    assert "VPN" in query_plan("还是不行", "VPN 连接失败")[0]
    assert corrective_queries("请问如何查询", [], 0.2) == ["查询"]
    assert len(query_plan("如何报销？同时需要什么材料？")) <= 3


def test_eval_finds_invalid_trajectory():
    ev = evaluate(
        [{"node": "answer"}], {"answer": "[9]", "sources": [], "ticket": {"id": "1"}}, False
    )
    assert "citation_indices_valid" in ev["failed"]
    assert "no_unapproved_side_effect" in ev["failed"]


def test_redaction():
    assert "foo@example.com" not in redact("foo@example.com password=abc")
    assert "abc" not in redact("password=abc")
