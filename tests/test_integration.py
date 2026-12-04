"""Real in-memory Qdrant smoke tests (requires project dependencies)."""

from datetime import date, timedelta

import pytest

pytest.importorskip("qdrant_client")
from qdrant_client import QdrantClient

from enterprise_agent.config import Settings
from enterprise_agent.embeddings import HashingEmbedder
from enterprise_agent.knowledge import KnowledgeBase


def test_hybrid_temporal_and_version():
    kb = KnowledgeBase(Settings(), HashingEmbedder(), QdrantClient(":memory:"))
    kb.ensure_collection()
    today = date.today()
    old = today - timedelta(days=20)
    kb.ingest(
        "VPN规则",
        "VPN连接旧版规则",
        "internal://vpn",
        version="old",
        valid_from=old,
        valid_to=today,
    )
    kb.ingest("VPN规则", "VPN连接新版规则", "internal://vpn", version="new", valid_from=today)
    kb.ingest("财务", "报销流程", "internal://finance")
    assert any(x.version == "new" for x in kb.search("VPN连接"))
    assert not any(x.version == "old" for x in kb.search("VPN连接"))
    assert any(x.version == "old" for x in kb.search("VPN连接", as_of=old))
    assert not any(x.version == "new" for x in kb.search("VPN连接", as_of=old))
    assert len(kb.list_documents()) == 3
    kb.client.close()
