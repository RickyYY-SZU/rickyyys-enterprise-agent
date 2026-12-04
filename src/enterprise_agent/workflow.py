"""SQLite durable workflow: approval, idempotency, conversation and audit.

Approval and ticket creation share one transaction. No model may approve a ticket.
Session/requester scope is not authentication; deploy behind an auth gateway.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import UTC, datetime, timedelta

from .tickets import SLA_HOURS, TicketStore


def now() -> str:
    return datetime.now(UTC).isoformat()


def redact(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[PHONE]", text)
    return re.sub(
        r"(?i)(?:sk-[A-Za-z0-9_-]{8,}|(?:password|密码|token|api[_ -]?key)\s*[:=]\s*\S+)",
        "[SECRET]",
        text,
    )


def ticket_policy(query: str, enabled: bool) -> bool:
    if not enabled:
        return False
    if re.search(
        r"不(?:需要|要|用|必|想|创建|提交)|无需|别|取消|已经恢复|已解决|不要|do not|don.t|no ticket",
        query,
        re.I,
    ):
        return False
    # Positive request to create; generic failure reports only receive troubleshooting.
    return bool(
        re.search(
            r"(?:请|帮我|麻烦|我要|需要|确认)?(?:创建|提交|开|新建|发起)(?:一[个张条])?工单|报修|create (?:a )?ticket|submit (?:a )?ticket",
            query,
            re.I,
        )
    ) and not bool(re.search(r"如何|怎么|怎样|什么是|是否可以|how to|如果", query, re.I))


class WorkflowStore:
    def __init__(self, tickets: TicketStore):
        self.tickets = tickets
        with tickets._connect() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS agent_approvals (
                id TEXT PRIMARY KEY, session TEXT NOT NULL, requester TEXT NOT NULL,
                request_id TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
                ticket_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE(session,requester,request_id), FOREIGN KEY(ticket_id) REFERENCES tickets(id));
            CREATE TABLE IF NOT EXISTS agent_runs (
                id TEXT PRIMARY KEY, session TEXT NOT NULL, requester TEXT NOT NULL,
                request_id TEXT NOT NULL, fingerprint TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT, trajectory TEXT, evaluation TEXT, feedback TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                UNIQUE(session,requester,request_id));
            CREATE TABLE IF NOT EXISTS agent_memory (
                run_id TEXT PRIMARY KEY, session TEXT NOT NULL, requester TEXT NOT NULL,
                query TEXT NOT NULL, answer TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS agent_memory_scope ON agent_memory(session,requester,created_at);
            """)

    def begin(self, session, requester, request_id, fingerprint):
        with self.tickets._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT * FROM agent_runs WHERE session=? AND requester=? AND request_id=?",
                (session, requester, request_id),
            ).fetchone()
            if row:
                if row["fingerprint"] != fingerprint:
                    raise ValueError("request_id was already used for different input")
                if row["status"] == "completed":
                    return row["id"], json.loads(row["result"])
                # Re-run after a failure or a stale lease; proposal remains idempotent.
                if row["status"] == "running" and datetime.fromisoformat(
                    row["updated_at"]
                ) > datetime.now(UTC) - timedelta(minutes=10):
                    raise ValueError("request is already running; retry later with same request_id")
                c.execute(
                    "UPDATE agent_runs SET status='running', updated_at=? WHERE id=?",
                    (now(), row["id"]),
                )
                return row["id"], None
            run_id = secrets.token_hex(16)
            t = now()
            c.execute(
                "INSERT INTO agent_runs(id,session,requester,request_id,fingerprint,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (run_id, session, requester, request_id, fingerprint, "running", t, t),
            )
            return run_id, None

    def fail(self, run_id):
        with self.tickets._connect() as c:
            c.execute(
                "UPDATE agent_runs SET status='failed',updated_at=? WHERE id=? AND status='running'",
                (now(), run_id),
            )

    def finish(self, run_id, session, requester, query, result, trajectory, evaluation):
        with self.tickets._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(
                "UPDATE agent_runs SET status='completed',result=?,trajectory=?,evaluation=?,updated_at=? WHERE id=?",
                (
                    json.dumps(result, ensure_ascii=False, default=str),
                    json.dumps(trajectory),
                    json.dumps(evaluation),
                    now(),
                    run_id,
                ),
            )
            c.execute(
                "INSERT OR IGNORE INTO agent_memory VALUES(?,?,?,?,?,?)",
                (
                    run_id,
                    session,
                    requester,
                    redact(query)[:4000],
                    redact(result["answer"])[:4000],
                    now(),
                ),
            )

    def memory(self, session, requester, query=""):
        with self.tickets._connect() as c:
            rows = c.execute(
                "SELECT query,answer FROM agent_memory WHERE session=? AND requester=? ORDER BY created_at DESC LIMIT 40",
                (session, requester),
            ).fetchall()
        recent = [
            {"query": r["query"][:500], "answer": r["answer"][:500]} for r in reversed(rows[:4])
        ]
        # Extractive long-term recall: only earlier user statements, not generated facts.
        from .retrieval import terms

        q = set(terms(query))
        older = [(len(q & set(terms(r["query"]))), r["query"]) for r in rows[4:]]
        recalled = [text[:250] for score, text in sorted(older, reverse=True)[:3] if score > 0]
        summary = "；".join(dict.fromkeys(r["query"][:120] for r in reversed(rows[4:])))[:800]
        return {"recent": recent, "summary": summary, "recalled": recalled}

    def propose(self, session, requester, request_id, payload):
        with self.tickets._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT * FROM agent_approvals WHERE session=? AND requester=? AND request_id=?",
                (session, requester, request_id),
            ).fetchone()
            if not row:
                key = secrets.token_hex(24)
                t = now()
                c.execute(
                    "INSERT INTO agent_approvals VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        session,
                        requester,
                        request_id,
                        json.dumps(payload, ensure_ascii=False),
                        "pending",
                        None,
                        t,
                        t,
                    ),
                )
                row = c.execute("SELECT * FROM agent_approvals WHERE id=?", (key,)).fetchone()
            return self._public(row)

    @staticmethod
    def _public(row):
        payload = json.loads(row["payload"])
        return {
            "id": row["id"],
            "status": row["status"],
            "title": payload["title"],
            "description": payload["description"],
            "priority": payload["priority"],
            "ticket_id": row["ticket_id"],
        }

    def pending(self, session, requester):
        with self.tickets._connect() as c:
            rows = c.execute(
                "SELECT * FROM agent_approvals WHERE session=? AND requester=? AND status='pending' ORDER BY created_at DESC",
                (session, requester),
            ).fetchall()
        return [self._public(r) for r in rows]

    def decide(self, approval_id, session, requester, approve):
        with self.tickets._connect() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT * FROM agent_approvals WHERE id=? AND session=? AND requester=?",
                (approval_id, session, requester),
            ).fetchone()
            if not row:
                raise KeyError("approval not found")
            status = "approved" if approve else "rejected"
            if row["status"] != "pending":
                if row["status"] != status:
                    raise ValueError("approval already decided")
                ticket_id = row["ticket_id"]
            else:
                ticket_id = None
                if approve:
                    payload = json.loads(row["payload"])
                    ticket_id = secrets.token_hex(16)
                    t = now()
                    due = (
                        datetime.now(UTC) + timedelta(hours=SLA_HOURS[payload["priority"]])
                    ).isoformat()
                    c.execute(
                        "INSERT INTO tickets(id,ticket_no,title,description,requester,email,priority,status,category,source,created_at,updated_at,due_at,resolution) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            ticket_id,
                            self.tickets._ticket_number(),
                            payload["title"],
                            payload["description"],
                            requester,
                            payload.get("email"),
                            payload["priority"],
                            "open",
                            payload["category"],
                            "approved-agent",
                            t,
                            t,
                            due,
                            None,
                        ),
                    )
                    self.tickets._insert_event(
                        c, ticket_id, "created", requester, "人工确认后创建工单"
                    )
                c.execute(
                    "UPDATE agent_approvals SET status=?,ticket_id=?,updated_at=? WHERE id=?",
                    (status, ticket_id, now(), approval_id),
                )
            updated = c.execute(
                "SELECT * FROM agent_approvals WHERE id=?", (approval_id,)
            ).fetchone()
        return {
            "approval": self._public(updated),
            "ticket": self.tickets.get(ticket_id) if ticket_id else None,
        }

    def feedback(self, run_id, session, requester, feedback):
        with self.tickets._connect() as c:
            result = c.execute(
                "UPDATE agent_runs SET feedback=? WHERE id=? AND session=? AND requester=? AND status='completed'",
                (json.dumps(feedback), run_id, session, requester),
            )
            if not result.rowcount:
                raise KeyError("run not found")

    def evaluations(self, limit=100):
        with self.tickets._connect() as c:
            rows = c.execute(
                "SELECT id,status,trajectory,evaluation,feedback,created_at FROM agent_runs WHERE status='completed' ORDER BY created_at DESC LIMIT ?",
                (min(1000, max(1, limit)),),
            ).fetchall()
        return [
            {
                **dict(r),
                **{
                    key: json.loads(r[key]) if r[key] else None
                    for key in ("trajectory", "evaluation", "feedback")
                },
            }
            for r in rows
        ]


def fingerprint(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode()
    ).hexdigest()
