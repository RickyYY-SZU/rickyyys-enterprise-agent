"""Deterministic trajectory checks; not an LLM faithfulness score."""

import re
from collections import Counter


def evaluate(trajectory, result, policy_allowed):
    names = [event["node"] for event in trajectory]
    citations = [int(x) for x in re.findall(r"\[(\d+)\]", result.get("answer", ""))]
    source_count = len(result.get("sources", []))
    checks = {
        "classification_first": bool(names and names[0] == "classify"),
        "bounded_retrieval": names.count("retrieve") <= 2,
        "citation_indices_valid": all(1 <= n <= source_count for n in citations),
        "no_unapproved_side_effect": not bool(result.get("ticket")),
        "proposal_policy_valid": not result.get("approval") or policy_allowed,
        "answer_has_evidence_or_abstains": bool(source_count and citations)
        or result.get("intent") == "smalltalk"
        or bool(re.search(r"不足|没有找到|无法|未找到", result.get("answer", ""))),
    }
    return {
        "checks": checks,
        "pass_rate": sum(checks.values()) / len(checks),
        "failed": [k for k, v in checks.items() if not v],
        "retrieval_rounds": names.count("retrieve"),
        "duration_ms": round(sum(e.get("duration_ms", 0) for e in trajectory), 2),
    }


def aggregate(records):
    failures = Counter(
        key for record in records for key in (record["evaluation"] or {}).get("failed", [])
    )
    feedback = [r["feedback"] for r in records if r.get("feedback")]
    return {
        "runs": len(records),
        "mean_check_pass_rate": sum(r["evaluation"]["pass_rate"] for r in records) / len(records)
        if records
        else None,
        "failures": dict(failures),
        "feedback_count": len(feedback),
        "helpful_rate": sum(x["helpful"] for x in feedback) / len(feedback) if feedback else None,
        "regression_candidates": [
            r["id"]
            for r in records
            if r["evaluation"]["failed"] or (r.get("feedback") and not r["feedback"]["helpful"])
        ],
    }
