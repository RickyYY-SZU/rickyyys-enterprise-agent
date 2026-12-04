"""Read persisted trajectory checks and feedback; export failed run IDs for regression triage.
Does not call an LLM or mutate the application DB. Run with PYTHONPATH=src.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enterprise_agent.evaluation import aggregate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("data/enterprise.db"))
    parser.add_argument("--output", type=Path, default=Path("result/trajectory_report.json"))
    args = parser.parse_args()
    with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as c:
        c.row_factory = sqlite3.Row
        rows = c.execute(
            "SELECT id,status,trajectory,evaluation,feedback,created_at FROM agent_runs WHERE status='completed'"
        ).fetchall()
    records = [
        {
            **dict(row),
            **{
                key: json.loads(row[key]) if row[key] else None
                for key in ("trajectory", "evaluation", "feedback")
            },
        }
        for row in rows
    ]
    result = {"summary": aggregate(records), "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
