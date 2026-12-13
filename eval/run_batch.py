"""Run the loop over A2A for a list of topics, N times each, one JSON line per run.

    python3 eval/run_batch.py OUT.jsonl N "topic one" "topic two" ...

Needs make serve and make local. Searches per run are the new `web_search` lines in
.run/researcher.log (runs are sequential, so each run's lines are its own).
Every line carries the versions it ran on.
"""

import asyncio
import json
import os
import sys
import time
from importlib.metadata import version

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "agents"))
from orchestrator import REMOTE_FAILURE, read_verdict, run  # noqa: E402

LOG = os.path.join(ROOT, ".run", "researcher.log")
ENV = {p: version(p) for p in ("strands-agents", "a2a-sdk", "openai")}


def searches() -> list[str]:
    with open(LOG, errors="replace") as f:
        return [line.split("query=", 1)[1].rsplit(" pages=", 1)[0] for line in f if "web_search query=" in line]


def is_json(text: str) -> bool:
    try:
        json.loads(text[text.index("{") : text.rindex("}") + 1])
        return True
    except ValueError:
        return False


async def one(topic: str) -> dict:
    before = len(searches())
    t0 = time.time()
    _, result, stages = await run(topic)
    judge = [t for n, _, t in stages if n == "judge"]
    course = next((t for n, _, t in stages if n == "content_builder"), "")
    return {
        "topic": topic,
        "status": str(result.status),
        "total_s": round(time.time() - t0, 1),
        "order": [n for n, _, _ in stages],
        "stage_s": [round(s, 1) for _, s, _ in stages],
        "verdicts": [read_verdict(t) for t in judge],
        "judge_json": [is_json(t) for t in judge],
        "judge_replies": judge,
        "remote_failures": [n for n, _, t in stages if t == REMOTE_FAILURE],
        "searches": searches()[before:],
        "course_chars": len(course),
        "course_h1": course.lstrip().startswith("# "),
        "course_h2": sum(1 for line in course.splitlines() if line.startswith("## ")),
        "env": ENV,
    }


def main(out: str, n: int, topics: list[str]) -> None:
    with open(out, "a") as f:
        for i in range(n):
            for topic in topics:
                rec = asyncio.run(one(topic)) | {"rep": i + 1}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(rec["topic"], rec["rep"], rec["total_s"], rec["verdicts"], len(rec["searches"]), rec["course_chars"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
