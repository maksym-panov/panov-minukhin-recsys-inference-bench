from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from . import runner, summarize, targets

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEVELS = "1,2,4,8,16,32,64"


async def _check(target, sessions: list[list[int]]) -> int:
    failures = 0
    async with runner._client(target) as http:
        for s in sessions:
            res = await runner.call(http, target, s)
            mark = "ok " if res["ok"] else "ERR"
            srv = "–" if res["server_ms"] is None else f"{res['server_ms']:.2f}"
            print(f"  {mark} status={res['status']} rtt={res['rtt_ms']:.1f} ms server={srv} ms {res['error']}")
            failures += 1 - res["ok"]
    return failures


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m bench", description="Replay the RecSys inference workload against any HTTP target.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="send a few requests and show the parsed response")
    c.add_argument("--target", required=True)
    c.add_argument("-n", type=int, default=3)

    r = sub.add_parser("run", help="run the stationary or bursty workload")
    r.add_argument("--target", required=True)
    r.add_argument("--mode", choices=["stationary", "bursty"], required=True)
    r.add_argument("--workload", default=str(ROOT / "workload"))
    r.add_argument("--out", default="results")
    r.add_argument("--levels", default=DEFAULT_LEVELS)
    r.add_argument("--requests-per-level", type=int, default=None)
    r.add_argument("--warmup", type=int, default=50)
    r.add_argument("--time-scale", type=float, default=1.0)
    r.add_argument("--max-seconds", type=float, default=None)

    s = sub.add_parser("summarize", help="compute p50/p95/p99, throughput and cost for all runs")
    s.add_argument("--results", default="results")

    a = p.parse_args()
    if a.cmd == "check":
        t = targets.load(a.target)
        with open(ROOT / "workload" / "stationary.json", encoding="utf-8") as fh:
            sessions = [row["session"] for row in json.load(fh)[: a.n]]
        print(f"{t.name}: {t.method} {t.url}")
        raise SystemExit(1 if asyncio.run(_check(t, sessions)) else 0)
    if a.cmd == "run":
        t = targets.load(a.target)
        levels = [int(x) for x in a.levels.split(",") if x]
        run_dir = runner.run(t, a.mode, Path(a.workload), Path(a.out), levels, a.requests_per_level,
                             a.warmup, a.time_scale, a.max_seconds)
        print(f"wrote {run_dir}")
    if a.cmd == "summarize":
        md = summarize.summarize(Path(a.results))
        print(md.read_text())
        print(f"wrote {md.parent / 'summary_stationary.csv'}, {md.parent / 'summary_bursty.csv'}, {md}")


if __name__ == "__main__":
    main()
