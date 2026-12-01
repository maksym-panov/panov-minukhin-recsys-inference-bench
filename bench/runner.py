from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

from .targets import Target

COLUMNS = ["experiment", "concurrency", "phase", "request_id", "t_send_s",
           "rtt_ms", "server_ms", "status", "ok", "error"]


def load_workload(workload_dir: Path, mode: str) -> list[dict]:
    with open(workload_dir / f"{mode}.json", encoding="utf-8") as fh:
        return json.load(fh)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


async def call(http: aiohttp.ClientSession, target: Target, session_ids: list[int]) -> dict:
    body = target.body(session_ids)
    headers = target.request_headers(body)
    t0 = time.perf_counter()
    try:
        async with http.request(target.method, target.url, data=body, headers=headers) as r:
            text = await r.text()
            rtt = (time.perf_counter() - t0) * 1000.0
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            srv = target.server_ms(payload) if payload is not None else None
            ok = 200 <= r.status < 300 and srv is not None
            err = "" if ok else (text[:200].replace("\n", " ") or f"HTTP {r.status}")
            return {"rtt_ms": rtt, "server_ms": srv, "status": r.status, "ok": int(ok), "error": err}
    except Exception as exc:
        return {"rtt_ms": (time.perf_counter() - t0) * 1000.0, "server_ms": None,
                "status": 0, "ok": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}


def _row(experiment, concurrency, phase, request_id, t_send, res) -> list:
    return [experiment, concurrency, phase, request_id, f"{t_send:.6f}", f"{res['rtt_ms']:.3f}",
            "" if res["server_ms"] is None else f"{res['server_ms']:.3f}",
            res["status"], res["ok"], res["error"]]


def _client(target: Target) -> aiohttp.ClientSession:
    return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                 timeout=aiohttp.ClientTimeout(total=target.timeout_s))


async def warmup(http, target: Target, rows: list[dict], n: int) -> int:
    ok = 0
    for r in rows[:n]:
        ok += (await call(http, target, r["session"]))["ok"]
    return ok


async def stationary(target: Target, rows: list[dict], levels: list[int], per_level: int | None,
                     warmup_n: int, writer) -> list[dict]:
    report = []
    async with _client(target) as http:
        if warmup_n:
            ok = await warmup(http, target, [r for r in rows if r["concurrency"] == levels[0]], warmup_n)
            print(f"  warmup: {ok}/{warmup_n} ok", flush=True)
        for lvl in levels:
            level_rows = [r for r in rows if r["concurrency"] == lvl]
            if not level_rows:
                raise SystemExit(f"workload has no requests for concurrency {lvl}")
            if per_level:
                level_rows = [r for r in level_rows if r["order"] < per_level]
            streams: dict[int, list[dict]] = {}
            for r in level_rows:
                streams.setdefault(r["worker"], []).append(r)
            start = time.perf_counter()

            async def worker(stream):
                for r in stream:
                    t_send = time.perf_counter() - start
                    res = await call(http, target, r["session"])
                    writer.writerow(_row("stationary", lvl, "", r["request_id"], t_send, res))

            await asyncio.gather(*(worker(sorted(s, key=lambda x: x["worker_seq"])) for s in streams.values()))
            wall = time.perf_counter() - start
            report.append({"concurrency": lvl, "requests": len(level_rows), "wall_s": wall})
            print(f"  concurrency={lvl:<3} requests={len(level_rows):<6} wall={wall:7.1f}s "
                  f"throughput={len(level_rows) / wall:7.1f} req/s", flush=True)
    return report


async def bursty(target: Target, rows: list[dict], time_scale: float, max_seconds: float | None,
                 warmup_n: int, writer) -> list[dict]:
    if max_seconds is not None:
        rows = [r for r in rows if r["t_send_s"] * time_scale <= max_seconds]
    async with _client(target) as http:
        if warmup_n:
            ok = await warmup(http, target, rows, warmup_n)
            print(f"  warmup: {ok}/{warmup_n} ok", flush=True)
        start = time.perf_counter()
        lag = []

        async def fire(r, t_send):
            res = await call(http, target, r["session"])
            writer.writerow(_row("bursty", "", r["phase"], r["request_id"], t_send, res))

        tasks = []
        for i, r in enumerate(rows):
            due = r["t_send_s"] * time_scale
            delay = due - (time.perf_counter() - start)
            if delay > 0:
                await asyncio.sleep(delay)
            t_send = time.perf_counter() - start
            lag.append(t_send - due)
            tasks.append(asyncio.create_task(fire(r, t_send)))
            if i and i % 2000 == 0:
                print(f"  sent={i:<6} t={t_send:7.1f}s in_flight={sum(not t.done() for t in tasks)}", flush=True)
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - start
    lag.sort()
    report = [{"requests": len(rows), "wall_s": wall, "time_scale": time_scale,
               "send_lag_p50_s": lag[len(lag) // 2] if lag else 0.0,
               "send_lag_max_s": lag[-1] if lag else 0.0}]
    print(f"  bursty requests={len(rows)} wall={wall:.1f}s send_lag_max={report[0]['send_lag_max_s']:.3f}s",
          flush=True)
    return report


def run(target: Target, mode: str, workload_dir: Path, out_dir: Path, levels: list[int],
        per_level: int | None, warmup_n: int, time_scale: float, max_seconds: float | None) -> Path:
    rows = load_workload(workload_dir, mode)
    run_dir = out_dir / target.name
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    csv_path = run_dir / f"{mode}.csv"
    print(f"{target.name}: {mode} -> {csv_path}", flush=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        if mode == "stationary":
            report = asyncio.run(stationary(target, rows, levels, per_level, warmup_n, w))
        else:
            report = asyncio.run(bursty(target, rows, time_scale, max_seconds, warmup_n, w))
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"target": target.public(), "client": {"python": sys.version.split()[0],
                 "platform": platform.platform(), "aiohttp": aiohttp.__version__}})
    meta.setdefault("runs", {})[mode] = {
        "started_utc": started, "workload_sha256": sha256(workload_dir / f"{mode}.json"),
        "warmup_requests": warmup_n, "levels": report}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return run_dir
