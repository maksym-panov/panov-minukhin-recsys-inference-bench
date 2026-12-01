from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

BOOTSTRAP = 1000
STATIONARY_COLUMNS = ["target", "concurrency", "n", "ok_rate", "mean_ms", "p50_ms", "p95_ms", "p99_ms",
                      "p95_ci_low", "p95_ci_high", "server_p50_ms", "server_p95_ms",
                      "rps", "rps_measured", "usd_per_1k"]
BURSTY_COLUMNS = ["target", "phase", "n", "ok_rate", "mean_ms", "p50_ms", "p95_ms", "p99_ms",
                  "server_p50_ms", "server_p95_ms"]
PHASE_ORDER = ["base1", "spike4x", "base2", "spike8x", "base3", "tail"]


def bootstrap_ci(arr: np.ndarray, q: float, n: int = BOOTSTRAP) -> tuple[float, float]:
    if len(arr) < 30:
        return float("nan"), float("nan")
    rng = np.random.default_rng(123)
    samples = rng.choice(arr, size=(n, min(len(arr), 5000)), replace=True)
    qs = np.quantile(samples, q, axis=1)
    return float(np.quantile(qs, 0.025)), float(np.quantile(qs, 0.975))


def usd_per_1k(pricing: dict, concurrency: int, rtt: np.ndarray, srv: np.ndarray) -> float:
    model = pricing.get("model")
    if not model or len(rtt) == 0:
        return float("nan")
    if model == "per_hour":
        if pricing.get("usd_per_hour") is None:
            return float("nan")
        rps = concurrency * 1000.0 / float(np.mean(rtt))
        return float(pricing["usd_per_hour"]) / (rps * 3600.0) * 1000.0
    if model == "per_request":
        if pricing.get("usd_per_request") is None and pricing.get("usd_per_second") is None:
            return float("nan")
        source = pricing.get("billed_duration", "server_ms")
        billed = srv[~np.isnan(srv)] if source == "server_ms" else rtt
        if len(billed) == 0:
            billed = rtt
        billed = np.maximum(billed, float(pricing.get("min_billed_ms", 1.0)))
        per_req = float(pricing.get("usd_per_request") or 0.0) + float(pricing.get("usd_per_second") or 0.0) * billed / 1000.0
        return float(np.mean(per_req) * 1000.0)
    raise ValueError(f"unknown pricing model {model!r}")


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    ok = [r for r in rows if r["ok"] == "1"]
    rtt = np.array([float(r["rtt_ms"]) for r in ok], dtype=float)
    srv = np.array([float(r["server_ms"]) if r["server_ms"] else math.nan for r in ok], dtype=float)
    return rtt, srv


def _q(arr: np.ndarray, q: float) -> float:
    arr = arr[~np.isnan(arr)]
    return float(np.quantile(arr, q)) if len(arr) else float("nan")


def summarize_target(run_dir: Path) -> tuple[list[dict], list[dict]]:
    meta = json.loads((run_dir / "meta.json").read_text())
    name = meta["target"]["name"]
    pricing = meta["target"].get("pricing", {})
    st, bu = [], []
    if (run_dir / "stationary.csv").exists():
        rows = _read(run_dir / "stationary.csv")
        walls = {lv["concurrency"]: lv["wall_s"] for lv in meta["runs"]["stationary"]["levels"]}
        for conc in sorted({int(r["concurrency"]) for r in rows}):
            g = [r for r in rows if int(r["concurrency"]) == conc]
            rtt, srv = _arrays(g)
            if len(rtt) == 0:
                st.append({"target": name, "concurrency": conc, "n": len(g), "ok_rate": 0.0})
                continue
            lo, hi = bootstrap_ci(rtt, 0.95)
            st.append({"target": name, "concurrency": conc, "n": len(g), "ok_rate": len(rtt) / len(g),
                       "mean_ms": float(np.mean(rtt)), "p50_ms": _q(rtt, 0.5), "p95_ms": _q(rtt, 0.95),
                       "p99_ms": _q(rtt, 0.99), "p95_ci_low": lo, "p95_ci_high": hi,
                       "server_p50_ms": _q(srv, 0.5), "server_p95_ms": _q(srv, 0.95),
                       "rps": conc * 1000.0 / float(np.mean(rtt)),
                       "rps_measured": len(rtt) / walls[conc] if walls.get(conc) else float("nan"),
                       "usd_per_1k": usd_per_1k(pricing, conc, rtt, srv)})
    if (run_dir / "bursty.csv").exists():
        rows = _read(run_dir / "bursty.csv")
        phases = sorted({r["phase"] for r in rows}, key=lambda p: PHASE_ORDER.index(p) if p in PHASE_ORDER else 99)
        for ph in phases:
            g = [r for r in rows if r["phase"] == ph]
            rtt, srv = _arrays(g)
            bu.append({"target": name, "phase": ph, "n": len(g), "ok_rate": len(rtt) / len(g) if g else 0.0,
                       "mean_ms": float(np.mean(rtt)) if len(rtt) else float("nan"),
                       "p50_ms": _q(rtt, 0.5), "p95_ms": _q(rtt, 0.95), "p99_ms": _q(rtt, 0.99),
                       "server_p50_ms": _q(srv, 0.5), "server_p95_ms": _q(srv, 0.95)})
    return st, bu


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _fmt(v, digits=1) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "–"
        if abs(v) < 0.01:
            return f"{v:.6f}"
        return f"{v:,.{digits}f}".replace(",", " ")
    return str(v)


def _markdown(st: list[dict], bu: list[dict]) -> str:
    lines = ["# Benchmark summary", ""]
    if st:
        lines += ["## Stationary (closed loop)", "",
                  "| target | concurrency | n | ok | p50, ms | p95, ms (95% CI) | p99, ms | server p50, ms | req/s | USD / 1k |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in st:
            ci = f"{_fmt(r.get('p95_ms', math.nan))} ({_fmt(r.get('p95_ci_low', math.nan))}–{_fmt(r.get('p95_ci_high', math.nan))})"
            lines.append(f"| {r['target']} | {r['concurrency']} | {r['n']} | {r['ok_rate']:.1%} | "
                         f"{_fmt(r.get('p50_ms', math.nan))} | {ci} | {_fmt(r.get('p99_ms', math.nan))} | "
                         f"{_fmt(r.get('server_p50_ms', math.nan), 2)} | {_fmt(r.get('rps', math.nan))} | "
                         f"{_fmt(r.get('usd_per_1k', math.nan), 4)} |")
        lines.append("")
    if bu:
        lines += ["## Bursty (open loop)", "",
                  "| target | phase | n | ok | p50, ms | p95, ms | p99, ms | server p50, ms |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in bu:
            lines.append(f"| {r['target']} | {r['phase']} | {r['n']} | {r['ok_rate']:.1%} | "
                         f"{_fmt(r['p50_ms'])} | {_fmt(r['p95_ms'])} | {_fmt(r['p99_ms'])} | "
                         f"{_fmt(r['server_p50_ms'], 2)} |")
        lines.append("")
    return "\n".join(lines)


def summarize(results_dir: Path) -> Path:
    if not results_dir.is_dir():
        raise SystemExit(f"no results in {results_dir}/: run `python -m bench run ...` first, "
                         f"or pass --results <folder>")
    st_all, bu_all = [], []
    for run_dir in sorted(p for p in results_dir.iterdir() if (p / "meta.json").exists()):
        st, bu = summarize_target(run_dir)
        st_all += st
        bu_all += bu
    if not st_all and not bu_all:
        raise SystemExit(f"no runs found in {results_dir}")
    _write_csv(results_dir / "summary_stationary.csv", STATIONARY_COLUMNS, st_all)
    _write_csv(results_dir / "summary_bursty.csv", BURSTY_COLUMNS, bu_all)
    md = results_dir / "summary.md"
    md.write_text(_markdown(st_all, bu_all) + "\n")
    return md
