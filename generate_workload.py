from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

NUM_ITEMS = 10_000
MIN_LEN, MAX_LEN = 4, 24
LEVELS = [1, 2, 4, 8, 16, 32, 64]
REQUESTS_PER_LEVEL = 30_000
BASE_RPS = 20.0
BURSTY_SEED = 2024
PHASES = [
    (0, 300, 1.0, "base1"),
    (300, 360, 4.0, "spike4x"),
    (360, 600, 1.0, "base2"),
    (600, 660, 8.0, "spike8x"),
    (660, 900, 1.0, "base3"),
]


def make_session(rng: random.Random) -> list[int]:
    length = rng.randint(MIN_LEN, MAX_LEN)
    return [rng.randint(1, NUM_ITEMS) for _ in range(length)]


def stationary(level: int, total: int):
    root = random.Random(42 + level)
    workers = [random.Random(root.random()) for _ in range(level)]
    for i in range(total):
        w = i % level
        yield {"request_id": f"s{level:02d}-{i:05d}", "concurrency": level, "order": i,
               "worker": w, "worker_seq": i // level, "session": make_session(workers[w])}


def phase_at(t: float, base_rps: float) -> tuple[float, str]:
    for start, end, mult, label in PHASES:
        if start <= t < end:
            return base_rps * mult, label
    return base_rps, "tail"


def bursty(base_rps: float):
    rng = random.Random(BURSTY_SEED)
    t, i = 0.0, 0
    while t < PHASES[-1][1]:
        rate, label = phase_at(t, base_rps)
        t += rng.expovariate(rate)
        yield {"request_id": f"b-{i:05d}", "order": i, "t_send_s": round(t, 6),
               "phase": label, "session": make_session(rng)}
        i += 1


def write(path: Path, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("[\n")
        for r in rows:
            fh.write((",\n" if n else "") + json.dumps(r, separators=(",", ":")))
            n += 1
        fh.write("\n]\n")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="workload")
    p.add_argument("--requests-per-level", type=int, default=REQUESTS_PER_LEVEL)
    p.add_argument("--base-rps", type=float, default=BASE_RPS)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ns = write(out / "stationary.json",
               (r for lvl in LEVELS for r in stationary(lvl, a.requests_per_level)))
    nb = write(out / "bursty.json", bursty(a.base_rps))
    profile = {
        "payload_format": {"sessions": [["item_id", "..."]]},
        "num_items": NUM_ITEMS, "session_length": [MIN_LEN, MAX_LEN], "batch_size": 1,
        "stationary": {"levels": LEVELS, "requests_per_level": a.requests_per_level, "rows": ns},
        "bursty": {"base_rps": a.base_rps, "seed": BURSTY_SEED, "rows": nb,
                   "phases": [{"start_s": s, "end_s": e, "multiplier": m, "label": l} for s, e, m, l in PHASES]},
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(f"stationary: {ns} requests, bursty: {nb} requests -> {out}")


if __name__ == "__main__":
    main()
