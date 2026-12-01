from __future__ import annotations

import base64
import csv
import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .summarize import PHASE_ORDER, summarize_target

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
           "#CCB974", "#64B5CD", "#1F3A68", "#A0522D", "#2E7D32", "#7B1FA2", "#00838F", "#F9A825"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p"]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1))]
HATCHES = ["++", "xxx", "...", "///", "\\\\\\", "ooo", "**", "||", "--", ""]
NONE_LABEL = "no target meets budget"
HOURS_PER_YEAR = 24 * 365


@dataclass
class Assumptions:
    ok_threshold: float = 0.99
    peak_factor: float = 2.0
    volumes: tuple = (1e6, 2e6, 5e6, 1e7)
    mc_median: float = 2e6
    mc_sigma: float = 0.55
    mc_n: int = 10_000
    tree_n: int = 5000
    tree_volume: tuple = (1e4, 1e8)
    tree_budget_ms: tuple = (30.0, 500.0)
    tree_peak: tuple = (1.0, 10.0)


@dataclass
class Target:
    name: str
    pricing: dict
    levels: list[dict]
    phases: list[dict]
    bursty_rows: list[dict] = field(default_factory=list)
    style: dict = field(default_factory=dict)

    @property
    def model(self) -> str | None:
        return self.pricing.get("model")

    @property
    def priced(self) -> bool:
        if self.model == "per_hour":
            return self.pricing.get("usd_per_hour") is not None
        if self.model == "per_request":
            return any(self.pricing.get(k) is not None for k in ("usd_per_request", "usd_per_second"))
        return False

    def good_levels(self, ok_threshold: float) -> list[dict]:
        return [lv for lv in self.levels if lv.get("ok_rate", 0) >= ok_threshold and "p95_ms" in lv]

    def capacity_rps(self, ok_threshold: float, budget_ms: float | None = None) -> float:
        lv = [x for x in self.good_levels(ok_threshold) if budget_ms is None or x["p95_ms"] <= budget_ms]
        return max((x["rps"] for x in lv), default=0.0)

    def worst_p95(self, ok_threshold: float) -> float:
        return max((x["p95_ms"] for x in self.good_levels(ok_threshold)), default=math.inf)

    def usd_per_request(self) -> float:
        vals = [(lv["usd_per_1k"], lv["n"]) for lv in self.levels
                if not math.isnan(lv.get("usd_per_1k", math.nan))]
        if not vals:
            return math.nan
        return sum(v * n for v, n in vals) / sum(n for _, n in vals) / 1000.0


def load_targets(results_dir: Path) -> list[Target]:
    if not results_dir.is_dir():
        raise SystemExit(f"no results in {results_dir}/: run `python -m bench run ...` first, "
                         f"or pass --results <folder>")
    out = []
    for run_dir in sorted(p for p in results_dir.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((run_dir / "meta.json").read_text())
        st, bu = summarize_target(run_dir)
        rows = []
        if (run_dir / "bursty.csv").exists():
            with open(run_dir / "bursty.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
        out.append(Target(meta["target"]["name"], meta["target"].get("pricing") or {}, st, bu, rows))
    if not out:
        raise SystemExit(f"no runs found in {results_dir}")
    for i, t in enumerate(out):
        t.style = {"color": PALETTE[i % len(PALETTE)], "marker": MARKERS[i % len(MARKERS)],
                   "linestyle": LINESTYLES[i % len(LINESTYLES)], "hatch": HATCHES[i % len(HATCHES)]}
    return out


def yearly_cost(t: Target, daily: np.ndarray, peak: np.ndarray | float, a: Assumptions,
                budget_ms: float | None = None) -> np.ndarray:
    daily = np.asarray(daily, dtype=float)
    if t.model == "per_hour":
        cap = t.capacity_rps(a.ok_threshold, budget_ms)
        if cap <= 0:
            return np.full_like(daily, np.nan)
        peak_rps = daily / 86400.0 * np.asarray(peak, dtype=float)
        instances = np.maximum(1.0, np.ceil(peak_rps / cap))
        return instances * float(t.pricing["usd_per_hour"]) * HOURS_PER_YEAR
    if t.model == "per_request":
        if budget_ms is not None and t.worst_p95(a.ok_threshold) > budget_ms:
            return np.full_like(daily, np.nan)
        return daily * 365.0 * t.usd_per_request()
    return np.full_like(daily, np.nan)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _legend(ax) -> None:
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, framealpha=0.9)


def _line(ax, t: Target, x, y, **kw):
    ax.plot(x, y, color=t.style["color"], marker=t.style["marker"], linestyle=t.style["linestyle"],
            markersize=6, linewidth=1.8, label=t.name, **kw)


def fig_latency(plt, targets, metric: str, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5))
    for t in targets:
        lv = [x for x in t.levels if metric in x]
        if lv:
            _line(ax, t, [x["concurrency"] for x in lv], [x[metric] for x in lv])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("concurrency")
    ax.set_ylabel(f"{metric.replace('_ms', '')} latency, ms")
    ax.set_title(title)
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_throughput(plt, targets, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5))
    for t in targets:
        lv = [x for x in t.levels if "rps" in x]
        if lv:
            _line(ax, t, [x["concurrency"] for x in lv], [x["rps"] for x in lv])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("concurrency")
    ax.set_ylabel("throughput, req/s")
    ax.set_title("Throughput versus concurrency")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def fig_cost_per_1k(plt, targets, path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(10.5, 5))
    drawn = False
    for t in targets:
        lv = [x for x in t.levels if not math.isnan(x.get("usd_per_1k", math.nan))]
        if lv:
            _line(ax, t, [x["concurrency"] for x in lv], [x["usd_per_1k"] for x in lv])
            drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("concurrency")
    ax.set_ylabel("USD per 1,000 requests")
    ax.set_title("Cost per 1,000 requests versus concurrency")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_bursty(plt, targets, path: Path) -> bool:
    runs = [t for t in targets if t.bursty_rows]
    if not runs:
        return False
    fig, axes = plt.subplots(len(runs), 1, figsize=(12, 3 * len(runs)), sharex=True, squeeze=False)
    for ax, t in zip(axes[:, 0], runs):
        ok = [r for r in t.bursty_rows if r["ok"] == "1"]
        bad = [r for r in t.bursty_rows if r["ok"] != "1"]
        ax.scatter([float(r["t_send_s"]) for r in ok], [float(r["rtt_ms"]) for r in ok],
                   s=4, alpha=0.4, color="#333333", marker=".", label="successful request")
        if bad:
            ax.scatter([float(r["t_send_s"]) for r in bad], [max(float(r["rtt_ms"] or 1.0), 1.0) for r in bad],
                       s=10, color="#C44E52", marker="x", label="failed request")
        for ph in sorted({r["phase"] for r in t.bursty_rows},
                         key=lambda p: PHASE_ORDER.index(p) if p in PHASE_ORDER else 99):
            ts = [float(r["t_send_s"]) for r in t.bursty_rows if r["phase"] == ph]
            spike = "spike" in ph
            ax.axvspan(min(ts), max(ts), alpha=0.10 if spike else 0.03,
                       facecolor="red" if spike else "blue", hatch="xx" if spike else "",
                       edgecolor="black" if spike else "none", linewidth=0.0)
        ax.set_yscale("log")
        ax.set_ylabel("RTT, ms")
        ax.set_title(t.name)
        ax.legend(fontsize=8, loc="upper left")
    axes[-1, 0].set_xlabel("time since start of run, s (shaded: 4x and 8x spikes)")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


def fig_breakeven(plt, priced, a: Assumptions, path: Path) -> None:
    w = np.logspace(4, 8, 400)
    fig, ax = plt.subplots(figsize=(11, 5))
    for t in priced:
        _line(ax, t, w, yearly_cost(t, w, a.peak_factor, a), markevery=50)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("requests per day")
    ax.set_ylabel("yearly cost, USD")
    ax.set_title(f"Yearly cost versus daily volume (peak-to-mean ratio {a.peak_factor:g})")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def monte_carlo(priced, a: Assumptions) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2026)
    daily = rng.lognormal(mean=math.log(a.mc_median), sigma=a.mc_sigma, size=a.mc_n)
    return {t.name: yearly_cost(t, daily, a.peak_factor, a) for t in priced}


def _kde_log10(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    x = np.log10(values)
    h = max(float(np.std(x)) * len(x) ** -0.2, 1e-3)
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(x) * h * math.sqrt(2 * math.pi))


def fig_tco(plt, priced, tco: dict[str, np.ndarray], a: Assumptions, path: Path) -> None:
    clean = {t.name: tco[t.name][~np.isnan(tco[t.name])] for t in priced}
    spread = [t for t in priced if t.model == "per_request" and len(clean[t.name])
              and np.ptp(np.log10(clean[t.name])) > 1e-6]
    fixed = [t for t in priced if t not in spread and len(clean[t.name])]
    allv = np.concatenate([v for v in clean.values() if len(v)])
    grid = np.linspace(math.log10(allv.min()) - 0.3, math.log10(allv.max()) + 0.3, 600)
    fig, ax = plt.subplots(figsize=(13, 5.6))
    top = 0.0
    for t in spread:
        d = _kde_log10(clean[t.name], grid)
        top = max(top, float(d.max()))
        ax.fill_between(10 ** grid, d, color=t.style["color"], alpha=0.30, hatch=t.style["hatch"],
                        edgecolor=t.style["color"], linewidth=0.0)
        ax.plot(10 ** grid, d, color=t.style["color"], linewidth=1.8, label=t.name)
    top = top or 1.0
    for t in fixed:
        vals = clean[t.name]
        v = float(np.median(vals))
        p95 = float(np.quantile(vals, 0.95))
        text = (f"= \\${v:,.0f}/year" if np.ptp(vals) == 0
                else f"median \\${v:,.0f}, p95 \\${p95:,.0f}/year")
        ax.plot([v, v], [0, top], color=t.style["color"], linestyle=t.style["linestyle"], linewidth=3.4,
                marker=t.style["marker"], markevery=[1], markersize=9, zorder=5,
                label=f"{t.name} ({text})")
    ax.set_xscale("log")
    ax.set_ylim(0, top * 1.12)
    ax.set_xlabel("yearly cost, USD")
    ax.set_ylabel("probability density")
    ax.set_title(f"Yearly cost distribution (Monte Carlo, N = {a.mc_n:,})")
    _legend(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def tree_dataset(priced, a: Assumptions):
    rng = np.random.default_rng(7)
    lo, hi = (math.log10(v) for v in a.tree_volume)
    daily = 10 ** rng.uniform(lo, hi, a.tree_n)
    budget = rng.uniform(*a.tree_budget_ms, a.tree_n)
    peak = rng.uniform(*a.tree_peak, a.tree_n)
    names = [t.name for t in priced] + [NONE_LABEL]
    y = np.empty(a.tree_n, dtype=int)
    for i in range(a.tree_n):
        costs = [float(yearly_cost(t, np.array([daily[i]]), peak[i], a, budget[i])[0]) for t in priced]
        finite = [(c, j) for j, c in enumerate(costs) if not math.isnan(c)]
        y[i] = min(finite)[1] if finite else len(priced)
    return np.column_stack([daily, budget, peak]), y, names


FEATURES = ["requests_per_day", "p95_budget_ms", "peak_to_mean"]
FEATURES_SHORT = ["requests/day", "p95 budget", "peak/mean"]


def _threshold(fi: int, thr: float) -> str:
    if fi == 0:
        return f"{thr / 1e6:.2f} M" if thr >= 1e6 else f"{thr / 1e3:.0f} k"
    if fi == 1:
        return f"{thr:.0f} ms"
    return f"{thr:.1f}"


def _collapsed(clf) -> tuple[np.ndarray, np.ndarray, list[int]]:
    t = clf.tree_
    left, right = t.children_left.copy(), t.children_right.copy()
    cls = [int(clf.classes_[int(np.argmax(t.value[n][0]))]) for n in range(t.node_count)]

    def uniform(n: int) -> int | None:
        if left[n] == -1:
            return cls[n]
        a, b = uniform(left[n]), uniform(right[n])
        if a is not None and a == b:
            left[n] = right[n] = -1
            cls[n] = a
            return a
        return None

    uniform(0)
    return left, right, cls


def tree_text(clf, class_names) -> str:
    t = clf.tree_
    left, right, cls = _collapsed(clf)
    lines: list[str] = []

    def walk(n: int, indent: str) -> None:
        if left[n] == -1:
            lines.append(f"{indent}=> {class_names[cls[n]]} (n = {int(t.n_node_samples[n])})")
            return
        fi, thr = int(t.feature[n]), float(t.threshold[n])
        lines.append(f"{indent}if {FEATURES[fi]} <= {_threshold(fi, thr)}:")
        walk(left[n], indent + "    ")
        lines.append(f"{indent}else:")
        walk(right[n], indent + "    ")

    walk(0, "")
    return "\n".join(lines) + "\n"


def render_tree(plt, clf, class_names, colors, path: Path, title: str) -> None:
    t = clf.tree_
    left, right, cls_of = _collapsed(clf)
    leaves: list[int] = []
    depth: dict[int, int] = {}
    ypos: dict[int, float] = {}

    def walk(n: int, d: int) -> float:
        depth[n] = d
        if left[n] == -1:
            leaves.append(n)
            ypos[n] = float(len(leaves) - 1)
        else:
            ypos[n] = (walk(left[n], d + 1) + walk(right[n], d + 1)) / 2.0
        return ypos[n]

    walk(0, 0)
    max_d = max(depth.values())
    fig, ax = plt.subplots(figsize=(3.0 + 2.6 * max_d, max(4.0, 1.05 * len(leaves) + 1.5)))

    def label(n: int) -> tuple[str, str]:
        cls = cls_of[n]
        ns = int(t.n_node_samples[n])
        if left[n] == -1:
            return f"{class_names[cls]}\nn = {ns}", colors[cls]
        fi = int(t.feature[n])
        return f"{FEATURES_SHORT[fi]} \u2264 {_threshold(fi, float(t.threshold[n]))}\nn = {ns}", "#FFFFFF"

    for n in depth:
        if left[n] == -1:
            continue
        for c, word in ((left[n], "yes"), (right[n], "no")):
            ax.plot([depth[n], depth[c]], [ypos[n], ypos[c]], color="#555555", lw=1.0, zorder=1)
            ax.text(depth[n] + 0.5, ypos[n] + 0.55 * (ypos[c] - ypos[n]), word, fontsize=8,
                    ha="center", va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    for n in depth:
        text, color = label(n)
        ax.text(depth[n], ypos[n], text, fontsize=9, ha="center", va="center", zorder=2,
                bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="black", lw=0.8))
    ax.set_xlim(-0.7, max_d + 0.7)
    ax.set_ylim(-0.8, len(leaves) - 0.2)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def decision_tree(plt, priced, a: Assumptions, out: Path) -> dict:
    from sklearn.tree import DecisionTreeClassifier

    X, y, names = tree_dataset(priced, a)
    colors = [t.style["color"] for t in priced] + ["#DDDDDD"]
    clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=0).fit(X, y)
    (out / "decision_tree.txt").write_text(tree_text(clf, names))
    render_tree(plt, clf, names, colors, out / "decision_tree.png", "Recommended target")
    info = {"accuracy": float(clf.score(X, y)), "shares": {}, "subtrees": []}
    for i, n in enumerate(names):
        share = float(np.mean(y == i))
        if share > 0:
            info["shares"][n] = share
    left, _, _ = _collapsed(clf)
    if left[0] != -1 and tree_text(clf, names).count("=>") > 8:
        fi, thr = int(clf.tree_.feature[0]), float(clf.tree_.threshold[0])
        mask = X[:, fi] <= thr
        for m, side, fname in ((mask, "\u2264", "decision_tree_left.png"), (~mask, ">", "decision_tree_right.png")):
            if len(set(y[m])) < 2:
                continue
            sub = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=0).fit(X[m], y[m])
            caption = f"Subtree for {FEATURES_SHORT[fi]} {side} {_threshold(fi, thr)}"
            render_tree(plt, sub, names, colors, out / fname, caption)
            info["subtrees"].append((fname, caption))
    return info


CSS = """
body { background: #fff; color: #1f1f1f; font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 0; line-height: 1.45; }
header { padding: 26px 48px 16px; border-bottom: 3px solid #4C72B0; }
h1 { margin: 0 0 6px; font-size: 26px; }
header p { margin: 0; color: #555; }
main { padding: 8px 48px 48px; max-width: 1320px; }
h2 { color: #4C72B0; font-size: 21px; margin: 34px 0 10px; }
h3 { font-size: 16px; margin: 20px 0 6px; }
table { border-collapse: collapse; font-size: 14px; margin-bottom: 8px; }
th, td { border: 1px solid #bbb; padding: 4px 10px; }
th { background: #f2f4f8; text-align: left; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 24px; }
figure { margin: 0; border: 1px solid #ddd; padding: 10px; }
figure img { width: 100%; height: auto; display: block; }
figcaption { text-align: center; margin-top: 6px; font-size: 14px; color: #333; }
.wide { grid-column: 1 / -1; }
ul.notes li { margin-bottom: 4px; }
"""


def _esc(v) -> str:
    return html.escape(str(v))


def _num(v, digits=1) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    if isinstance(v, float) and 0 < abs(v) < 0.01:
        return f"{v:.6f}"
    return f"{v:,.{digits}f}"


def _table(headers, rows, numeric_from=1) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f'<td{" class=num" if i >= numeric_from else ""}>{_esc(c)}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _ref_level(t: Target, ref: int) -> dict | None:
    lv = [x for x in t.levels if "p50_ms" in x and x["concurrency"] <= ref]
    return max(lv, key=lambda x: x["concurrency"]) if lv else None


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _figure(path: Path, caption: str, wide: bool = False) -> str:
    cls = ' class="wide"' if wide else ""
    return (f'<figure{cls}><img src="{_img(path)}" alt="{_esc(caption)}">'
            f"<figcaption>{_esc(caption)}</figcaption></figure>")


def report(results_dir: Path, a: Assumptions, ref_concurrency: int = 8) -> Path:
    plt = _plt()
    targets = load_targets(results_dir)
    out = results_dir / "report"
    out.mkdir(parents=True, exist_ok=True)
    priced = [t for t in targets if t.priced and t.good_levels(a.ok_threshold)]
    unpriced = [t.name for t in targets if t not in priced]

    figs: list[str] = []
    for metric, title in (("p50_ms", "Median latency (p50) versus concurrency"),
                          ("p95_ms", "Tail latency (p95) versus concurrency"),
                          ("p99_ms", "Tail latency (p99) versus concurrency")):
        p = out / f"latency_{metric[:3]}.png"
        fig_latency(plt, targets, metric, title, p)
        figs.append(_figure(p, title))
    fig_throughput(plt, targets, out / "throughput.png")
    figs.append(_figure(out / "throughput.png", "Throughput versus concurrency"))
    if fig_cost_per_1k(plt, targets, out / "cost_per_1k.png"):
        figs.append(_figure(out / "cost_per_1k.png", "Cost per 1,000 requests versus concurrency"))
    if fig_bursty(plt, targets, out / "bursty_timeline.png"):
        figs.append(_figure(out / "bursty_timeline.png", "Round-trip time during the bursty workload", wide=True))

    sections = []
    perf_rows = []
    for t in targets:
        r = _ref_level(t, ref_concurrency)
        if r:
            perf_rows.append([t.name, r["concurrency"], f"{r['ok_rate']:.1%}", _num(r["mean_ms"]), _num(r["p50_ms"]),
                              f"{_num(r['p95_ms'])} ({_num(r['p95_ci_low'])}–{_num(r['p95_ci_high'])})",
                              _num(r["p99_ms"]), _num(r["server_p50_ms"], 2), _num(r["rps"]),
                              _num(r.get("usd_per_1k", math.nan), 4)])
    sections.append(f"<h3>Performance and cost at concurrency {ref_concurrency}</h3>" + _table(
        ["target", "concurrency", "ok", "mean, ms", "p50, ms", "p95, ms (95% CI)", "p99, ms",
         "server p50, ms", "req/s", "USD / 1k"], perf_rows))
    growth = []
    for t in targets:
        lv = [x for x in t.levels if "p50_ms" in x]
        if lv:
            lo, hi = lv[0], lv[-1]
            growth.append([t.name, lo["concurrency"], hi["concurrency"], _num(lo["p50_ms"]), _num(hi["p50_ms"]),
                           _num(lo["p95_ms"]), _num(hi["p95_ms"]), _num(t.capacity_rps(a.ok_threshold))])
    sections.append("<h3>Latency growth with concurrency</h3>" + _table(
        ["target", "lowest c", "highest c", "p50 at lowest, ms", "p50 at highest, ms",
         "p95 at lowest, ms", "p95 at highest, ms",
         f"max req/s, levels with ≥ {a.ok_threshold:.0%} ok"], growth))
    bursty = [t for t in targets if t.phases]
    if bursty:
        phases = sorted({p["phase"] for t in bursty for p in t.phases},
                        key=lambda p: PHASE_ORDER.index(p) if p in PHASE_ORDER else 99)
        rows = []
        for t in bursty:
            by = {p["phase"]: p for p in t.phases}
            rows.append([t.name] + [f"{_num(by[ph]['p95_ms'])} ({by[ph]['ok_rate']:.0%})" if ph in by else "–"
                                    for ph in phases])
        sections.append("<h3>Bursty workload: p95 latency, ms (share of successful requests) by phase</h3>"
                        + _table(["target"] + phases, rows))

    cost_sections = []
    tree_figs = []
    tree_info = None
    if priced:
        vol = np.array(a.volumes, dtype=float)
        rows = [[t.name, t.model] + [_num(c, 0) for c in yearly_cost(t, vol, a.peak_factor, a)] for t in priced]
        cost_sections.append(f"<h3>Yearly cost by daily volume, USD (peak-to-mean ratio {a.peak_factor:g})</h3>"
                             + _table(["target", "billing"] + [f"{v / 1e6:g} M/day" for v in vol], rows, 2))
        tco = monte_carlo(priced, a)
        rows = [[t.name, _num(float(np.nanmedian(v)), 0), _num(float(np.nanmean(v)), 0),
                 _num(float(np.nanquantile(v, 0.05)), 0), _num(float(np.nanquantile(v, 0.95)), 0)]
                for t in priced for v in [tco[t.name]]]
        cost_sections.append("<h3>Yearly cost, Monte Carlo, USD</h3>"
                             + _table(["target", "median", "mean", "p05", "p95"], rows))
        hourly = [t for t in priced if t.model == "per_hour"]
        per_req = [t for t in priced if t.model == "per_request"]
        if hourly and per_req:
            rows = []
            for h in hourly:
                one = float(h.pricing["usd_per_hour"]) * HOURS_PER_YEAR
                for r in per_req:
                    w = one / (365.0 * r.usd_per_request())
                    rows.append([h.name, r.name, _num(w, 0), _num(h.capacity_rps(a.ok_threshold) * 86400 / a.peak_factor, 0)])
            cost_sections.append(
                "<h3>Break-even daily volume between one always-on instance and per-request billing</h3>"
                + _table(["always-on target", "per-request target", "break-even, req/day",
                          "one instance serves up to, req/day"], rows, 2))
        fig_breakeven(plt, priced, a, out / "breakeven.png")
        fig_tco(plt, priced, tco, a, out / "tco.png")
        figs.append(_figure(out / "breakeven.png", "Yearly cost versus daily volume"))
        figs.append(_figure(out / "tco.png", "Yearly cost distribution (Monte Carlo)"))
        if len(priced) >= 2:
            tree_info = decision_tree(plt, priced, a, out)
            tree_figs.append(_figure(out / "decision_tree.png", "Decision tree: recommended target", wide=True))
            tree_figs += [_figure(out / f, c) for f, c in tree_info["subtrees"]]

    notes = [
        f"Latency is the round-trip time measured by the client. Levels with less than {a.ok_threshold:.0%} "
        "successful requests are excluded from capacity and latency budgets.",
        "Throughput: concurrency × 1000 / mean RTT. Always-on targets (per_hour) need "
        "ceil(peak req/s ÷ max measured req/s) instances, at least one; peak req/s = daily volume ÷ 86,400 × "
        "peak-to-mean ratio. Instances are assumed to scale linearly.",
        "Per-request targets: the mean measured cost per request, with no capacity limit; account quotas "
        "are not modelled.",
        f"Monte Carlo: {a.mc_n:,} daily volumes from a log-normal distribution with median {a.mc_median:,.0f} "
        f"and sigma {a.mc_sigma:g}, seed 2026.",
    ]
    if tree_info:
        notes.append(
            f"Decision tree: {a.tree_n:,} scenarios, seed 7, with requests/day log-uniform in "
            f"{a.tree_volume[0]:,.0f}–{a.tree_volume[1]:,.0f}, p95 budget uniform in {a.tree_budget_ms[0]:g}–"
            f"{a.tree_budget_ms[1]:g} ms and peak-to-mean ratio uniform in {a.tree_peak[0]:g}–{a.tree_peak[1]:g}. "
            "A target is feasible if its p95 stays within the budget at the load it has to carry: always-on "
            "targets only count levels within the budget towards capacity, per-request targets use their worst "
            "p95. The label is the cheapest feasible target, or “no target meets budget”. "
            f"Tree: depth 4, at least 50 scenarios per leaf, training accuracy {tree_info['accuracy']:.3f}. "
            "Share of scenarios per label: "
            + ", ".join(f"{k} {v:.1%}" for k, v in sorted(tree_info["shares"].items(), key=lambda kv: -kv[1])) + ".")
    if unpriced:
        notes.append("Not included in the cost analysis because the target file has no price or the runs have "
                     "no successful level: " + ", ".join(unpriced) + ".")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>RecSys inference benchmark report</title><style>{CSS}</style></head>
<body>
<header>
<h1>RecSys inference benchmark report</h1>
<p>{len(targets)} target(s): {_esc(", ".join(t.name for t in targets))}</p>
</header>
<main>
<h2>Performance</h2>
{"".join(sections)}
{"<h2>Cost</h2>" + "".join(cost_sections) if cost_sections else ""}
<h2>Charts</h2>
<div class="grid">{"".join(figs)}</div>
{"<h2>Decision tree</h2><div class=grid>" + "".join(tree_figs) + "</div>" if tree_figs else ""}
<h2>Method and assumptions</h2>
<ul class="notes">{"".join(f"<li>{_esc(n)}</li>" for n in notes)}</ul>
</main>
</body>
</html>
"""
    path = out / "dashboard.html"
    path.write_text(page, encoding="utf-8")
    return path
