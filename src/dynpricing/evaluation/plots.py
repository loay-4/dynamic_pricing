"""Figures generated from a saved results document.

Everything here reads ``results.json`` and writes PNGs, so plots can be redrawn
without re-running the experiment.

Colours are fixed per method, not per position in a sorted list, so a method keeps
its colour across every figure. The four hues were checked for separation under
colour-vision deficiency; every line also carries a direct label, so no figure
relies on colour alone to convey identity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 - must follow the backend selection

COLOURS = {
    "ppo": "#2a78d6",
    "bandit": "#eb6834",
    "static": "#1baf7a",
    "myopic": "#4a3aa7",
}
OPTIMAL_COLOUR = "#0b0b0b"
LABELS = {
    "ppo": "PPO",
    "bandit": "Contextual bandit",
    "static": "Static (oracle)",
    "myopic": "Myopic (oracle)",
    "dp": "Optimal (DP)",
}
GRID = {"color": "#d8d7d2", "linewidth": 0.6}


def load(results_dir: Path | str) -> dict[str, Any]:
    """Read a results document written by the experiment runner."""
    return json.loads((Path(results_dir) / "results.json").read_text())


def generate_all(results_dir: Path | str) -> list[Path]:
    """Write every figure for one experiment and return the paths."""
    results_dir = Path(results_dir)
    doc = load(results_dir)
    return [
        regret_curves(doc, results_dir / "regret_curves.png"),
        method_comparison(doc, results_dir / "method_comparison.png"),
        price_paths(doc, results_dir / "price_paths.png"),
        policy_heatmaps(doc, results_dir / "policy_heatmaps.png"),
    ]


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a8a7a2")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.set_axisbelow(True)


def _annotate_ends(ax, entries: list[tuple[float, float, str, str]], span: float) -> None:
    """Label line ends, nudging apart labels that would otherwise overlap.

    Several methods converge to similar prices, so their end labels land on top of
    each other. Placing them in ascending order with a minimum gap keeps each one
    beside its own line without hand-tuned offsets per series.
    """
    min_gap = 0.055 * span
    placed: list[float] = []
    for x, y, text, colour in sorted(entries, key=lambda e: e[1]):
        target = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(target)
        ax.annotate(
            text,
            xy=(x, target),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=colour,
        )


def _colour(name: str) -> str:
    return COLOURS.get(name, "#52514e")


def _label(name: str) -> str:
    return LABELS.get(name, name)


def regret_curves(doc: dict[str, Any], path: Path) -> Path:
    """Regret against the optimal policy as a function of training experience.

    Regret is on a log scale because the methods differ by more than an order of
    magnitude: on a linear axis the whole PPO-versus-static comparison, which is
    the interesting part, would collapse onto the bottom of the panel.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    learners = {k: v for k, v in doc["agents"].items() if v["kind"] == "learner"}
    oracles = {k: v for k, v in doc["agents"].items() if v["kind"] == "oracle"}
    max_steps = max(c["steps"] for rec in learners.values() for c in rec["curve"])

    for rec in oracles.values():
        regret = rec["curve"][-1]["regret_mean"]
        if regret <= 0:
            continue
        kind = rec["kind_name"]
        ax.axhline(regret, color=_colour(kind), linestyle="--", linewidth=1.4, alpha=0.9)
        # Reference labels sit inside on the left, learner labels outside on the
        # right: a learner that converges onto a reference line would otherwise
        # collide with its label, which is exactly the case worth reading here.
        ax.annotate(
            f"{_label(kind)}  {regret:.0f}",
            xy=(max_steps * 0.02, regret),
            xytext=(0, 4),
            textcoords="offset points",
            va="bottom",
            ha="left",
            fontsize=8.5,
            color=_colour(kind),
        )

    for rec in learners.values():
        kind = rec["kind_name"]
        steps = [c["steps"] for c in rec["curve"]]
        mean = np.array([c["regret_mean"] for c in rec["curve"]])
        # Bands come from the value CI, so the bounds swap when converted to regret.
        low = np.array([doc["optimal_value"] - c["value_high"] for c in rec["curve"]])
        high = np.array([doc["optimal_value"] - c["value_low"] for c in rec["curve"]])
        ax.fill_between(steps, low, high, color=_colour(kind), alpha=0.18, linewidth=0)
        ax.plot(steps, mean, color=_colour(kind), linewidth=2.0, marker="o", markersize=5)
        ax.annotate(
            f"{_label(kind)}  {mean[-1]:.0f}",
            xy=(steps[-1], mean[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=_colour(kind),
            fontweight="bold",
            # The bandit converges onto the myopic reference line, which would
            # otherwise strike through its own label.
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )

    ax.set_yscale("log")
    ax.set_xlabel("environment steps of training", fontsize=9.5, color="#52514e")
    ax.set_ylabel("regret vs optimal policy (margin)", fontsize=9.5, color="#52514e")
    ax.set_title(
        "Regret against the exact optimum, mean of runs with 95% CI",
        fontsize=11,
        color="#0b0b0b",
        loc="left",
        pad=12,
    )
    ax.grid(axis="y", **GRID)
    ax.set_xlim(0, max_steps * 1.30)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def method_comparison(doc: dict[str, Any], path: Path) -> Path:
    """Final expected margin per method, with the individual runs shown.

    Plotting every run alongside the interval keeps the reader from reading a mean
    as the whole story, which matters most for the learners, where the seed-to-seed
    spread is the interesting quantity.
    """
    order = sorted(doc["agents"].items(), key=lambda kv: kv[1]["curve"][-1]["value_mean"])
    optimal = doc["optimal_value"]

    # Two panels because the methods span a factor of two while the comparison that
    # matters spans under 3%. On one axis the leading methods would be a single
    # indistinguishable cluster; zooming without the overview would hide how large
    # the gap to the greedy methods really is.
    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.8), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    leaders = [v["curve"][-1]["value_mean"] for _, v in order if v["curve"][-1]["value_mean"]
               > 0.9 * optimal]
    detail_low = min(leaders) - 60 if leaders else 0

    for ax, zoomed in zip(axes, (False, True), strict=True):
        for row, (_, rec) in enumerate(order):
            kind = rec["kind_name"]
            point = rec["curve"][-1]
            colour = OPTIMAL_COLOUR if kind == "dp" else _colour(kind)
            values = point["values"]
            if len(values) > 1:
                ax.plot(values, [row] * len(values), "o", color=colour, alpha=0.35, markersize=5)
                ax.hlines(
                    row, point["value_low"], point["value_high"], color=colour, linewidth=2.2
                )
            ax.plot(point["value_mean"], row, "D", color=colour, markersize=8, zorder=3)
            if not zoomed:
                ax.annotate(
                    f"  {point['value_mean']:.0f}  ({100 * point['value_mean'] / optimal:.1f}%)",
                    xy=(point["value_mean"], row),
                    fontsize=8.5,
                    va="center",
                    color="#52514e",
                )

        ax.axvline(optimal, color=OPTIMAL_COLOUR, linestyle=":", linewidth=1.2)
        ax.set_xlabel("expected season margin (exact)", fontsize=9.5, color="#52514e")
        ax.set_xlim(detail_low, optimal * 1.01) if zoomed else ax.set_xlim(0, optimal * 1.30)
        ax.set_title(
            "detail: within 3% of optimal" if zoomed else "all methods",
            fontsize=9.5,
            color="#52514e",
            loc="left",
        )
        ax.grid(axis="x", **GRID)
        _style(ax)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([_label(rec["kind_name"]) for _, rec in order], fontsize=9.5)
    fig.suptitle(
        "Expected margin by method, individual runs and 95% CI across seeds",
        fontsize=11,
        color="#0b0b0b",
        x=0.007,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def price_paths(doc: dict[str, Any], path: Path) -> Path:
    """Average realised price over the season, per method.

    Gaps at the right of a line mean every simulated season had already sold out by
    that period, which is itself the finding for the greedy methods.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    horizon = doc["env"]["horizon"]

    labels: list[tuple[float, float, str, str]] = []
    lowest, highest = np.inf, -np.inf
    for rec in doc["agents"].values():
        kind = rec["kind_name"]
        if kind == "dp":
            colour, width, style = OPTIMAL_COLOUR, 2.2, "--"
        else:
            colour, width, style = _colour(kind), 1.8, "-"
        series = [np.nan if p is None else p for p in rec["behaviour"]["mean_price_path"]]
        ax.plot(range(horizon), series, color=colour, linewidth=width, linestyle=style)
        last = max(i for i, v in enumerate(series) if not np.isnan(v))
        labels.append((last, series[last], _label(kind), colour))
        lowest = min(lowest, np.nanmin(series))
        highest = max(highest, np.nanmax(series))

    _annotate_ends(ax, labels, span=highest - lowest)

    ax.set_xlabel("period", fontsize=9.5, color="#52514e")
    ax.set_ylabel("mean price charged", fontsize=9.5, color="#52514e")
    ax.set_title(
        "Realised price path, averaged over seasons still in stock",
        fontsize=11,
        color="#0b0b0b",
        loc="left",
        pad=12,
    )
    ax.set_xlim(0, horizon * 1.22)
    ax.grid(axis="y", **GRID)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def policy_heatmaps(doc: dict[str, Any], path: Path) -> Path:
    """Price chosen at each ``(period, stock)`` state, optimal next to learned.

    A single sequential ramp on a shared scale, so the two panels are directly
    comparable and the question "did PPO find the same structure?" is answerable by
    eye.
    """
    prices = np.asarray(doc["prices"])
    panels = [(n, r) for n, r in doc["agents"].items() if r["kind_name"] in ("dp", "ppo")]
    if not panels:
        panels = list(doc["agents"].items())[:1]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.1), squeeze=False)
    mesh = None
    for ax, (_, rec) in zip(axes[0], panels, strict=True):
        surface = prices[np.asarray(rec["actions"])]
        mesh = ax.pcolormesh(
            np.arange(surface.shape[0] + 1),
            np.arange(1, surface.shape[1] + 2),
            surface.T,
            cmap="Blues",
            vmin=prices.min(),
            vmax=prices.max(),
        )
        ax.set_title(_label(rec["kind_name"]), fontsize=10.5, color="#0b0b0b", loc="left")
        ax.set_xlabel("period", fontsize=9.5, color="#52514e")
        _style(ax)
    axes[0][0].set_ylabel("remaining stock", fontsize=9.5, color="#52514e")

    bar = fig.colorbar(mesh, ax=axes[0], pad=0.02)
    bar.set_label("price", fontsize=9.5, color="#52514e")
    bar.ax.tick_params(colors="#52514e", labelsize=9)
    fig.suptitle(
        "Price by state: optimal policy and the policy PPO learned",
        fontsize=11,
        color="#0b0b0b",
        x=0.01,
        ha="left",
    )
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path
