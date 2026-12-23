#!/usr/bin/env python3
"""Range-check figure for the blog (docs/BLOG_EVIDENCE_2026_12_23.md item 4).
*[draft — AI-written, pending review]*

    H_eps(x)  = (silu(S (x + eps)) - silu(S (x - eps))) / (2 S eps)        (a SwiGLU step pair)
    R_ab(x)   = H_eps(x - a) - H_eps(x - b)                                (four hidden units)

Example: integers 3..6, so a = 2.5, b = 6.5 (thresholds at half-integers), eps = 0.3,
S = 10, 30, 100.  Everything is float64 (numpy).  Writes range_check.svg / .png next to this
file and prints the measured maximum error at integer inputs.

    python docs/figures/range_check_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

A, B, EPS = 2.5, 6.5, 0.3
SCALES = (10, 30, 100)
COLORS = {10: "#257de0", 30: "#f47230", 100: "#00b894"}      # validated categorical slots 1-3
DASH = {10: (0, (5, 2)), 30: (0, (2, 1.5)), 100: "solid"}    # second encoding besides colour
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def silu(z):
    z = np.asarray(z, np.float64)
    with np.errstate(over="ignore"):          # exp overflow at very negative z gives exactly -0.0
        return z / (1.0 + np.exp(-z))


def H(x, S):
    return (silu(S * (x + EPS)) - silu(S * (x - EPS))) / (2.0 * S * EPS)


def R(x, S):
    return H(x - A, S) - H(x - B, S)


def errors():
    """max |R(n) - [a < n < b]| over integers n (every integer is >= 0.5 from an edge),
    and the same for one step H at the nearest integers (distance exactly 0.5)."""
    n = np.arange(-1000, 1001, dtype=np.float64)
    ideal = ((n > A) & (n < B)).astype(np.float64)
    out = {}
    for S in SCALES:
        e = np.abs(R(n, S) - ideal)
        k = int(np.argmax(e))
        out[S] = dict(max_abs_error_bump_at_integers=float(e[k]), at_integer=int(n[k]),
                      step_error_on_side=float(H(np.float64(0.5), S) - 1.0),
                      step_error_off_side=float(H(np.float64(-0.5), S)))
    return out


def main():
    err = errors()
    x = np.linspace(0.0, 9.0, 3601)
    ints = np.arange(0, 10, dtype=np.float64)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[1.25, 1.0], hspace=0.16))
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.axhline(0.0, color=INK2, linewidth=0.8)
        for e in (A, B):
            ax.axvline(e, color=INK2, linewidth=0.8, linestyle=(0, (1, 2)))
    for S in SCALES:
        kw = dict(color=COLORS[S], linewidth=2.0, linestyle=DASH[S])
        ax1.plot(x, H(x - A, S), **kw)
        ax1.plot(x, -H(x - B, S), **kw)
        ax2.plot(x, R(x, S), label=f"S = {S}:  max error at integers {err[S]['max_abs_error_bump_at_integers']:.1e}", **kw)
    ax1.set_ylim(-1.25, 1.25)
    ax1.set_yticks([-1, 0, 1])
    ax1.set_ylabel("the two steps")
    ax1.text(0.15, 0.80, r"$+H_\varepsilon(x-a)$:  down weights $+\frac{1}{2S\varepsilon},\ -\frac{1}{2S\varepsilon}$",
             color=INK, va="center")
    ax1.text(0.15, -0.80, r"$-H_\varepsilon(x-b)$:  down weights $-\frac{1}{2S\varepsilon},\ +\frac{1}{2S\varepsilon}$",
             color=INK, va="center")
    ax1.text(A, 1.27, "a = 2.5", ha="center", va="bottom", color=INK2)
    ax1.text(B, 1.27, "b = 6.5", ha="center", va="bottom", color=INK2)
    ax1.set_title(r"Range check from two SwiGLU step pairs ($\varepsilon = 0.3$, float64)", loc="left",
                  fontsize=11, pad=20, color=INK)
    ax2.plot(ints, ((ints > A) & (ints < B)).astype(float), linestyle="none", marker="o", markersize=6,
             markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2, zorder=5,
             label="ideal value at integer inputs")
    ax2.set_ylim(-0.25, 1.25)
    ax2.set_yticks([0, 1])
    ax2.set_ylabel(r"$R_{a,b}(x)$ = sum of the two")
    ax2.set_xlabel("x")
    ax2.set_xticks(np.arange(0, 10))
    ax2.set_xlim(0, 9)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9,
               handlelength=3.2, columnspacing=1.6)
    here = Path(__file__).resolve().parent
    fig.savefig(here / "range_check.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(here / "range_check.png", dpi=200, bbox_inches="tight", facecolor="white")
    print(json.dumps(dict(a=A, b=B, eps=EPS, dtype="float64", errors=err), indent=1))


if __name__ == "__main__":
    main()
