"""Generate publication-grade NVIDIA H100 80GB scaling figure from benchmarks/gpu_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
GPU_JSON = ROOT / "gpu_results.json"
OUT_PNG = ROOT / "figures" / "h100_scaling.png"


def _setup():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _iso_speedup(pts_meta, t_jm, mse_jm):
    pts = sorted(pts_meta, key=lambda p: p[0])
    if not pts:
        return 1.0
    if mse_jm <= pts[-1][1]:
        return pts[-1][0] / max(t_jm, 1e-9)
    for i in range(len(pts) - 1):
        t1, m1 = pts[i]
        t2, m2 = pts[i + 1]
        if m1 >= mse_jm >= m2:
            frac = (m1 - mse_jm) / max(m1 - m2, 1e-12)
            t_eq = t1 + frac * (t2 - t1)
            return t_eq / max(t_jm, 1e-9)
    return pts[0][0] / max(t_jm, 1e-9)


def _iso_point(pts_meta, mse_jm):
    """Return exact x (time) on the sorted Meta Pareto curve matching vertical height mse_jm."""
    pts = sorted(pts_meta, key=lambda p: p[0])
    if not pts:
        return None
    if mse_jm <= pts[-1][1]:
        return pts[-1][0]
    for i in range(len(pts) - 1):
        t1, m1 = pts[i]
        t2, m2 = pts[i + 1]
        if m1 >= mse_jm >= m2:
            frac = (m1 - mse_jm) / max(m1 - m2, 1e-12)
            return t1 + frac * (t2 - t1)
    return None


def _plot_pareto_panel(ax, title, methods, use_median=True, unit="s", xlabel="Wall-Clock Time (s, log)"):
    em_keys = ["e-means@2 (Meta Triton FP16)", "e-means@3 (Meta Triton FP16)", "e-means@5 (Meta Triton FP16)"]
    jm_keys = ["j-means [fast]", "j-means [balanced]", "j-means [quality]"]
    scale = 1e3 if unit == "ms" else 1.0

    def get_tm(d):
        if use_median and "median_time" in d:
            return d["median_time"] * scale, d["median_mse"]
        return d["time"] * scale, d["mse"]

    em_pts = [get_tm(methods[k]) for k in em_keys if k in methods]
    jm_pts = [get_tm(methods[k]) for k in jm_keys if k in methods]

    ax.plot([p[0] for p in em_pts], [p[1] for p in em_pts], "-^", color="#2563eb", lw=2.0, ms=7.0,
            label="Meta FAIR e-means@{2,3,5} (Triton FP16)", zorder=4)
    ax.plot([p[0] for p in jm_pts], [p[1] for p in jm_pts], "-o", color="#059669", lw=2.6, ms=8.0,
            markeredgecolor="white", markeredgewidth=0.9,
            label="j-means [fast / bal / qual] (Triton VNL+IVF)", zorder=8)

    # Label epoch / preset points cleanly
    for lbl, (x, y) in zip(["@2", "@3", "@5"], em_pts):
        ax.annotate(lbl, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=7.8, color="#1d4ed8", fontweight="bold")
    for lbl, (x, y) in zip(["fast", "bal", "qual"], jm_pts):
        ax.annotate(lbl, (x, y), xytext=(-4, -12), textcoords="offset points", fontsize=7.6, color="#065f46", fontweight="bold")

    # Draw crystal-clear horizontal iso-MSE arrow(s) showing SAME MSE at 3x-7x LESS TIME!
    bal_t, bal_m = jm_pts[1]
    qual_t, qual_m = jm_pts[2]
    eq_bal_x = _iso_point(em_pts, bal_m)
    eq_qual_x = _iso_point(em_pts, qual_m)

    # Pick the cleanest horizontal iso-MSE arrow (qual if it sits nicely on the curve, plus bal if distinct)
    arrow_targets = []
    if eq_qual_x is not None and eq_qual_x > qual_t * 1.2:
        arrow_targets.append((qual_t, eq_qual_x, qual_m, f"{eq_qual_x / qual_t:.1f}× faster\n(same MSE)"))
    if eq_bal_x is not None and eq_bal_x > bal_t * 1.2:
        # Only draw second arrow if vertically well separated from qual arrow
        if not arrow_targets or abs(bal_m - qual_m) > 0.16 * (max(p[1] for p in em_pts) - min(p[1] for p in em_pts)):
            arrow_targets.append((bal_t, eq_bal_x, bal_m, f"{eq_bal_x / bal_t:.1f}× faster\n(same MSE)"))

    for x_left, x_right, y_lvl, txt in arrow_targets:
        ax.annotate(
            "", xy=(x_left * 1.06, y_lvl), xytext=(x_right * 0.94, y_lvl),
            arrowprops=dict(arrowstyle="<->", color="#059669", lw=1.6, ls="--"),
            zorder=6,
        )
        # Geometric midpoint on log x-axis!
        x_mid = float(np.sqrt(x_left * x_right))
        ax.text(
            x_mid, y_lvl, txt,
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#10b981", lw=0.9, alpha=0.96),
            zorder=9,
        )

    ax.set_xscale("log")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - (ymax - ymin) * 0.06, ymax + (ymax - ymin) * 0.14)
    ax.text(
        0.96, 0.96, "↙ Lower-left = faster & lower MSE",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=7.4, style="italic", color="#475569",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e2e8f0", alpha=0.94),
        zorder=7,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)


def main():
    _setup()
    data = json.loads(GPU_JSON.read_text())

    fig, axes = plt.subplots(1, 4, figsize=(19.2, 5.1), constrained_layout=True)

    # Panel 1: Real OpenAI-1536-1M (or GIST-1M fallback)
    std = data["standard_real"]
    if "OpenAI-1536-1M (d=1536, k=32768)" in std:
        p1_key = "OpenAI-1536-1M (d=1536, k=32768)"
        p1_title = "Real OpenAI-1536-1M\n(1M × 1536-d, k=32,768)"
    else:
        p1_key = "GIST-1M (d=960, k=16384)"
        p1_title = "Real GIST-1M\n(1M × 960-d, k=16,384)"
    _plot_pareto_panel(axes[0], p1_title, std[p1_key]["methods"], use_median=True, unit="ms",
                       xlabel="H100 Wall-Clock Time (ms, log)")
    axes[0].set_ylabel("Exact FP64 MSE (lower is better)")

    # Panel 2: 5M x 1024-d (k=65,536, 10.2GB)
    lg = data["large_in_vram"]
    _plot_pareto_panel(axes[1], "5M × 1024-d (10.2 GB FP16)\nk=65,536 · 3-Seed Median",
                       lg["5M x 1024-d (k=65536, 10.2GB FP16)"]["methods"], use_median=True, unit="s",
                       xlabel="H100 Wall-Clock Time (s, log)")

    # Panel 3: 20M x 1024-d (k=262,144 exact Dino10B codebook if present, else 131K)
    if "20M x 1024-d (k=262144, 41.0GB FP16)" in lg:
        k20_key = "20M x 1024-d (k=262144, 41.0GB FP16)"
        k20_title = "20M × 1024-d (41.0 GB FP16)\nk=262,144 (Dino10B Codebook)"
    else:
        k20_key = "20M x 1024-d (k=131072, 41.0GB FP16)"
        k20_title = "20M × 1024-d (41.0 GB FP16)\nk=131,072"
    _plot_pareto_panel(axes[2], k20_title, lg[k20_key]["methods"], use_median=False, unit="s",
                       xlabel="H100 Wall-Clock Time (s, log)")

    # Panel 4: 100M x 1024-d (102.4 GB uint8) Dino10B-Style Out-of-Core Streaming on 1 H100!
    ax4 = axes[3]
    d100 = data["dino100m_streaming"]
    runs100 = d100["runs"]
    meta_ref = d100["meta_reference_20M_slice"]

    r_fast = runs100["j-means [fast, vnl=1]"]
    r_bal = runs100["j-means [balanced, vnl=2]"]
    t_m2 = meta_ref["e-means@2_on_20M_slice"]["projected_100M_compute_only_s"]
    t_m5 = meta_ref["e-means@5_on_20M_slice"]["projected_100M_compute_only_s"]

    labels4 = [
        "j-means [fast]\n(1 H100, 1 VNL)",
        "j-means [bal]\n(1 H100, 2 VNL)",
        "Meta e-means@2\n(compute lower bd*)",
        "Meta e-means@5\n(compute lower bd*)",
    ]
    x4 = np.arange(len(labels4))
    w4 = 0.56

    # Stacked stage bars for j-means streaming runs
    for idx, r in [(0, r_fast), (1, r_bal)]:
        tm = r["timings"]
        s1 = tm.get("stage0_sample_svd", 0.0) + tm.get("pass1_stream_project", 0.0)
        s2 = tm.get("stage2_vram_global", 0.0)
        s3 = tm.get("pass2_stream_lift", 0.0)
        s4 = tm.get("pass3_stream_vnl", 0.0)
        ax4.bar(idx, s1, width=w4, color="#34d399", label="Stream Pass 1: Project" if idx == 0 else None)
        ax4.bar(idx, s2, width=w4, bottom=s1, color="#059669", label="VRAM IVF Global (zero I/O)" if idx == 0 else None)
        ax4.bar(idx, s3, width=w4, bottom=s1 + s2, color="#0d9488", label="Stream Pass 2: Lift" if idx == 0 else None)
        ax4.bar(idx, s4, width=w4, bottom=s1 + s2 + s3, color="#065f46", label="Stream Pass 3+: Fused VNL" if idx == 0 else None)
        ax4.text(idx, r["time"] + max(t_m5 * 0.02, 2.0), f"{r['time']:.1f}s\n({t_m5/r['time']:.1f}× vs @5)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    ax4.bar(2, t_m2, width=w4, color="#93c5fd", edgecolor="#2563eb", hatch="//", label="Meta 5×20M compute wall*")
    ax4.bar(3, t_m5, width=w4, color="#fca5a5", edgecolor="#dc2626", hatch="//")
    ax4.text(2, t_m2 + max(t_m5 * 0.02, 2.0), f"{t_m2:.0f}s*\n(OOM in-VRAM)", ha="center", va="bottom", fontsize=7.4, color="#1d4ed8", fontweight="bold")
    ax4.text(3, t_m5 + max(t_m5 * 0.02, 2.0), f"{t_m5:.0f}s*\n(OOM in-VRAM)", ha="center", va="bottom", fontsize=7.4, color="#b91c1c", fontweight="bold")

    ax4.set_xticks(x4)
    ax4.set_xticklabels(labels4, fontsize=7.6)
    ax4.set_ylabel("Wall-Clock Time (seconds)")
    ax4.set_ylim(0, t_m5 * 1.24)
    ax4.set_title("100M × 1024-d (102.4 GB uint8)\nDino10B-Style Out-of-Core · 1 H100")
    ax4.legend(loc="upper left", fontsize=6.9, frameon=True, framealpha=0.94)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=True, framealpha=0.95)
    fig.suptitle(
        "NVIDIA H100 80GB HBM3: j-means v1.0 vs. Official Meta FAIR e-means (Triton FP16) — From 1M Real Embeddings to 100M Out-of-Core",
        fontsize=11.8, fontweight="bold",
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
