"""Generate Reviewer-2-proof figures from benchmarks/results.json (j-means v2)."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "results.json"
FIG_DIR = ROOT / "figures"


def _setup_style():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_pareto_large_scale(data):
    large = data["large_scale"]
    ds_names = list(large.keys())
    fig, axes = plt.subplots(1, len(ds_names), figsize=(17.5, 4.9), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_names):
        m = large[ds]["methods"]

        # 1. C++ Flat e-means-v2@{1,2,3,5} Pareto curve
        flat_keys = ["e-means-v2@1 (C++)", "e-means-v2@2 (C++)", "e-means-v2@3 (C++)", "e-means-v2@5 (C++)"]
        ft = [m[k]["median_time"] for k in flat_keys if k in m]
        fm = [m[k]["median_test_mse"] for k in flat_keys if k in m]
        fs = [m[k]["std_test_mse"] for k in flat_keys if k in m]
        ax.errorbar(ft, fm, yerr=fs, fmt="-^", color="#2980b9", lw=1.8, ms=6.5, capsize=2.5,
                    label="e-means-v2@{1,2,3,5} (C++ FP32 Flat)", zorder=4)

        # 2. Same-engine C++ FP32 IVF@{2,5} curve
        ivf_keys = ["e-means-v2-ivf@2 (C++ FP32)", "e-means-v2-ivf@5 (C++ FP32)"]
        it = [m[k]["median_time"] for k in ivf_keys if k in m]
        im = [m[k]["median_test_mse"] for k in ivf_keys if k in m]
        isd = [m[k]["std_test_mse"] for k in ivf_keys if k in m]
        ax.errorbar(it, im, yerr=isd, fmt="--D", color="#e67e22", lw=1.6, ms=6.0, capsize=2.5,
                    label="e-means-v2-ivf@{2,5} (C++ FP32 IVF)", zorder=5)

        # 3. j-means v2 [fast / balanced / quality] Pareto curve
        jm_keys = ["j-means v2 [fast]", "j-means v2 [balanced]", "j-means v2 [quality]"]
        jt = [m[k]["median_time"] for k in jm_keys if k in m]
        jm = [m[k]["median_test_mse"] for k in jm_keys if k in m]
        js = [m[k]["std_test_mse"] for k in jm_keys if k in m]
        ax.errorbar(jt, jm, yerr=js, fmt="-o", color="#16a085", lw=2.2, ms=7.2, capsize=2.5,
                    markeredgecolor="white", markeredgewidth=0.7,
                    label="j-means v2 [fast / balanced / quality]", zorder=7)

        # 4. Secondary Python reference (NumpyEmeans@5)
        if "NumpyEmeans@5 (Python ref)" in m:
            py = m["NumpyEmeans@5 (Python ref)"]
            ax.scatter([py["median_time"]], [py["median_test_mse"]], marker="s", s=62,
                       color="#95a5a6", edgecolors="#555555", linewidths=0.6,
                       label="NumpyEmeans@5 (Python ref)", zorder=3)

        # Reference horizontal dashed line at C++ e-means-v2@5
        c5 = m["e-means-v2@5 (C++)"]
        ax.axhline(c5["median_test_mse"], color="#2980b9", linestyle=":", lw=1.1, alpha=0.6, zorder=1)

        # Annotate balanced speedup cleanly in upper-right empty space (zero line overlap!)
        bal = m["j-means v2 [balanced]"]
        ivf5 = m["e-means-v2-ivf@5 (C++ FP32)"]
        sp_flat = c5["median_time"] / bal["median_time"]
        sp_ivf = ivf5["median_time"] / bal["median_time"]
        ax.text(
            0.96, 0.95,
            f"balanced: {sp_flat:.1f}x vs C++ Flat@5\n({sp_ivf:.1f}x vs C++ IVF@5)",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#0b5345",
            bbox=dict(boxstyle="round,pad=0.30", fc="#e8f8f5", ec="#16a085", alpha=0.95),
            zorder=9,
        )

        ax.set_xscale("log")
        ax.set_title(ds)
        ax.set_xlabel("Wall-Clock Time (s, log, T=24)")
        if ax is axes[0]:
            ax.set_ylabel("Exact FP64 Held-Out Test MSE (lower is better)")
        all_y = fm + im + jm
        ymin, ymax = min(all_y), max(all_y)
        pad = max((ymax - ymin) * 0.22, abs(ymin) * 0.0008)
        ax.set_ylim(ymin - pad * 0.6, ymax + pad * 1.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, framealpha=0.95)
    fig.suptitle(
        "Same-Engine C++ Time vs. Exact FP64 Held-Out Test MSE Pareto Frontier (T=24, 3 Seeds, Lower-Left Is Better)",
        fontsize=12.5, fontweight="bold",
    )
    out = FIG_DIR / "pareto_large_scale.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_speedup_summary(data):
    rows = []
    for section in ("large_scale", "medium_and_synthetic"):
        for ds, entry in data[section].items():
            m = entry["methods"]
            c5 = m["e-means-v2@5 (C++)"]
            jb = m["j-means v2 [balanced]"]
            jq = m["j-means v2 [quality]"]
            sp_ivf = (
                m["e-means-v2-ivf@5 (C++ FP32)"]["median_time"] / jb["median_time"]
                if "e-means-v2-ivf@5 (C++ FP32)" in m
                else None
            )
            rows.append({
                "name": ds,
                "sp_flat": c5["median_time"] / jb["median_time"],
                "sp_ivf": sp_ivf,
                "raw_mac_red": c5["median_raw_macs"] / max(1.0, jb["median_raw_macs"]),
                "d_bal": (jb["median_test_mse"] - c5["median_test_mse"]) / c5["median_test_mse"] * 100.0,
                "d_qual": (jq["median_test_mse"] - c5["median_test_mse"]) / c5["median_test_mse"] * 100.0,
            })

    names = [r["name"] for r in rows]
    y = np.arange(len(rows))
    h = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), sharey=True, constrained_layout=True)

    sp_flat = [r["sp_flat"] for r in rows]
    raw_red = [r["raw_mac_red"] for r in rows]
    sp_ivf = [r["sp_ivf"] if r["sp_ivf"] is not None else 0.0 for r in rows]

    b1 = ax1.barh(y - h, sp_flat, height=h, color="#16a085", label="Wall-clock vs. C++ e-means-v2@5 (Flat)")
    b2 = ax1.barh(y, sp_ivf, height=h, color="#e67e22", label="Wall-clock vs. C++ e-means-v2-ivf@5 (FP32 IVF)")
    b3 = ax1.barh(y + h, raw_red, height=h, color="#8e44ad", alpha=0.85, label="Hardware-indep. Raw MACs reduction (no /4)")
    ax1.axvline(1.0, color="#333333", lw=0.9, ls="--")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup / Raw MAC Reduction Factor (x, log scale)")
    ax1.set_title("j-means v2 [balanced] Same-Engine Speedup & Raw MACs (T=24)")
    ax1.set_xlim(0.8, max(max(sp_flat), max(raw_red)) * 2.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            if w > 0.0:
                ax1.text(w * 1.07, bar.get_y() + bar.get_height() / 2, f"{w:.1f}x",
                         va="center", ha="left", fontsize=7.8)

    d_bal = [r["d_bal"] for r in rows]
    d_qual = [r["d_qual"] for r in rows]
    h2 = 0.34
    bb = ax2.barh(y - h2 / 2, d_bal, height=h2, color="#27ae60", label="j-means v2 [balanced] vs. C++ e-means-v2@5")
    bq = ax2.barh(y + h2 / 2, d_qual, height=h2, color="#0b5345", label="j-means v2 [quality] vs. C++ e-means-v2@5")
    ax2.axvline(0.0, color="#222222", lw=1.0)
    ax2.set_xlabel("Exact FP64 Held-Out Test MSE Δ (%, negative = j-means v2 better)")
    ax2.set_title("Held-Out Test MSE Difference vs. Exact C++ e-means-v2@5")
    lo = min(min(d_bal), min(d_qual), -0.3)
    hi = max(max(d_bal), max(d_qual), 0.3)
    ax2.set_xlim(lo * 1.45 - 0.14, hi * 1.45 + 0.08)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94)

    for bars in (bb, bq):
        for bar in bars:
            w = bar.get_width()
            off = -0.015 if w < 0 else 0.015
            ha = "right" if w < 0 else "left"
            ax2.text(w + off, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}%",
                     va="center", ha=ha, fontsize=7.8)

    fig.suptitle("j-means v2 Across 8 Real, Synthetic & Adversarial Benchmarks (Same Engine, Same T=24, 3 Seeds)", fontsize=12, fontweight="bold")
    out = FIG_DIR / "speedup_summary.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_ablations(data):
    abl = data["ablations"]
    ds_names = list(abl.keys())
    fig, axes = plt.subplots(1, len(ds_names), figsize=(17.0, 4.7), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    short = [
        "1. IHCQ VNNI\n(rand, no PCA)",
        "2. + Spectral\nWarm-Start",
        "3. + Clipped\nk-means||",
        "4. + Top-4 FP32\nPolish (Full)",
    ]
    colors = ["#7f8c8d", "#2980b9", "#e67e22", "#16a085"]

    for ax, ds in zip(axes, ds_names):
        variants = list(abl[ds].keys())
        times = [abl[ds][v]["median_time"] for v in variants]
        mses = [abl[ds][v]["median_test_mse"] for v in variants]
        ref_mse = mses[0]
        x = np.arange(len(variants))
        bars = ax.bar(x, times, color=colors[: len(variants)], width=0.56, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(short[: len(variants)], fontsize=8.0)
        ax.set_title(ds)
        if ax is axes[0]:
            ax.set_ylabel("Wall-Clock Time (s, 3-seed median)")
        ymax = max(times) * 1.30
        ax.set_ylim(0, ymax)

        for bar, t, mse in zip(bars, times, mses):
            delta = (mse - ref_mse) / ref_mse * 100.0
            d_str = "base" if abs(delta) < 1e-6 else f"{delta:+.2f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                t + ymax * 0.025,
                f"{t:.2f}s\n({d_str})",
                ha="center", va="bottom", fontsize=7.9,
            )

    fig.suptitle("Stepwise Ablation Ladder: Wall-Clock Time & Held-Out Test MSE Impact (3 Seeds, T=24)", fontsize=12.5, fontweight="bold")
    out = FIG_DIR / "ablation_breakdown.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text())
    plot_pareto_large_scale(data)
    plot_speedup_summary(data)
    plot_ablations(data)


if __name__ == "__main__":
    main()
