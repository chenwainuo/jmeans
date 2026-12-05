"""Generate Reviewer-2-proof figures from benchmarks/results.json (j-means v3 vs v2 & e-means-v2)."""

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
        "legend.fontsize": 8.3,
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
    fig, axes = plt.subplots(1, len(ds_names), figsize=(18.0, 5.1), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    for ax, ds in zip(axes, ds_names):
        m = large[ds]["methods"]

        # 1. C++ Flat e-means-v2@{1,2,3,5} Pareto curve
        flat_keys = ["e-means-v2@1 (C++)", "e-means-v2@2 (C++)", "e-means-v2@3 (C++)", "e-means-v2@5 (C++)"]
        ft = [m[k]["median_time"] for k in flat_keys if k in m]
        fm = [m[k]["median_test_mse"] for k in flat_keys if k in m]
        fs = [m[k]["std_test_mse"] for k in flat_keys if k in m]
        ax.errorbar(ft, fm, yerr=fs, fmt="-^", color="#2980b9", lw=1.7, ms=6.2, capsize=2.5,
                    label="e-means-v2@{1,2,3,5} (C++ Flat)", zorder=4)

        # 2. Same-engine C++ FP32 IVF@{2,5} curve
        ivf_keys = ["e-means-v2-ivf@2 (C++ FP32)", "e-means-v2-ivf@5 (C++ FP32)"]
        it = [m[k]["median_time"] for k in ivf_keys if k in m]
        im = [m[k]["median_test_mse"] for k in ivf_keys if k in m]
        isd = [m[k]["std_test_mse"] for k in ivf_keys if k in m]
        ax.errorbar(it, im, yerr=isd, fmt="--D", color="#e67e22", lw=1.6, ms=5.8, capsize=2.5,
                    label="e-means-v2-ivf@{2,5} (C++ IVF)", zorder=5)

        # 3. j-means v2 [fast / balanced / quality] Pareto curve
        v2_keys = ["j-means v2 [fast]", "j-means v2 [balanced]", "j-means v2 [quality]"]
        v2t = [m[k]["median_time"] for k in v2_keys if k in m]
        v2m = [m[k]["median_test_mse"] for k in v2_keys if k in m]
        v2s = [m[k]["std_test_mse"] for k in v2_keys if k in m]
        if v2t:
            ax.errorbar(v2t, v2m, yerr=v2s, fmt=":o", color="#7f8c8d", lw=1.6, ms=5.8, capsize=2.2,
                        markeredgecolor="white", markeredgewidth=0.6,
                        label="j-means v2 [fast / balanced / quality]", zorder=6)

        # 4. j-means v3 [fast / balanced / quality] Pareto curve (HERO!)
        v3_keys = ["j-means v3 [fast]", "j-means v3 [balanced]", "j-means v3 [quality]"]
        v3t = [m[k]["median_time"] for k in v3_keys if k in m]
        v3m = [m[k]["median_test_mse"] for k in v3_keys if k in m]
        v3s = [m[k]["std_test_mse"] for k in v3_keys if k in m]
        ax.errorbar(v3t, v3m, yerr=v3s, fmt="-o", color="#059669", lw=2.5, ms=8.0, capsize=2.5,
                    markeredgecolor="white", markeredgewidth=0.8,
                    label="j-means v3 [fast / balanced / quality]", zorder=8)

        # 5. Secondary Python reference (NumpyEmeans@5)
        if "NumpyEmeans@5 (Python ref)" in m:
            py = m["NumpyEmeans@5 (Python ref)"]
            ax.scatter([py["median_time"]], [py["median_test_mse"]], marker="s", s=56,
                       color="#95a5a6", edgecolors="#555555", linewidths=0.6,
                       label="NumpyEmeans@5 (Faiss ref)", zorder=3)

        # Reference horizontal dashed line at C++ e-means-v2@5
        c5 = m["e-means-v2@5 (C++)"]
        ax.axhline(c5["median_test_mse"], color="#2980b9", linestyle=":", lw=1.1, alpha=0.6, zorder=1)

        # Annotate v3 balanced speedup cleanly in upper-right empty space
        bal = m["j-means v3 [balanced]"]
        ivf5 = m["e-means-v2-ivf@5 (C++ FP32)"]
        v2b = m["j-means v2 [balanced]"]
        sp_flat = c5["median_time"] / bal["median_time"]
        sp_ivf = ivf5["median_time"] / bal["median_time"]
        sp_v2 = v2b["median_time"] / bal["median_time"]
        ax.text(
            0.96, 0.96,
            f"v3 balanced: {sp_flat:.1f}x vs Flat@5\n"
            f"{sp_ivf:.1f}x vs IVF@5 | {sp_v2:.1f}x vs v2",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=7.8,
            fontweight="bold",
            color="#065f46",
            bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#059669", alpha=0.96),
            zorder=9,
        )

        ax.set_xscale("log")
        ax.set_title(ds)
        ax.set_xlabel("Wall-Clock Time (s, log, T=24)")
        if ax is axes[0]:
            ax.set_ylabel("Exact FP64 Held-Out Test MSE (lower is better)")
        all_y = fm + im + v2m + v3m
        ymin, ymax = min(all_y), max(all_y)
        pad = max((ymax - ymin) * 0.24, abs(ymin) * 0.0008)
        ax.set_ylim(ymin - pad * 0.65, ymax + pad * 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=True, framealpha=0.95)
    fig.suptitle(
        "j-means v3 vs. v2 & Same-Engine C++ e-means-v2 Pareto Frontier (T=24, 3 Seeds, Lower-Left Is Better)",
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
            v2b = m["j-means v2 [balanced]"]
            jb = m["j-means v3 [balanced]"]
            jq = m["j-means v3 [quality]"]
            sp_ivf = (
                m["e-means-v2-ivf@5 (C++ FP32)"]["median_time"] / jb["median_time"]
                if "e-means-v2-ivf@5 (C++ FP32)" in m
                else None
            )
            rows.append({
                "name": ds,
                "sp_flat": c5["median_time"] / jb["median_time"],
                "sp_v2": v2b["median_time"] / jb["median_time"],
                "sp_ivf": sp_ivf,
                "raw_mac_red": c5["median_raw_macs"] / max(1.0, jb["median_raw_macs"]),
                "d_bal": (jb["median_test_mse"] - c5["median_test_mse"]) / c5["median_test_mse"] * 100.0,
                "d_qual": (jq["median_test_mse"] - c5["median_test_mse"]) / c5["median_test_mse"] * 100.0,
            })

    names = [r["name"] for r in rows]
    y = np.arange(len(rows))
    h = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.4), sharey=True, constrained_layout=True)

    sp_flat = [r["sp_flat"] for r in rows]
    sp_v2 = [r["sp_v2"] for r in rows]
    raw_red = [r["raw_mac_red"] for r in rows]

    b1 = ax1.barh(y - h, sp_flat, height=h, color="#059669", label="Wall-clock vs. C++ e-means-v2@5 (Flat)")
    b2 = ax1.barh(y, sp_v2, height=h, color="#0ea5e9", label="Wall-clock vs. j-means v2 [balanced]")
    b3 = ax1.barh(y + h, raw_red, height=h, color="#8b5cf6", alpha=0.88, label="Hardware-indep. Raw MACs reduction vs. Flat@5 (no /4)")
    ax1.axvline(1.0, color="#333333", lw=0.9, ls="--")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup / Raw MAC Reduction Factor (x, log scale)")
    ax1.set_title("j-means v3 [balanced] Speedup & Raw Algorithmic MAC Reduction (T=24)")
    ax1.set_xlim(0.8, max(max(sp_flat), max(raw_red)) * 3.0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            if w > 0.0:
                ax1.text(w * 1.08, bar.get_y() + bar.get_height() / 2, f"{w:.1f}x",
                         va="center", ha="left", fontsize=7.6)

    d_bal = [r["d_bal"] for r in rows]
    d_qual = [r["d_qual"] for r in rows]
    h2 = 0.34
    bb = ax2.barh(y - h2 / 2, d_bal, height=h2, color="#10b981", label="j-means v3 [balanced] vs. C++ e-means-v2@5")
    bq = ax2.barh(y + h2 / 2, d_qual, height=h2, color="#065f46", label="j-means v3 [quality] vs. C++ e-means-v2@5")
    ax2.axvline(0.0, color="#222222", lw=1.0)
    ax2.set_xlabel("Exact FP64 Held-Out Test MSE Δ (%, negative = j-means v3 better)")
    ax2.set_title("Held-Out Test MSE Difference vs. Exact C++ e-means-v2@5 (All dead=0)")
    lo = min(min(d_bal), min(d_qual), -0.3)
    hi = max(max(d_bal), max(d_qual), 0.5)
    ax2.set_xlim(lo * 1.65 - 0.12, hi * 1.45 + 0.14)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94)

    for bars in (bb, bq):
        for bar in bars:
            w = bar.get_width()
            off = -0.015 if w < 0 else 0.015
            ha = "right" if w < 0 else "left"
            ax2.text(w + off, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}%",
                     va="center", ha=ha, fontsize=7.8)

    fig.suptitle("j-means v3 Across 8 Real, Synthetic & Adversarial Benchmarks (Same Engine, Same T=24, 3 Seeds)", fontsize=12, fontweight="bold")
    out = FIG_DIR / "speedup_summary.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_ablations(data):
    abl = data.get("v3_ablations") or data["ablations"]
    ds_names = list(abl.keys())
    fig, axes = plt.subplots(1, len(ds_names), figsize=(17.2, 4.9), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    short = [
        "1. j-means v2\nBaseline",
        "2. + Hub-Split\nAdaptive IVF",
        "3. + VNL & Compact\nSpectral (Full v3)",
    ]
    colors = ["#64748b", "#0ea5e9", "#059669"]

    for ax, ds in zip(axes, ds_names):
        variants = list(abl[ds].keys())
        times = [abl[ds][v]["median_time"] for v in variants]
        macs = [abl[ds][v]["median_raw_macs"] / 1e9 for v in variants]
        ref_t = times[0]
        ref_m = macs[0]
        x = np.arange(len(variants))
        bars = ax.bar(x, times, color=colors[: len(variants)], width=0.52, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(short[: len(variants)], fontsize=8.3)
        ax.set_title(ds)
        if ax is axes[0]:
            ax.set_ylabel("Wall-Clock Time (s, 3-seed median)")
        ymax = max(times) * 1.38
        ax.set_ylim(0, ymax)

        for idx, (bar, t, mc) in enumerate(zip(bars, times, macs)):
            if idx == 0:
                lbl = f"{t:.2f}s\n({mc:.0f}G MACs)"
            else:
                lbl = f"{t:.2f}s ({ref_t / t:.1f}x)\n({mc:.0f}G | {ref_m / mc:.1f}x less)"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                t + ymax * 0.025,
                lbl,
                ha="center", va="bottom", fontsize=7.6, fontweight="bold" if idx == len(bars) - 1 else "normal",
                color="#065f46" if idx == len(bars) - 1 else "#1e293b",
            )

    fig.suptitle("j-means v3 Algorithmic Ablation Ladder: Wall-Clock Time & Raw MACs Reduction (3 Seeds, T=24)", fontsize=12.5, fontweight="bold")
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
