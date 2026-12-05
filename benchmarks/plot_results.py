"""Generate clean-room same-session figures from benchmarks/results.json (j-means v1.0.0)."""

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


def _iso_train_speedup(m, target_time, target_tr_mse, keys):
    """Interpolated equal-training-MSE speedup against a sorted baseline Pareto curve."""
    pts = [(m[k]["median_time"], m[k]["median_train_mse"]) for k in keys if k in m]
    pts.sort(key=lambda p: p[0])
    if not pts:
        return 1.0, ""
    # Strictly lower than best baseline
    if target_tr_mse <= pts[-1][1]:
        return pts[-1][0] / target_time, f"beats @{keys[-1].split('@')[1].split()[0]}"
    # Piecewise linear interpolation between bracketing epochs
    for i in range(len(pts) - 1):
        t1, m1 = pts[i]
        t2, m2 = pts[i + 1]
        if m1 >= target_tr_mse >= m2:
            frac = (m1 - target_tr_mse) / max(m1 - m2, 1e-12)
            t_eq = t1 + frac * (t2 - t1)
            return t_eq / target_time, "iso-train MSE"
    return pts[0][0] / target_time, "below @1"


def plot_pareto_large_scale(data):
    large = data["large_scale"]
    ds_names = list(large.keys())
    fig, axes = plt.subplots(1, len(ds_names), figsize=(18.0, 5.1), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    flat_keys = ["e-means@1 (C++ Flat)", "e-means@2 (C++ Flat)", "e-means@3 (C++ Flat)", "e-means@5 (C++ Flat)"]
    ivf_keys = ["e-means-ivf@2 (C++ FP32)", "e-means-ivf@5 (C++ FP32)"]
    jm_keys = ["j-means [fast]", "j-means [balanced]", "j-means [quality]"]

    for ax, ds in zip(axes, ds_names):
        m = large[ds]["methods"]

        # 1. C++ Flat e-means@{1,2,3,5} Pareto curve (Training MSE)
        ft = [m[k]["median_time"] for k in flat_keys if k in m]
        fm = [m[k]["median_train_mse"] for k in flat_keys if k in m]
        fs = [m[k]["std_train_mse"] for k in flat_keys if k in m]
        ax.errorbar(ft, fm, yerr=fs, fmt="-^", color="#2980b9", lw=1.8, ms=6.4, capsize=2.5,
                    label="e-means@{1,2,3,5} (C++ Flat)", zorder=4)

        # 2. Same-engine C++ FP32 IVF@{2,5} curve
        it = [m[k]["median_time"] for k in ivf_keys if k in m]
        im = [m[k]["median_train_mse"] for k in ivf_keys if k in m]
        isd = [m[k]["std_train_mse"] for k in ivf_keys if k in m]
        ax.errorbar(it, im, yerr=isd, fmt="--D", color="#e67e22", lw=1.6, ms=5.8, capsize=2.5,
                    label="e-means-ivf@{2,5} (C++ IVF)", zorder=5)

        # 3. j-means [fast / balanced / quality] Pareto curve
        jt = [m[k]["median_time"] for k in jm_keys if k in m]
        jm = [m[k]["median_train_mse"] for k in jm_keys if k in m]
        js = [m[k]["std_train_mse"] for k in jm_keys if k in m]
        ax.errorbar(jt, jm, yerr=js, fmt="-o", color="#059669", lw=2.5, ms=8.0, capsize=2.5,
                    markeredgecolor="white", markeredgewidth=0.8,
                    label="j-means [fast / balanced / quality]", zorder=8)

        # Reference line at e-means@3 and @5
        c5 = m["e-means@5 (C++ Flat)"]
        ax.axhline(c5["median_train_mse"], color="#2980b9", linestyle=":", lw=1.1, alpha=0.55, zorder=1)

        # Annotate exact equal-training-MSE speedups
        bal = m["j-means [balanced]"]
        qual = m["j-means [quality]"]
        sp_bal_eq, _ = _iso_train_speedup(m, bal["median_time"], bal["median_train_mse"], flat_keys)
        sp_qual_eq, _ = _iso_train_speedup(m, qual["median_time"], qual["median_train_mse"], flat_keys)
        sp_ivf_eq, _ = _iso_train_speedup(m, bal["median_time"], bal["median_train_mse"], ivf_keys)
        ax.text(
            0.96, 0.96,
            f"Equal-train-MSE vs Flat:\n"
            f"bal: {sp_bal_eq:.1f}x | qual: {sp_qual_eq:.1f}x\n"
            f"bal vs IVF: {sp_ivf_eq:.1f}x",
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=7.7,
            fontweight="bold",
            color="#065f46",
            bbox=dict(boxstyle="round,pad=0.34", fc="#ecfdf5", ec="#059669", alpha=0.96),
            zorder=9,
        )

        ax.set_xscale("log")
        ax.set_title(ds)
        ax.set_xlabel("Wall-Clock Time (s, log, T=24, same session)")
        if ax is axes[0]:
            ax.set_ylabel("Exact FP64 Training MSE (lower is better)")
        all_y = fm + im + jm
        ymin, ymax = min(all_y), max(all_y)
        pad = max((ymax - ymin) * 0.24, abs(ymin) * 0.0008)
        ax.set_ylim(ymin - pad * 0.55, ymax + pad * 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True, framealpha=0.95)
    fig.suptitle(
        "j-means vs. Same-Engine C++ e-means Pareto Frontier (Exact Training MSE, Same Session, T=24, 3 Seeds)",
        fontsize=12.2, fontweight="bold",
    )
    out = FIG_DIR / "pareto_large_scale.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_speedup_summary(data):
    flat_keys = ["e-means@1 (C++ Flat)", "e-means@2 (C++ Flat)", "e-means@3 (C++ Flat)", "e-means@5 (C++ Flat)"]
    rows = []
    for section in ("large_scale", "medium_and_synthetic"):
        for ds, entry in data[section].items():
            m = entry["methods"]
            c3 = m["e-means@3 (C++ Flat)"]
            c5 = m["e-means@5 (C++ Flat)"]
            jb = m["j-means [balanced]"]
            jq = m["j-means [quality]"]
            sp_eq_bal, _ = _iso_train_speedup(m, jb["median_time"], jb["median_train_mse"], flat_keys)
            sp_eq_qual, _ = _iso_train_speedup(m, jq["median_time"], jq["median_train_mse"], flat_keys)
            raw_red = c3["median_raw_macs"] / max(1.0, jb["median_raw_macs"])
            rows.append({
                "name": ds,
                "sp_eq_bal": sp_eq_bal,
                "sp_eq_qual": sp_eq_qual,
                "raw_mac_red": raw_red,
                "d_bal_vs3": (jb["median_train_mse"] - c3["median_train_mse"]) / c3["median_train_mse"] * 100.0,
                "d_qual_vs5": (jq["median_train_mse"] - c5["median_train_mse"]) / c5["median_train_mse"] * 100.0,
            })

    names = [r["name"] for r in rows]
    y = np.arange(len(rows))
    h = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.4), sharey=True, constrained_layout=True)

    sp_b = [r["sp_eq_bal"] for r in rows]
    sp_q = [r["sp_eq_qual"] for r in rows]
    raw_r = [r["raw_mac_red"] for r in rows]

    b1 = ax1.barh(y - h, sp_b, height=h, color="#059669", label="j-means [balanced] equal-train-MSE speedup vs Flat e-means")
    b2 = ax1.barh(y, sp_q, height=h, color="#0ea5e9", label="j-means [quality] equal-train-MSE speedup vs Flat e-means")
    b3 = ax1.barh(y + h, raw_r, height=h, color="#8b5cf6", alpha=0.88, label="Raw MACs cut vs e-means@3 (unweighted FP32+INT8)")
    ax1.axvline(1.0, color="#333333", lw=0.9, ls="--")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup / Raw MAC Reduction Factor (x, log scale)")
    ax1.set_title("Equal-Training-MSE Speedup vs. C++ Flat e-means (Same Session, T=24)")
    ax1.set_xlim(0.8, max(max(sp_b), max(sp_q), max(raw_r)) * 3.0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.8)

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            if w > 0.0:
                ax1.text(w * 1.07, bar.get_y() + bar.get_height() / 2, f"{w:.1f}x",
                         va="center", ha="left", fontsize=7.6)

    d3 = [r["d_bal_vs3"] for r in rows]
    d5 = [r["d_qual_vs5"] for r in rows]
    h2 = 0.34
    bb = ax2.barh(y - h2 / 2, d3, height=h2, color="#10b981", label="j-means [balanced] train MSE Δ vs e-means@3")
    bq = ax2.barh(y + h2 / 2, d5, height=h2, color="#065f46", label="j-means [quality] train MSE Δ vs e-means@5")
    ax2.axvline(0.0, color="#222222", lw=1.0)
    ax2.set_xlabel("Exact FP64 Training MSE Δ (%, negative = j-means lower MSE)")
    ax2.set_title("Training MSE Delta vs. C++ e-means@3 & @5 (All dead=0)")
    lo = min(min(d3), min(d5), -0.3)
    hi = max(max(d3), max(d5), 0.5)
    ax2.set_xlim(lo * 1.55 - 0.15, hi * 1.45 + 0.18)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.8)

    for bars in (bb, bq):
        for bar in bars:
            w = bar.get_width()
            off = -0.02 if w < 0 else 0.02
            ha = "right" if w < 0 else "left"
            ax2.text(w + off, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}%",
                     va="center", ha=ha, fontsize=7.8)

    fig.suptitle("j-means Across 8 Real & Synthetic Benchmarks (Same-Session Interleaved, T=24, 3 Seeds)", fontsize=12, fontweight="bold")
    out = FIG_DIR / "speedup_summary.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_ablations(data):
    abl = data["ablations"]
    ds_names = list(abl.keys())
    fig, axes = plt.subplots(1, len(ds_names), figsize=(17.2, 4.9), constrained_layout=True)
    if len(ds_names) == 1:
        axes = [axes]

    short = [
        "1. IHCQ +\nBasic IVF",
        "2. + Balanced\nAdaptive IVF",
        "3. + VNL & Compact\nSpectral (Full)",
    ]
    colors = ["#64748b", "#0ea5e9", "#059669"]

    for ax, ds in zip(axes, ds_names):
        variants = list(abl[ds].keys())
        times = [abl[ds][v]["median_time"] for v in variants]
        macs = [abl[ds][v]["median_raw_macs"] / 1e9 for v in variants]
        tr_mses = [abl[ds][v]["median_train_mse"] for v in variants]
        ref_t = times[0]
        ref_m = macs[0]
        x = np.arange(len(variants))
        bars = ax.bar(x, times, color=colors[: len(variants)], width=0.52, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(short[: len(variants)], fontsize=8.3)
        ax.set_title(ds)
        if ax is axes[0]:
            ax.set_ylabel("Wall-Clock Time (s, 3-seed median)")
        ymax = max(times) * 1.42
        ax.set_ylim(0, ymax)

        for idx, (bar, t, mc, tm) in enumerate(zip(bars, times, macs, tr_mses)):
            d_pct = (tm - tr_mses[0]) / tr_mses[0] * 100.0
            if idx == 0:
                lbl = f"{t:.2f}s\n({mc:.0f}G MACs)"
            else:
                lbl = f"{t:.2f}s ({ref_t / t:.1f}x)\n{mc:.0f}G ({ref_m / mc:.1f}x less)\nMSE {d_pct:+.2f}%"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                t + ymax * 0.025,
                lbl,
                ha="center", va="bottom", fontsize=7.4, fontweight="bold" if idx == len(bars) - 1 else "normal",
                color="#065f46" if idx == len(bars) - 1 else "#1e293b",
            )

    fig.suptitle("j-means Component Ablation Ladder: Wall-Clock, Raw MACs & Train MSE (Same Session, T=24, 3 Seeds)", fontsize=12.2, fontweight="bold")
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
