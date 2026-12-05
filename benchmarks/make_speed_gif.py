"""Generate an animated wall-clock speed-race GIF comparing k-means, e-means, and j-means.

Reads verified same-session measurements directly from benchmarks/sklearn_results.json and
benchmarks/results.json so every frame reflects exact measured timings.
Outputs: benchmarks/figures/speed_race.gif
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
RESULTS_JSON = ROOT / "results.json"
SKLEARN_JSON = ROOT / "sklearn_results.json"
OUT_GIF = ROOT / "figures" / "speed_race.gif"


def _load_race_data():
    sk_data = json.loads(SKLEARN_JSON.read_text())
    res_data = json.loads(RESULTS_JSON.read_text())

    # Panel A: GIST-100K (d=960, k=512) — sklearn.KMeans vs MiniBatch vs e-means vs j-means
    gist_m = sk_data["GIST-100K (d=960, k=512)"]["methods"]
    t_sk = float(gist_m["sklearn.KMeans (n_init=1, max_iter=25)"]["time"])
    t_mb = float(gist_m["sklearn.MiniBatchKMeans"]["time"])
    t_em_g = float(gist_m["e-means@5 (C++)"]["time"])
    t_j_g = float(gist_m["jmeans.KMeans [balanced]"]["time"])
    tr_sk = float(gist_m["sklearn.KMeans (n_init=1, max_iter=25)"]["train_mse"])
    tr_j_g = float(gist_m["jmeans.KMeans [balanced]"]["train_mse"])

    panel_a = {
        "title": "GIST-100K (d=960, k=512) — Drop-In sklearn Race",
        "subtitle": f"sklearn.KMeans capped at max_iter=25  •  Train MSE: j-means {tr_j_g:.4f} vs sklearn {tr_sk:.4f}",
        "ref_time": t_sk,
        "ref_label": "vs sklearn",
        "rows": [
            {"label": "j-means\n(jmeans.KMeans)", "time": t_j_g, "color": "#059669", "hi": True},
            {"label": "e-means@5\n(C++ FP32 Flat)", "time": t_em_g, "color": "#f59e0b", "hi": False},
            {"label": "MiniBatchKMeans\n(scikit-learn)", "time": t_mb, "color": "#3b82f6", "hi": False},
            {"label": "sklearn.KMeans\n(25 iters, 1 init)", "time": t_sk, "color": "#dc2626", "hi": False},
        ],
    }

    # Panel B: SIFT-1M (990K x 128, k=16,384) — Same-Session Equal-Train-MSE Engine Race (T=24)
    sift_m = res_data["large_scale"]["SIFT-1M (k=16384)"]["methods"]
    t_em2_s = float(sift_m["e-means@2 (C++ Flat)"]["median_time"])
    t_em3_s = float(sift_m["e-means@3 (C++ Flat)"]["median_time"])
    t_ivf2_s = float(sift_m["e-means-ivf@2 (C++ FP32)"]["median_time"])
    t_j_bal = float(sift_m["j-means [balanced]"]["median_time"])
    tr_j_bal = float(sift_m["j-means [balanced]"]["median_train_mse"])
    tr_em2 = float(sift_m["e-means@2 (C++ Flat)"]["median_train_mse"])

    panel_b = {
        "title": "SIFT-1M (990K × 128, k=16,384) — Equal-Train-MSE Race",
        "subtitle": f"Same-session T=24 (3-seed median)  •  Train MSE: j-means {tr_j_bal:,.0f} vs e-means@2 {tr_em2:,.0f}",
        "ref_time": t_em2_s,
        "ref_label": "vs e-means@2",
        "rows": [
            {"label": "j-means [balanced]\n(VNL + Adapt-IVF)", "time": t_j_bal, "color": "#059669", "hi": True},
            {"label": "e-means-ivf@2\n(C++ FP32 IVF)", "time": t_ivf2_s, "color": "#f59e0b", "hi": False},
            {"label": "e-means@2\n(C++ Flat, iso-MSE)", "time": t_em2_s, "color": "#475569", "hi": False},
            {"label": "e-means@3\n(C++ Flat, 3 ep)", "time": t_em3_s, "color": "#64748b", "hi": False},
        ],
    }

    return panel_a, panel_b


def _build_timeline(max_t: float):
    """Multi-gear transparent timeline: real-time for the opening burst, then fast-forward."""
    frames = []  # list of (sim_t, speed_tag, duration_ms)
    fps = 12
    dt_ms = int(round(1000 / fps))

    # Brief 0.35s hold at t=0 so viewer sees the starting gate cleanly
    frames.append((0.0, "READY", 400))

    # Gear 1: 0.0 -> 2.5s at 1x real-time (so viewer feels j-means v3 snap to DONE!)
    t = 0.0
    t_g1 = min(2.5, max_t)
    while t < t_g1:
        t = min(t_g1, t + 1.0 / fps)
        frames.append((t, "1× real-time", dt_ms))

    # Gear 2: 2.5 -> 13.0s at 4x
    t_g2 = min(13.0, max_t)
    while t < t_g2:
        t = min(t_g2, t + 4.0 / fps)
        frames.append((t, "4× fast-fwd", dt_ms))

    # Gear 3: 13.0 -> max_t at 16x
    while t < max_t:
        t = min(max_t, t + 16.0 / fps)
        frames.append((t, "16× fast-fwd", dt_ms))

    # Hold final completed board for 3.2s
    frames.append((max_t, "COMPLETE", 3200))
    return frames


def _draw_panel(ax, panel, sim_t: float):
    ax.clear()
    ax.set_xlim(0.0, 1.44)
    ax.set_ylim(-0.58, len(panel["rows"]) - 0.35)
    ax.invert_yaxis()
    ax.axis("off")

    # Panel title + subtitle
    ax.text(0.0, -0.52, panel["title"], fontsize=11.0, fontweight="bold", color="#0f172a", va="top")
    ax.text(0.0, -0.24, panel["subtitle"], fontsize=8.0, color="#475569", va="top")

    bar_x0 = 0.34
    bar_w = 0.72
    bar_h = 0.56

    for i, row in enumerate(panel["rows"]):
        y_center = i + 0.30
        y0 = y_center - bar_h / 2.0
        t_done = row["time"]
        frac = min(1.0, sim_t / max(t_done, 1e-6))
        done = sim_t >= t_done - 1e-6

        # Method label on left
        ax.text(
            bar_x0 - 0.025, y_center, row["label"],
            ha="right", va="center",
            fontsize=8.6,
            fontweight="bold" if row["hi"] else "medium",
            color="#065f46" if row["hi"] else "#1e293b",
            linespacing=1.18,
        )

        # Background track
        track_ec = "#10b981" if (row["hi"] and done) else "#cbd5e1"
        track_lw = 1.6 if (row["hi"] and done) else 0.9
        track = FancyBboxPatch(
            (bar_x0, y0), bar_w, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor="#f1f5f9", edgecolor=track_ec, linewidth=track_lw, zorder=1,
        )
        ax.add_patch(track)

        # Progress fill
        if frac > 0.008:
            fill_w = max(0.024, bar_w * frac)
            r_fill = min(0.055, fill_w * 0.42)
            fill = FancyBboxPatch(
                (bar_x0, y0), fill_w, bar_h,
                boxstyle=f"round,pad=0.0,rounding_size={r_fill:.4f}",
                facecolor=row["color"], edgecolor="none", alpha=0.95 if done else 0.84, zorder=2,
            )
            ax.add_patch(fill)

        # Inside-bar label
        if done:
            ax.text(
                bar_x0 + bar_w * 0.5, y_center,
                f"✓  DONE  ({t_done:.2f}s)",
                ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="white", zorder=4,
            )
        elif frac >= 0.24:
            ax.text(
                bar_x0 + bar_w * frac - 0.02, y_center,
                f"{int(frac * 100)}%",
                ha="right", va="center",
                fontsize=8.0, fontweight="bold", color="white", zorder=4,
            )
        elif sim_t > 0.0:
            ax.text(
                bar_x0 + max(0.04, bar_w * frac) + 0.02, y_center,
                f"{int(frac * 100)}%",
                ha="left", va="center",
                fontsize=7.8, fontweight="bold", color="#475569", zorder=4,
            )

        # Right-side live readout / speedup badge
        rx = bar_x0 + bar_w + 0.025
        if done:
            sp = panel["ref_time"] / t_done
            if sp >= 1.15:
                badge = f"{sp:.1f}× faster"
                fc = "#d1fae5" if row["hi"] else "#f1f5f9"
                ec = "#059669" if row["hi"] else "#cbd5e1"
                tc = "#065f46" if row["hi"] else "#334155"
                ax.text(
                    rx, y_center, badge,
                    ha="left", va="center",
                    fontsize=8.4 if row["hi"] else 8.0,
                    fontweight="bold" if row["hi"] else "semibold",
                    color=tc,
                    bbox=dict(boxstyle="round,pad=0.28", fc=fc, ec=ec, lw=1.1 if row["hi"] else 0.7),
                    zorder=5,
                )
            elif abs(sp - 1.0) <= 0.05:
                ax.text(
                    rx, y_center, "1.0× (base)",
                    ha="left", va="center", fontsize=8.0, color="#64748b", zorder=5,
                )
            else:
                ax.text(
                    rx, y_center, f"{sp:.2f}× (3 ep)",
                    ha="left", va="center", fontsize=8.0, color="#64748b", zorder=5,
                )
        else:
            ax.text(
                rx, y_center, f"{sim_t:5.1f}s ...",
                ha="left", va="center", fontsize=8.0, color="#94a3b8", family="monospace", zorder=5,
            )


def render_gif():
    panel_a, panel_b = _load_race_data()
    max_t = max(
        max(r["time"] for r in panel_a["rows"]),
        max(r["time"] for r in panel_b["rows"]),
    )
    timeline = _build_timeline(max_t)

    fig = plt.figure(figsize=(11.8, 5.0), dpi=100, facecolor="white")
    gs = fig.add_gridspec(1, 2, left=0.02, right=0.98, top=0.79, bottom=0.09, wspace=0.06)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Static header & footer artists
    fig.text(
        0.025, 0.945,
        "Clustering Wall-Clock Speed Race: k-means vs. e-means vs. j-means",
        fontsize=14.2, fontweight="bold", color="#0f172a", va="top",
    )
    fig.text(
        0.025, 0.872,
        "24-Core AMD EPYC 9254 CPU  •  Same-session back-to-back runs  •  Dead clusters = 0 across all j-means presets",
        fontsize=8.8, color="#475569", va="top",
    )
    fig.text(
        0.025, 0.025,
        "Source: measured wall-clock timings from benchmarks/sklearn_results.json & benchmarks/results.json (zero synthetic extrapolation).",
        fontsize=7.7, color="#64748b", va="bottom",
    )

    clock_text = fig.text(
        0.975, 0.922, "",
        ha="right", va="center",
        fontsize=10.5, fontweight="bold", family="monospace", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#cbd5e1", lw=1.2),
    )

    rgb_frames = []
    durations = []

    for sim_t, tag, dur_ms in timeline:
        _draw_panel(ax1, panel_a, sim_t)
        _draw_panel(ax2, panel_b, sim_t)

        if tag == "COMPLETE":
            clock_text.set_text(f"DONE  {sim_t:5.2f}s")
            clock_text.set_color("#065f46")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.38", fc="#ecfdf5", ec="#059669", lw=1.4))
        elif tag == "READY":
            clock_text.set_text(f"t = {sim_t:5.2f}s  [READY]")
            clock_text.set_color("#334155")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#cbd5e1", lw=1.2))
        else:
            clock_text.set_text(f"t = {sim_t:5.2f}s  [{tag}]")
            clock_text.set_color("#0f172a")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#94a3b8", lw=1.2))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        buf.seek(0)
        rgb_frames.append(Image.open(buf).convert("RGB"))
        durations.append(dur_ms)

    plt.close(fig)

    # Build a shared global 128-color palette from a mid + final composite so GIF delta compression
    # shrinks file size ~5x with zero dithering speckle!
    w, h = rgb_frames[0].size
    pal_src = Image.new("RGB", (w, h * 2))
    pal_src.paste(rgb_frames[len(rgb_frames) // 2], (0, 0))
    pal_src.paste(rgb_frames[-1], (0, h))
    master_pal = pal_src.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pil_frames = [im.quantize(palette=master_pal, dither=Image.Dither.NONE) for im in rgb_frames]

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pil_frames[1:],
        optimize=True,
        duration=durations,
        loop=0,
    )
    size_kb = OUT_GIF.stat().st_size / 1024.0
    print(f"Wrote {OUT_GIF} ({len(pil_frames)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    render_gif()
