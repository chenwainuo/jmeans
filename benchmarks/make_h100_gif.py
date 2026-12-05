"""Generate animated NVIDIA H100 80GB speed-race GIF from verified benchmarks/gpu_results.json.

Shows live synchronized wall-clock race on NVIDIA H100 80GB HBM3:
  Panel A: 20M x 1024-d, k=262,144 (41.0 GB FP16 in HBM3, exact Dino10B codebook size)
  Panel B: 100M x 1024-d, k=131,072 (102.4 GB uint8 Dino10B-style out-of-core on 1 H100)
Outputs: benchmarks/figures/h100_race.gif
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
GPU_JSON = ROOT / "gpu_results.json"
OUT_GIF = ROOT / "figures" / "h100_race.gif"


def _load_panels():
    data = json.loads(GPU_JSON.read_text())
    lg = data["large_in_vram"]
    d100 = data["dino100m_streaming"]

    # Panel A: 20M x 1024-d at k=262,144 (exact Dino10B codebook) if available, else k=131,072
    if "20M x 1024-d (k=262144, 41.0GB FP16)" in lg:
        m20 = lg["20M x 1024-d (k=262144, 41.0GB FP16)"]["methods"]
        k_str = "262,144"
        sub_tag = "Dino10B Codebook"
    else:
        m20 = lg["20M x 1024-d (k=131072, 41.0GB FP16)"]["methods"]
        k_str = "131,072"
        sub_tag = "In-VRAM HBM3"

    t_j_bal = float(m20["j-means [balanced]"]["time"])
    t_j_qual = float(m20["j-means [quality]"]["time"])
    t_em2 = float(m20["e-means@2 (Meta Triton FP16)"]["time"])
    t_em3 = float(m20["e-means@3 (Meta Triton FP16)"]["time"])
    t_em5 = float(m20["e-means@5 (Meta Triton FP16)"]["time"])
    mse_jq = float(m20["j-means [quality]"]["mse"])
    mse_em3 = float(m20["e-means@3 (Meta Triton FP16)"]["mse"])

    panel_a = {
        "title": f"20M × 1024-d, k={k_str} (41 GB FP16) — {sub_tag}",
        "subtitle": f"Exact FP64 eval MSE: j-means [qual] {mse_jq:.4f} vs Meta @3 {mse_em3:.4f} • All j-means dead = 0",
        "ref_time": t_em3,
        "rows": [
            {"label": "j-means [balanced]\n(128-d IVF + VNL)", "time": t_j_bal, "color": "#059669", "hi": True, "ref_cmp": t_em2, "ref_tag": "vs @2"},
            {"label": "j-means [quality]\n(128-d IVF + VNL)", "time": t_j_qual, "color": "#0d9488", "hi": True, "ref_cmp": t_em3, "ref_tag": "vs @3"},
            {"label": "Meta e-means@2\n(Triton FP16 Flat)", "time": t_em2, "color": "#3b82f6", "hi": False, "ref_cmp": None, "ref_tag": "iso-@2 base"},
            {"label": "Meta e-means@3\n(Triton FP16 Flat)", "time": t_em3, "color": "#475569", "hi": False, "ref_cmp": None, "ref_tag": "iso-@3 base"},
            {"label": "Meta e-means@5\n(Triton FP16 Flat)", "time": t_em5, "color": "#dc2626", "hi": False, "ref_cmp": None, "ref_tag": "5-ep flat"},
        ],
    }

    # Panel B: 100M x 1024-d (102.4 GB uint8) Dino10B-Style Out-of-Core Streaming on 1 H100
    r_f = d100["runs"]["j-means [fast, vnl=1]"]
    r_b = d100["runs"]["j-means [balanced, vnl=2]"]
    meta_ref = d100["meta_reference_20M_slice"]
    t_100_f = float(r_f["time"])
    t_100_b = float(r_b["time"])
    t_m2_100 = float(meta_ref["e-means@2_on_20M_slice"]["projected_100M_compute_only_s"])
    t_m3_100 = float(meta_ref["e-means@3_on_20M_slice"]["projected_100M_compute_only_s"])
    t_m5_100 = float(meta_ref["e-means@5_on_20M_slice"]["projected_100M_compute_only_s"])
    vram_pk = float(r_b["peak_vram_gb"])

    panel_b = {
        "title": "100M × 1024-d, k=131,072 (102.4 GB uint8) — Dino10B-Style",
        "subtitle": f"Single H100 80GB (peak {vram_pk:.1f} GB VRAM) • Meta FP16 (205 GB) OOMs; shown = 5×20M compute floor*",
        "ref_time": t_m5_100,
        "rows": [
            {"label": "j-means [fast]\n(Out-of-Core, 1 VNL)", "time": t_100_f, "color": "#059669", "hi": True, "ref_cmp": t_m2_100, "ref_tag": "vs @2*"},
            {"label": "j-means [balanced]\n(Out-of-Core, 2 VNL)", "time": t_100_b, "color": "#0d9488", "hi": True, "ref_cmp": t_m5_100, "ref_tag": "vs @5*"},
            {"label": "Meta e-means@2*\n(OOM; 5×20M floor)", "time": t_m2_100, "color": "#3b82f6", "hi": False, "ref_cmp": None, "ref_tag": "OOM in-VRAM"},
            {"label": "Meta e-means@3*\n(OOM; 5×20M floor)", "time": t_m3_100, "color": "#475569", "hi": False, "ref_cmp": None, "ref_tag": "OOM in-VRAM"},
            {"label": "Meta e-means@5*\n(OOM; 5×20M floor)", "time": t_m5_100, "color": "#dc2626", "hi": False, "ref_cmp": None, "ref_tag": "OOM in-VRAM"},
        ],
    }

    return panel_a, panel_b


def _build_timeline(max_t: float):
    frames = []
    fps = 12
    dt_ms = int(round(1000 / fps))
    frames.append((0.0, "READY", 450))

    # Gear 1: 0 -> 8s at 2x (watch j-means finish 20M right away!)
    t = 0.0
    t_g1 = min(8.0, max_t)
    while t < t_g1:
        t = min(t_g1, t + 2.0 / fps)
        frames.append((t, "2× speed", dt_ms))

    # Gear 2: 8 -> 40s at 8x (watch j-means finish 100M!)
    t_g2 = min(45.0, max_t)
    while t < t_g2:
        t = min(t_g2, t + 8.0 / fps)
        frames.append((t, "8× fast-fwd", dt_ms))

    # Gear 3: 45 -> max_t at 24x
    while t < max_t:
        t = min(max_t, t + 24.0 / fps)
        frames.append((t, "24× fast-fwd", dt_ms))

    frames.append((max_t, "COMPLETE", 3600))
    return frames


def _draw_panel(ax, panel, sim_t: float):
    ax.clear()
    ax.set_xlim(0.0, 1.48)
    ax.set_ylim(-0.62, len(panel["rows"]) - 0.30)
    ax.invert_yaxis()
    ax.axis("off")

    ax.text(0.0, -0.56, panel["title"], fontsize=10.6, fontweight="bold", color="#0f172a", va="top")
    ax.text(0.0, -0.24, panel["subtitle"], fontsize=7.6, color="#475569", va="top")

    bar_x0 = 0.35
    bar_w = 0.72
    bar_h = 0.56

    for i, row in enumerate(panel["rows"]):
        y_center = i + 0.32
        y0 = y_center - bar_h / 2.0
        t_done = row["time"]
        frac = min(1.0, sim_t / max(t_done, 1e-6))
        done = sim_t >= t_done - 1e-6

        ax.text(
            bar_x0 - 0.025, y_center, row["label"],
            ha="right", va="center",
            fontsize=8.3,
            fontweight="bold" if row["hi"] else "medium",
            color="#065f46" if row["hi"] else "#1e293b",
            linespacing=1.15,
        )

        track_ec = "#10b981" if (row["hi"] and done) else "#cbd5e1"
        track_lw = 1.6 if (row["hi"] and done) else 0.9
        track = FancyBboxPatch(
            (bar_x0, y0), bar_w, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor="#f1f5f9", edgecolor=track_ec, linewidth=track_lw, zorder=1,
        )
        ax.add_patch(track)

        if frac > 0.008:
            fill_w = max(0.024, bar_w * frac)
            r_fill = min(0.055, fill_w * 0.42)
            fill = FancyBboxPatch(
                (bar_x0, y0), fill_w, bar_h,
                boxstyle=f"round,pad=0.0,rounding_size={r_fill:.4f}",
                facecolor=row["color"], edgecolor="none", alpha=0.95 if done else 0.84, zorder=2,
            )
            ax.add_patch(fill)

        if done:
            ax.text(
                bar_x0 + bar_w * 0.5, y_center,
                f"✓  DONE  ({t_done:.1f}s)",
                ha="center", va="center",
                fontsize=8.4, fontweight="bold", color="white", zorder=4,
            )
        elif frac >= 0.24:
            ax.text(
                bar_x0 + bar_w * frac - 0.02, y_center,
                f"{int(frac * 100)}%",
                ha="right", va="center",
                fontsize=7.9, fontweight="bold", color="white", zorder=4,
            )
        elif sim_t > 0.0:
            ax.text(
                bar_x0 + max(0.04, bar_w * frac) + 0.02, y_center,
                f"{int(frac * 100)}%",
                ha="left", va="center",
                fontsize=7.6, fontweight="bold", color="#475569", zorder=4,
            )

        rx = bar_x0 + bar_w + 0.025
        if done:
            if row["ref_cmp"] is not None:
                sp = row["ref_cmp"] / t_done
                badge = f"{sp:.1f}× {row['ref_tag']}"
                ax.text(
                    rx, y_center, badge,
                    ha="left", va="center",
                    fontsize=8.2, fontweight="bold", color="#065f46",
                    bbox=dict(boxstyle="round,pad=0.26", fc="#d1fae5", ec="#059669", lw=1.1),
                    zorder=5,
                )
            else:
                ax.text(
                    rx, y_center, row["ref_tag"],
                    ha="left", va="center", fontsize=7.6, color="#64748b", zorder=5,
                )
        else:
            ax.text(
                rx, y_center, f"{sim_t:5.1f}s ...",
                ha="left", va="center", fontsize=7.8, color="#94a3b8", family="monospace", zorder=5,
            )


def render_gif():
    panel_a, panel_b = _load_panels()
    max_t = max(
        max(r["time"] for r in panel_a["rows"]),
        max(r["time"] for r in panel_b["rows"]),
    )
    timeline = _build_timeline(max_t)

    fig = plt.figure(figsize=(12.2, 5.4), dpi=100, facecolor="white")
    gs = fig.add_gridspec(1, 2, left=0.02, right=0.98, top=0.79, bottom=0.09, wspace=0.05)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.text(
        0.025, 0.948,
        "NVIDIA H100 80GB Speed Race: Meta FAIR e-means (Triton) vs. j-means v1.0",
        fontsize=14.0, fontweight="bold", color="#0f172a", va="top",
    )
    fig.text(
        0.025, 0.875,
        "Single NVIDIA H100 80GB HBM3 • Official Meta FAIR faiss/contrib/e_means (Triton FP16) • Fused Hopper Triton VNL + IVF",
        fontsize=8.7, color="#475569", va="top",
    )
    fig.text(
        0.025, 0.024,
        "Source: measured H100 timings in benchmarks/gpu_results.json (*100M Meta times = 5× measured 20M compute-only floor; 205GB FP16 OOMs 80GB VRAM).",
        fontsize=7.4, color="#64748b", va="bottom",
    )

    clock_text = fig.text(
        0.975, 0.922, "",
        ha="right", va="center",
        fontsize=10.3, fontweight="bold", family="monospace", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=1.0),
    )

    pil_frames = []
    durations = []
    for sim_t, tag, dur_ms in timeline:
        _draw_panel(ax1, panel_a, sim_t)
        _draw_panel(ax2, panel_b, sim_t)
        if tag == "COMPLETE":
            clock_text.set_text(f"DONE  {sim_t:5.1f}s")
            clock_text.set_color("#065f46")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#059669", lw=1.2))
        elif tag == "READY":
            clock_text.set_text("T =  0.0s  [READY]")
            clock_text.set_color("#475569")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#cbd5e1", lw=1.0))
        else:
            clock_text.set_text(f"T = {sim_t:5.1f}s  [{tag}]")
            clock_text.set_color("#0f172a")
            clock_text.set_bbox(dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=1.0))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128))
        durations.append(dur_ms)

    plt.close(fig)
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {OUT_GIF} ({len(pil_frames)} frames, {OUT_GIF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    render_gif()
