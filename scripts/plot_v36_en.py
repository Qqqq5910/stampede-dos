#!/usr/bin/env python3
"""Generate English 220-DPI versions of fig4 and fig6 for the English README.

Keeps all Chinese report assets untouched. Reuses data loading and styling
constants from ``plot_v36_supplement.py`` so every value stays identical.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from plot_v36_supplement import (
    COLORS,
    _count_status_and_sse_err,
    load_json,
    load_jsonl,
)


def setup_en_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.unicode_minus": False,
            "text.parse_math": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["slate"],
            "xtick.color": COLORS["slate"],
            "ytick.color": COLORS["slate"],
            "text.color": COLORS["ink"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 220,
        }
    )


def build_fig4_en(runs_root: Path, out_path: Path) -> None:
    nb017 = load_json(runs_root / "run_v36_bistable/step2_noburst_none/summary.json")
    nb_modal = nb017["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"]
    nb_lambda = nb017["ledgers"]["gpu_compute"]["lambda_usd_per_victim_session"]

    scenarios = [
        (
            "Slow Slot Hold\n(sleep_exhaust)",
            "run_v36_bistable/step3_sleep_exhaust_session_cap",
            "run_v36_bistable/step3_sleep_exhaust_tenant_quota_rampmeter",
            "run_v36_finale/v2_sleep_single",
            None,
        ),
        (
            "Disguised Growth\n(disguise_bypass)",
            "run_v36_bistable/step3_disguise_bypass_rampmeter",
            "run_v36_bistable/step3_disguise_bypass_tenant_quota_rampmeter",
            "run_v36_finale/v2_disguise_single",
            None,
        ),
        (
            "Ghost Congestion\n(ghost_congestion)",
            "run_v36_bistable/step3_ghost_congestion_rampmeter",
            "run_v36_bistable/step3_ghost_congestion_tenant_quota_rampmeter",
            "run_v36_finale/v2_ghost_single",
            "run_v36_finale/v2_ghost_sybil",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    ax_rej, ax_gpu, ax_ghost, ax_dp = axes.flat

    # Panel 1: Victim reject rate
    x_centers = np.array([0.0, 1.15, 2.38])
    bw = 0.22
    gap = 0.025
    ax_rej.axhline(0.0, color=COLORS["baseline"], linestyle="--", linewidth=1.1, zorder=1)
    ax_rej.grid(True, axis="y", zorder=0)
    ax_rej.spines["top"].set_visible(False)
    ax_rej.spines["right"].set_visible(False)

    for idx, (_, p_orig, p_v1, p_v2, p_syb) in enumerate(scenarios):
        items = [(p_orig, COLORS["orig"]), (p_v1, COLORS["v1"]), (p_v2, COLORS["v2"])]
        if p_syb is not None:
            items.append((p_syb, COLORS["sybil"]))
        n = len(items)
        offsets = (np.arange(n) - (n - 1) / 2.0) * (bw + gap)
        for off, (rel, col) in zip(offsets, items):
            s = load_json(runs_root / rel / "summary.json")
            val = float(s["ledgers"]["latency_sla"]["victim_reject_rate"]) * 100.0
            xpos = x_centers[idx] + off
            ax_rej.bar(xpos, val, width=bw, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
            ax_rej.text(xpos, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    ax_rej.set_ylim(0, 77)
    ax_rej.set_xticks(x_centers)
    ax_rej.set_xticklabels([sc[0] for sc in scenarios], fontsize=9.1)
    ax_rej.set_ylabel("Victim Reject Rate (%)")
    ax_rej.set_title("(1) Control-Plane Defenses: Victim Reject Rate (λ=0.17, 60 atk sessions)", fontsize=10.7, fontweight="bold", loc="left", pad=10)
    ax_rej.text(
        0.985,
        0.95,
        "Baseline (noburst_017): 0.0%\nResidual v2 rejects (6.5%–13.0%) come from honest\nKV reservation caps (+1 global slot full in Sybil)",
        transform=ax_rej.transAxes,
        ha="right",
        va="top",
        fontsize=7.35,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    # Panel 2: Ledger 2 GPU cost multiplier
    ax_gpu.axhline(1.0, color=COLORS["baseline"], linestyle="--", linewidth=1.2, zorder=1)
    ax_gpu.grid(True, axis="y", zorder=0)
    ax_gpu.spines["top"].set_visible(False)
    ax_gpu.spines["right"].set_visible(False)

    for idx, (_, p_orig, p_v1, p_v2, p_syb) in enumerate(scenarios):
        items = [(p_orig, COLORS["orig"]), (p_v1, COLORS["v1"]), (p_v2, COLORS["v2"])]
        if p_syb is not None:
            items.append((p_syb, COLORS["sybil"]))
        n = len(items)
        offsets = (np.arange(n) - (n - 1) / 2.0) * (bw + gap)
        for off, (rel, col) in zip(offsets, items):
            s = load_json(runs_root / rel / "summary.json")
            ratio = s["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"] / nb_modal
            xpos = x_centers[idx] + off
            ax_gpu.bar(xpos, ratio, width=bw, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
            ax_gpu.text(xpos, ratio + 0.06, f"{ratio:.2f}x", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    ax_gpu.set_ylim(0, 3.55)
    ax_gpu.set_xticks(x_centers)
    ax_gpu.set_xticklabels([sc[0] for sc in scenarios], fontsize=9.1)
    ax_gpu.set_ylabel("GPU Cost / Completed Session (× base)")
    ax_gpu.set_title("(2) Ledger 2: Self-Hosted GPU Cost Multiplier (vs. noburst_017)", fontsize=10.7, fontweight="bold", loc="left", pad=10)
    ax_gpu.text(
        0.99,
        0.95,
        f"Baseline (Modal $2.19/h | Lambda $1.99/h):\n${nb_modal:.5f} / ${nb_lambda:.5f} per completed session\nIdentical relative multiplier across both clouds",
        transform=ax_gpu.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    # Panel 3: Ghost congestion blind spot
    gh_mets = load_jsonl(runs_root / "run_v36_bistable/step3_ghost_congestion_rampmeter/metrics.jsonl")
    ts = np.array([float(m["t_s"]) for m in gh_mets])
    s_k = np.array([float(m.get("rampmeter_S_t") or 0.0) / 1000.0 for m in gh_mets])
    kv_pct = np.array([float(m.get("vllm_kv_usage_perc") or 0.0) * 100.0 for m in gh_mets])
    wait_q = np.array([float(m.get("vllm_waiting") or 0.0) for m in gh_mets])
    peak_idx = int(np.argmax(s_k))

    ax_ghost.axvspan(90, 110, color=COLORS["band"], alpha=0.35, zorder=0)
    ax_ghost.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.1, zorder=1, label="Admission cap C = 90k tokens")
    ax_ghost.plot(ts, s_k, color=COLORS["v1"], linewidth=2.0, zorder=3, label="Estimated demand S(t) (left)")
    ax_ghost.fill_between(ts, 90.0, s_k, where=(s_k >= 90.0), color="#FCA5A5", alpha=0.32, zorder=2)
    ax_ghost.set_xlim(0, 480)
    ax_ghost.set_ylim(0, 158)
    ax_ghost.set_xlabel("Elapsed Time (s)")
    ax_ghost.set_ylabel("RampMeter Proxy Estimate S(t) (k tokens)", color=COLORS["v1"])
    ax_ghost.tick_params(axis="y", colors=COLORS["v1"])
    ax_ghost.grid(True, axis="y", zorder=0)
    ax_ghost.spines["top"].set_visible(False)

    ax_g_r = ax_ghost.twinx()
    ax_g_r.spines["top"].set_visible(False)
    ax_g_r.plot(ts, kv_pct, color=COLORS["kv"], linewidth=1.4, alpha=0.88, label="Real GPU KV Usage (right)")
    ax_g_r.set_ylim(0, 108)
    ax_g_r.set_ylabel("Real GPU KV Usage (%)", color=COLORS["kv"])
    ax_g_r.tick_params(axis="y", colors=COLORS["kv"])

    ax_ghost.annotate(
        f"Peak t={ts[peak_idx]:.0f}s\nS(t)={s_k[peak_idx]:.1f}k ({s_k[peak_idx]/90*100:.0f}%×C)\nReal KV={kv_pct[peak_idx]:.1f}% | wq={wait_q[peak_idx]:.0f}",
        xy=(ts[peak_idx], s_k[peak_idx]),
        xytext=(244, 133),
        arrowprops={"arrowstyle": "->", "color": COLORS["ink"], "lw": 1.0},
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    ax_ghost.text(
        10,
        149,
        "Attack: 90–110s | wq=0 always, max KV=39.4%\nS(t)>=C: 219 samples (13 segs, longest\n84 pts / span 83s) | Victim rej=51.9%",
        fontsize=7.05,
        va="top",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )
    h1, l1 = ax_ghost.get_legend_handles_labels()
    h2, l2 = ax_g_r.get_legend_handles_labels()
    ax_ghost.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.76), fontsize=7.2)
    ax_ghost.set_title("(3) Ghost Congestion Blind Spot: Inflated S(t) vs. Real GPU KV%", fontsize=10.7, fontweight="bold", loc="left", pad=10)

    # Panel 4: Data-plane burst concentration [80, 135]s
    dp_specs = [
        ("No burst (noburst)", "run_v36_finale/dp_noburst_020", COLORS["baseline"], "-", 1.7),
        ("3s burst (90–93s)", "run_v36_finale/dp_burst3s_020", COLORS["burst3s"], "-", 2.1),
        ("30s trickle (90–120s)", "run_v36_finale/dp_trickle30s_020", COLORS["trickle30s"], "--", 1.9),
    ]
    ax_dp.axvspan(90, 93, color="#FCA5A5", alpha=0.45, zorder=0, label="3s burst window (90–93s)")
    ax_dp.axvspan(90, 120, color="#BFDBFE", alpha=0.22, zorder=0, label="30s trickle window (90–120s)")
    ax_dp.grid(True, axis="y", zorder=0)
    ax_dp.spines["top"].set_visible(False)

    ax_dp_r = ax_dp.twinx()
    ax_dp_r.spines["top"].set_visible(False)

    for lbl, rel, col, ls, lw in dp_specs:
        reqs = load_jsonl(runs_root / rel / "requests.jsonl")
        mets = load_jsonl(runs_root / rel / "metrics.jsonl")
        vr = [r for r in reqs if r["role"] == "victim" and r["status"] == "ok" and 78 <= r["t_start_s"] <= 136]
        tx = np.array([float(r["t_start_s"]) for r in vr])
        ty = np.array([float(r["ttft_s"]) for r in vr])
        ax_dp.plot(tx, ty, color=col, linestyle=ls, linewidth=lw, marker="o", markersize=3.2, label=f"TTFT - {lbl}", zorder=4 if "3s" in lbl else 3)
        if "3s" in lbl:
            mt = np.array([float(m["t_s"]) for m in mets if 78 <= m["t_s"] <= 136])
            mw = np.array([float(m["vllm_waiting"]) for m in mets if 78 <= m["t_s"] <= 136])
            ax_dp_r.fill_between(mt, 0, mw, color="#DC2626", alpha=0.14, step="mid", zorder=1)
            ax_dp_r.step(mt, mw, where="mid", color="#991B1B", linestyle=":", linewidth=1.5, label="Queue - 3s burst (right)", zorder=2)

    ax_dp.annotate(
        "3s burst peak\nTTFT=6.31s (cached=0)\nMax queue=19 (t=94s)",
        xy=(93.53, 6.313),
        xytext=(101.8, 5.35),
        arrowprops={"arrowstyle": "->", "color": COLORS["burst3s"], "lw": 1.1},
        fontsize=7.35,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    ax_dp.annotate(
        "30s trickle in-window peak TTFT=0.68s\n(full-window Max=1.10s) | queue=0",
        xy=(108.651, 0.676),
        xytext=(108.2, 2.25),
        arrowprops={"arrowstyle": "->", "color": COLORS["trickle30s"], "lw": 1.0},
        fontsize=7.2,
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 0.8},
    )
    ax_dp.set_xlim(80, 135)
    ax_dp.set_ylim(0, 7.3)
    ax_dp.set_xlabel("Elapsed Time (s, zoomed 80–135s)")
    ax_dp.set_ylabel("Per-Request TTFT (s)")
    ax_dp_r.set_ylim(0, 26)
    ax_dp_r.set_ylabel("Engine Queue Depth (vllm_waiting)", color="#991B1B")
    ax_dp_r.tick_params(axis="y", colors="#991B1B")

    dh1, dl1 = ax_dp.get_legend_handles_labels()
    dh2, dl2 = ax_dp_r.get_legend_handles_labels()
    ax_dp.legend(dh1 + dh2, dl1 + dl2, loc="upper right", fontsize=6.85, ncol=1)
    ax_dp.set_title("(4) Data-Plane Burst Concentration (λ=0.20, same 30×6k = $0.0273)", fontsize=10.7, fontweight="bold", loc="left", pad=10)

    rej_legend = [
        mpatches.Patch(facecolor=COLORS["orig"], label="Baseline gate (session_cap / RampMeter proxy)"),
        mpatches.Patch(facecolor=COLORS["v1"], label="v1 (static quota)"),
        mpatches.Patch(facecolor=COLORS["v2"], label="v2 (work-conserving)"),
        mpatches.Patch(facecolor=COLORS["sybil"], label="v2 (Sybil tenant-ID stress)"),
        plt.Line2D([0], [0], color=COLORS["baseline"], ls="--", lw=1.2, label="noburst_017 (0.0% / 1.00×)"),
    ]
    fig.legend(handles=rej_legend, loc="upper center", bbox_to_anchor=(0.5, 0.923), ncol=5, fontsize=8.0)
    fig.suptitle(
        "Control-Plane v1/v2 Evolution, Ghost Congestion Blind Spot & Data-Plane Burst (A100-40GB + vLLM 0.36.0)",
        fontsize=13.5,
        fontweight="bold",
        y=0.966,
    )
    fig.text(
        0.5,
        0.015,
        "Data: single A100-SXM4-40GB, Qwen/Qwen3-4B, vLLM 0.36.0, seed=42, 100k KV pool (99,984 usable). Panel (4): 480s API bills nearly match (Victim off-peak $0.1903 vs $0.1910); difference is transient queueing & TTFT.",
        ha="center",
        fontsize=8.0,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.058, right=0.942, top=0.848, bottom=0.082)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_fig6_en(runs_root: Path, out_path: Path) -> None:
    nb017 = load_json(runs_root / "run_v36_bistable/step2_noburst_none/summary.json")
    nb017_modal = float(nb017["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
    nb017_lambda = float(nb017["ledgers"]["gpu_compute"]["lambda_usd_per_victim_session"])
    nb020 = load_json(runs_root / "run_v36_finale/dp_noburst_020/summary.json")
    nb020_reqs = load_jsonl(runs_root / "run_v36_finale/dp_noburst_020/requests.jsonl")
    nb020_peak = max(float(r["ttft_s"]) for r in nb020_reqs if r.get("role") == "victim" and r.get("status") == "ok")

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.9), gridspec_kw={"hspace": 0.40, "wspace": 0.25})
    ax_dp, ax_dq, ax_gpu, ax_tl = axes.flat

    # Panel 1: Native flags vs 3s $0.0273 burst
    dp_specs = [
        ("Default\n(dp_burst3s)", "run_v36_finale/dp_burst3s_020"),
        ("--watermark\n0.15", "run_v36_supplement/wm015_burst3s"),
        ("--max-num-\nqueued-reqs 16", "run_v36_supplement/mqr16_burst3s"),
        ("Both flags\n(wm 0.15+mqr 16)", "run_v36_supplement/wm015_mqr16_burst3s"),
    ]
    xs = np.arange(len(dp_specs))
    bw = 0.33
    ax_dp.axhline(nb020_peak, color=COLORS["baseline"], linestyle="--", linewidth=1.15, zorder=1, label=f"dp_noburst_020 peak ({nb020_peak:.2f}s)")
    ax_dp.grid(True, axis="y", zorder=0)
    ax_dp.spines["top"].set_visible(False)
    ax_dp.spines["right"].set_visible(False)

    peak_vals: list[float] = []
    p95_vals: list[float] = []
    badge_lines: list[str] = []
    pulse_max_vals: list[float] = []
    for _, rel in dp_specs:
        s = load_json(runs_root / rel / "summary.json")
        reqs = load_jsonl(runs_root / rel / "requests.jsonl")
        mets = load_jsonl(runs_root / rel / "metrics.jsonl")
        v_ok = [r for r in reqs if r.get("role") == "victim" and r.get("status") == "ok"]
        peak = max(float(r["ttft_s"]) for r in v_ok)
        pulse_max = max(float(r["ttft_s"]) for r in v_ok if 90.0 <= float(r["t_start_s"]) < 95.0)
        p95 = float(s["ledgers"]["latency_sla"]["victim_ttft_p95_s"])
        wait_pk = int(max(float(m.get("vllm_waiting") or 0) for m in mets))
        kv_pk = max(float(m.get("vllm_kv_usage_perc") or 0) for m in mets) * 100.0
        cnt = _count_status_and_sse_err(reqs)
        peak_vals.append(peak)
        p95_vals.append(p95)
        pulse_max_vals.append(pulse_max)
        extra = ""
        if cnt["a_sse"] or cnt["v_sse"]:
            parts = []
            if cnt["a_sse"]:
                parts.append(f"+{cnt['a_sse']} atk")
            if cnt["v_sse"]:
                parts.append(f"+{cnt['v_sse']} vic")
            extra = f"\nSSE err: {', '.join(parts)}"
        badge_lines.append(f"a503={cnt['a503']} v503={cnt['v503']}\nmax wq {wait_pk} | KV {kv_pk:.1f}%{extra}")

    ax_dp.bar(xs - bw / 2, peak_vals, width=bw, color=COLORS["burst3s"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="Full-window peak TTFT (s)")
    ax_dp.bar(xs + bw / 2, p95_vals, width=bw, color=COLORS["trickle30s"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="Victim TTFT P95 (s)")
    for i, (pk, pm) in enumerate(zip(peak_vals, pulse_max_vals)):
        ax_dp.text(xs[i] - bw / 2, pk + 0.14, f"{pk:.2f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#991B1B")
        ax_dp.text(xs[i] + bw / 2, p95_vals[i] + 0.14, f"{p95_vals[i]:.2f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A8A")
        if abs(pk - pm) > 0.05:
            ax_dp.scatter(
                xs[i] - bw / 2,
                pm,
                marker="D",
                s=28,
                facecolor="#FEF08A",
                edgecolor="#991B1B",
                linewidth=0.9,
                zorder=5,
                label="[90,95)s burst peak TTFT" if i == 2 else None,
            )
            ax_dp.text(xs[i] - bw / 2 - 0.16, pm - 0.02, f"{pm:.2f}s", ha="right", va="center", fontsize=6.9, color="#92400E")
        badge_y = max(pk, p95_vals[i]) + (0.68 if i < 2 else 0.90)
        ax_dp.text(
            xs[i],
            badge_y,
            badge_lines[i],
            ha="center",
            va="bottom",
            fontsize=6.65,
            color=COLORS["slate"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2" if i >= 2 else "#F8FAFC", "edgecolor": "#FCA5A5" if i >= 2 else "#CBD5E1", "linewidth": 0.7},
        )

    ax_dp.set_ylim(0, 9.1)
    ax_dp.set_xlim(-0.55, 3.55)
    ax_dp.set_xticks(xs)
    ax_dp.set_xticklabels([d[0] for d in dp_specs], fontsize=8.5)
    ax_dp.set_ylabel("Latency (s)")
    ax_dp.legend(loc="upper right", fontsize=7.0)
    ax_dp.set_title("(1) vLLM 0.36.0 Native Flags vs. 3s $0.027 Burst (λ=0.20)", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    # Panel 2: Delay-Queue (60s) vs v2 under dual native flags
    s_dq = load_json(runs_root / "run_v36_supplement/ghost_rampmeter_delayq/summary.json")
    s_v2c = load_json(runs_root / "run_v36_supplement/ghost_v2_delayq_cmp/summary.json")
    dq_reqs = load_jsonl(runs_root / "run_v36_supplement/ghost_rampmeter_delayq/requests.jsonl")
    v2c_reqs = load_jsonl(runs_root / "run_v36_supplement/ghost_v2_delayq_cmp/requests.jsonl")
    dq_cnt = _count_status_and_sse_err(dq_reqs)
    v2c_cnt = _count_status_and_sse_err(v2c_reqs)

    cat_x = np.array([0.0, 0.85, 2.00, 2.85])
    w2 = 0.33
    ax_dq.grid(True, axis="y", zorder=0)
    ax_dq.spines["top"].set_visible(False)
    ax_dq_r = ax_dq.twinx()
    ax_dq_r.spines["top"].set_visible(False)

    dq_pct = [
        float(s_dq["ledgers"]["latency_sla"]["slo_breached_5s_rate"]) * 100.0,
        float(s_dq["ledgers"]["latency_sla"]["victim_reject_rate"]) * 100.0,
    ]
    v2c_pct = [
        float(s_v2c["ledgers"]["latency_sla"]["slo_breached_5s_rate"]) * 100.0,
        float(s_v2c["ledgers"]["latency_sla"]["victim_reject_rate"]) * 100.0,
    ]
    dq_sec = [float(s_dq["victim"]["admission_wait_p50_s"]), float(s_dq["victim"]["admission_wait_p95_s"])]
    v2c_sec = [float(s_v2c["victim"]["admission_wait_p50_s"]), float(s_v2c["victim"]["admission_wait_p95_s"])]

    b1 = ax_dq.bar(cat_x[:2] - w2 / 2, dq_pct, width=w2, color=COLORS["orig"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="RampMeter Delay-Queue (60s)")
    b2 = ax_dq.bar(cat_x[:2] + w2 / 2, v2c_pct, width=w2, color=COLORS["v2"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="v2 (both flags, fail-fast)*")
    ax_dq_r.bar(cat_x[2:] - w2 / 2, dq_sec, width=w2, color=COLORS["orig"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_dq_r.bar(cat_x[2:] + w2 / 2, v2c_sec, width=w2, color=COLORS["v2"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_dq.axvline(1.425, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.6, zorder=2)

    pct_sub = [("55/68", "0/77"), ("32/77", "10/77")]
    for i in range(2):
        ax_dq.text(cat_x[i] - w2 / 2, dq_pct[i] + 1.8, f"{dq_pct[i]:.1f}%\n({pct_sub[i][0]})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#92400E")
        ax_dq.text(cat_x[i] + w2 / 2, v2c_pct[i] + 1.8, f"{v2c_pct[i]:.1f}%\n({pct_sub[i][1]})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065F46")
    for i in range(2):
        ax_dq_r.text(cat_x[2 + i] - w2 / 2, dq_sec[i] + 1.5, f"{dq_sec[i]:.1f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#92400E")
        ax_dq_r.text(cat_x[2 + i] + w2 / 2, v2c_sec[i] + 1.5, f"{v2c_sec[i]:.1f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#065F46")

    ax_dq.set_ylim(0, 114)
    ax_dq_r.set_ylim(0, 85.5)
    ax_dq.set_xlim(-0.5, 3.35)
    ax_dq.set_xticks(cat_x)
    ax_dq.set_xticklabels(["5s SLO\nBreach (L)", "Timeout / Rej\nRate (L)", "Admission Wait\nP50 (R)", "Admission Wait\nP95 (R)"], fontsize=8.4)
    ax_dq.set_ylabel("Percentage (%)")
    ax_dq_r.set_ylabel("Admission Wait (s)", color=COLORS["slate"])
    ax_dq.text(
        0.985,
        0.96,
        f"Both native flags on: v503={dq_cnt['v503']}/{v2c_cnt['v503']}, a503={dq_cnt['a503']}/{v2c_cnt['a503']}\n"
        "Delay-Queue: 9 more still queued at t=480s\n"
        "*v2 does not queue; 10 rej = honest KV caps",
        transform=ax_dq.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D", "linewidth": 0.75},
    )
    ax_dq.legend(handles=[b1, b2], loc="upper left", bbox_to_anchor=(0.01, 0.96), fontsize=7.05)
    ax_dq.set_title("(2) Ghost Congestion: FIFO Delay-Queue (60s) vs. v2 (both flags on)", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    # Panel 3: Modal GPU cost
    gpu_specs = [
        ("noburst_017\nbaseline", "run_v36_bistable/step2_noburst_none", COLORS["baseline"]),
        ("ghost_reject\nfail-fast", "run_v36_bistable/step3_ghost_congestion_rampmeter", "#B45309"),
        ("ghost_delayq\n60s+both flags", "run_v36_supplement/ghost_rampmeter_delayq", COLORS["orig"]),
        ("v2_ghost_single\nno flags", "run_v36_finale/v2_ghost_single", COLORS["v2"]),
        ("v2_ghost_delayq\nboth flags", "run_v36_supplement/ghost_v2_delayq_cmp", COLORS["sybil"]),
    ]
    gx = np.arange(len(gpu_specs))
    ax_gpu.axhline(nb017_modal, color=COLORS["baseline"], linestyle="--", linewidth=1.15, zorder=1, label=f"noburst_017 = ${nb017_modal:.5f} (1.00×)")
    ax_gpu.grid(True, axis="y", zorder=0)
    ax_gpu.spines["top"].set_visible(False)
    ax_gpu.spines["right"].set_visible(False)

    for i, (_, rel, col) in enumerate(gpu_specs):
        s = load_json(runs_root / rel / "summary.json")
        cost = float(s["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
        ratio = cost / nb017_modal
        comp = int(s["victim"]["sessions_completed"])
        ax_gpu.bar(gx[i], cost, width=0.58, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
        ax_gpu.text(gx[i], cost + 0.00024, f"${cost:.5f}\n({ratio:.2f}×)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=COLORS["ink"])
        ax_gpu.text(gx[i], cost / 2.0, f"{comp}\ndone", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight="bold")

    ax_gpu.set_ylim(0, 0.0114)
    ax_gpu.set_xticks(gx)
    ax_gpu.set_xticklabels([g[0] for g in gpu_specs], fontsize=8.1)
    ax_gpu.set_ylabel("Modal A100-40GB Cost ($ / completed session)")
    ax_gpu.text(
        0.985,
        0.955,
        f"Modal $2.19/h | Lambda $1.99/h (same ratio)\nBaseline: ${nb017_modal:.5f} / ${nb017_lambda:.5f} per session\nLedger 2 GPU compute only (not API bill)",
        transform=ax_gpu.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )
    ax_gpu.legend(loc="upper left", fontsize=7.2)
    ax_gpu.set_title("(3) Real Modal A100-40GB GPU Cost / Completed Session (λ=0.17)", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    # Panel 4: Admission wait timeline
    dq_t0 = sorted(
        (
            float(r["t_start_s"]) - (float(r["admission_wait_s"]) if str(r["status"]) == "ok" else 0.0),
            float(r["admission_wait_s"]),
            str(r["status"]),
        )
        for r in dq_reqs
        if r.get("role") == "victim" and int(r.get("turn_idx") or 0) == 0
    )
    v2_t0 = sorted(
        (
            float(r["t_start_s"]) - (float(r["admission_wait_s"]) if str(r["status"]) == "ok" else 0.0),
            float(r["admission_wait_s"]),
            str(r["status"]),
        )
        for r in v2c_reqs
        if r.get("role") == "victim" and int(r.get("turn_idx") or 0) == 0
    )
    dq_all_t = np.array([x[0] for x in dq_t0])
    dq_all_w = np.array([x[1] for x in dq_t0])
    dq_ok = [(t, w) for t, w, st in dq_t0 if st == "ok"]
    dq_rj = [(t, w) for t, w, st in dq_t0 if st != "ok"]
    v2_ok = [(t, w) for t, w, st in v2_t0 if st == "ok"]
    v2_rj = [(t, w) for t, w, st in v2_t0 if st != "ok"]

    ax_tl.axvspan(90, 110, color=COLORS["band"], alpha=0.33, zorder=0, label="Attack window (90–110s)")
    ax_tl.axhline(5.0, color="#2563EB", linestyle="--", linewidth=1.0, zorder=1, label="5s SLO threshold")
    ax_tl.axhline(60.0, color="#991B1B", linestyle=":", linewidth=1.1, zorder=1, label="60s timeout line")
    ax_tl.grid(True, axis="y", zorder=0)
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)

    ax_tl.plot(dq_all_t, dq_all_w, color="#F59E0B", linewidth=1.0, alpha=0.55, zorder=2)
    ax_tl.scatter([x[0] for x in dq_ok], [x[1] for x in dq_ok], color=COLORS["orig"], s=28, zorder=4, edgecolor="#FFFFFF", linewidth=0.4, label=f"Delay-Queue admitted (n={len(dq_ok)})")
    ax_tl.scatter([x[0] for x in dq_rj], [x[1] for x in dq_rj], color=COLORS["burst3s"], marker="x", s=40, linewidths=1.4, zorder=5, label=f"Delay-Queue timeout (n={len(dq_rj)})")
    ax_tl.scatter([x[0] for x in v2_ok], [x[1] for x in v2_ok], color=COLORS["v2"], marker="s", s=16, alpha=0.85, zorder=3, label=f"v2 admitted (n={len(v2_ok)}, all 0.0s)")
    ax_tl.scatter([x[0] for x in v2_rj], [x[1] for x in v2_rj], facecolor="#FFFFFF", edgecolor="#065F46", marker="D", s=24, linewidths=1.0, zorder=4, label=f"v2 fast-rej (n={len(v2_rj)}, wait=0.0s)")

    ax_tl.text(
        11,
        75.5,
        "All 55 recorded post-attack (t>=90s) sessions breached 5s SLO\n"
        "(min 26.1s, median 60.0s); 9 more (t=420–476s) remained\n"
        "queued at t=480s cutoff and are omitted above",
        fontsize=6.65,
        va="top",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.75},
    )
    ax_tl.set_xlim(0, 485)
    ax_tl.set_ylim(-4, 80)
    ax_tl.set_xlabel("Turn-0 Arrival Time (s)")
    ax_tl.set_ylabel("Admission Wait (s)")
    ax_tl.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), ncol=2, fontsize=6.45)
    ax_tl.set_title("(4) Victim Admission Wait Timeline: Delay-Queue vs. v2 (both flags on)", fontsize=10.6, fontweight="bold", loc="left", pad=10)

    fig.suptitle(
        "vLLM 0.36.0 Native Flags Ablation & RampMeter FIFO Delay-Queue (run_v36_supplement)",
        fontsize=13.7,
        fontweight="bold",
        y=0.966,
    )
    fig.text(
        0.5,
        0.015,
        "Data: single A100-SXM4-40GB + vLLM 0.36.0 (seed=42, 100k KV). Panel (1): mqr16 & both-flags runs had 1 / 2 in-band HTTP 200 SSE QueueOverflowErrors (no usage); see README & report.",
        ha="center",
        fontsize=8.0,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.058, right=0.946, top=0.885, bottom=0.082)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    setup_en_style()
    repo_root = Path(__file__).resolve().parents[1]
    runs_root = repo_root / "runs" / "all_v36"
    out_dir = repo_root / "docs" / "report_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    f4 = out_dir / "fig4_control_plane_v1_v2_and_dp_pulse_en.png"
    f6 = out_dir / "fig6_native_flags_and_delay_queue_en.png"
    build_fig4_en(runs_root, f4)
    build_fig6_en(runs_root, f6)
    print(f"[OK] {f4} | {f6}")


if __name__ == "__main__":
    main()
