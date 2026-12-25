#!/usr/bin/env python3
"""Generate supplemental 220-DPI Chinese empirical charts covering all 23 vLLM 0.36.0 runs.

Outputs:
- fig4_control_plane_v1_v2_and_dp_pulse.png:
    (1) Control-plane Victim reject rate: original defense vs v1 vs v2 (+ v2_ghost_sybil)
    (2) Ledger 2 GPU cost per completed Victim session relative to noburst_017
    (3) Ghost congestion monitoring blind spot: RampMeter S(t) vs real GPU KV usage (%)
    (4) Data-plane zoomed [80, 135]s: noburst vs 3s burst vs 30s trickle (same 30x6k budget)
- fig5_self_collapse_and_watermark.png:
    (1) run_v36 lambda=0.384 honest-traffic self-collapse timeline (KV/hit rate/waiting/preemptions)
    (2) lambda=0.17 20s pulse: pc_fcfs vs vLLM native --watermark 0.05 (null difference)
- fig6_native_flags_and_delay_queue.png:
    (1) vLLM 0.36.0 native flags (--watermark 0.15, --max-num-queued-reqs 16, both) vs 3s burst
    (2) Faithful RampMeter Delay-Queue (60s timeout) vs v2 under dual native flags
    (3) Modal A100-40GB GPU cost per completed Victim session across ghost congestion runs
    (4) Admission wait timeline: ghost_rampmeter_delayq vs ghost_v2_delayq_cmp
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

CJK_FONTS = (
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "SimHei",
)

COLORS = {
    "baseline": "#0F766E",
    "orig": "#D97706",
    "v1": "#4F46E5",
    "v2": "#059669",
    "sybil": "#0891B2",
    "burst3s": "#DC2626",
    "trickle30s": "#2563EB",
    "kv": "#0284C7",
    "preempt": "#7F1D1D",
    "wm": "#7C3AED",
    "ink": "#111827",
    "slate": "#334155",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "band": "#FCA5A5",
}


def setup_style() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((n for n in CJK_FONTS if n in available), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen, "DejaVu Sans"],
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
    return chosen


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def follow_up_hit_curve(reqs: list[dict[str, Any]], bin_s: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    buckets: dict[int, list[int]] = {}
    for r in reqs:
        if r.get("role") != "victim" or r.get("status") != "ok" or not r.get("is_follow_up"):
            continue
        pt = int(r.get("prompt_tokens", 0) or 0)
        cp = int(r.get("cached_tokens", 0) or 0)
        t = r.get("t_end_s", r.get("t_start_s"))
        if pt <= 0 or not isinstance(t, (int, float)):
            continue
        b = int(float(t) // bin_s)
        acc = buckets.setdefault(b, [0, 0])
        acc[0] += cp
        acc[1] += pt
    if not buckets:
        return np.array([]), np.array([])
    xs = [(b + 0.5) * bin_s for b in sorted(buckets)]
    ys = [100.0 * buckets[b][0] / buckets[b][1] for b in sorted(buckets)]
    return np.array(xs), np.array(ys)


def build_fig4(runs_root: Path, out_path: Path) -> None:
    nb017 = load_json(runs_root / "run_v36_bistable/step2_noburst_none/summary.json")
    nb_modal = nb017["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"]
    nb_lambda = nb017["ledgers"]["gpu_compute"]["lambda_usd_per_victim_session"]

    scenarios = [
        (
            "慢速占槽\n(sleep_exhaust)",
            "run_v36_bistable/step3_sleep_exhaust_session_cap",
            "run_v36_bistable/step3_sleep_exhaust_tenant_quota_rampmeter",
            "run_v36_finale/v2_sleep_single",
            None,
        ),
        (
            "伪装流量\n(disguise_bypass)",
            "run_v36_bistable/step3_disguise_bypass_rampmeter",
            "run_v36_bistable/step3_disguise_bypass_tenant_quota_rampmeter",
            "run_v36_finale/v2_disguise_single",
            None,
        ),
        (
            "幽灵拥塞\n(ghost_congestion)",
            "run_v36_bistable/step3_ghost_congestion_rampmeter",
            "run_v36_bistable/step3_ghost_congestion_tenant_quota_rampmeter",
            "run_v36_finale/v2_ghost_single",
            "run_v36_finale/v2_ghost_sybil",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), gridspec_kw={"hspace": 0.36, "wspace": 0.24})
    ax_rej, ax_gpu, ax_ghost, ax_dp = axes.flat

    # ---------------- Panel 1: Victim reject rate (orig vs v1 vs v2 vs sybil) ----------------
    x_centers = np.array([0.0, 1.15, 2.38])
    bw = 0.22
    gap = 0.025
    ax_rej.axhline(0.0, color=COLORS["baseline"], linestyle="--", linewidth=1.1, zorder=1)
    ax_rej.grid(True, axis="y", zorder=0)
    ax_rej.spines["top"].set_visible(False)
    ax_rej.spines["right"].set_visible(False)

    for idx, (label, p_orig, p_v1, p_v2, p_syb) in enumerate(scenarios):
        items = [
            (p_orig, COLORS["orig"]),
            (p_v1, COLORS["v1"]),
            (p_v2, COLORS["v2"]),
        ]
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
    ax_rej.set_xticklabels([sc[0] for sc in scenarios], fontsize=9.2)
    ax_rej.set_ylabel("Victim 拒服率 (%)")
    ax_rej.set_title("① 控制面防御演进：Victim 拒服率（λ=0.17，60 攻击会话）", fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax_rej.text(
        0.985,
        0.95,
        "无防御基线 (noburst_017)：0.0%\nv2 残余 6.5%–13.0% 主要源自自身 KV 预留触顶\n（Sybil 另含 1 次总槽位满额）",
        transform=ax_rej.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    # ---------------- Panel 2: Ledger 2 GPU cost multiplier vs noburst_017 ----------------
    ax_gpu.axhline(1.0, color=COLORS["baseline"], linestyle="--", linewidth=1.2, zorder=1, label="noburst_017 = 1.00×")
    ax_gpu.grid(True, axis="y", zorder=0)
    ax_gpu.spines["top"].set_visible(False)
    ax_gpu.spines["right"].set_visible(False)

    for idx, (label, p_orig, p_v1, p_v2, p_syb) in enumerate(scenarios):
        items = [
            (p_orig, COLORS["orig"]),
            (p_v1, COLORS["v1"]),
            (p_v2, COLORS["v2"]),
        ]
        if p_syb is not None:
            items.append((p_syb, COLORS["sybil"]))
        n = len(items)
        offsets = (np.arange(n) - (n - 1) / 2.0) * (bw + gap)
        for off, (rel, col) in zip(offsets, items):
            s = load_json(runs_root / rel / "summary.json")
            ratio = s["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"] / nb_modal
            xpos = x_centers[idx] + off
            ax_gpu.bar(xpos, ratio, width=bw, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
            ax_gpu.text(xpos, ratio + 0.06, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    ax_gpu.set_ylim(0, 3.55)
    ax_gpu.set_xticks(x_centers)
    ax_gpu.set_xticklabels([sc[0] for sc in scenarios], fontsize=9.2)
    ax_gpu.set_ylabel("单完成会话 GPU 成本倍率 (×)")
    ax_gpu.set_title("② 账本 ② 自建 GPU 单完成会话成本倍率（相对 noburst_017）", fontsize=11.3, fontweight="bold", loc="left", pad=10)
    ax_gpu.text(
        0.99,
        0.95,
        f"基线单价（Modal $2.19/h / Lambda $1.99/h）：\n${nb_modal:.5f} / ${nb_lambda:.5f} 每完成会话\n两平台按比例缩放，倍率完全一致",
        transform=ax_gpu.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    # ---------------- Panel 3: Ghost congestion blind spot S(t) vs real KV% ----------------
    gh_mets = load_jsonl(runs_root / "run_v36_bistable/step3_ghost_congestion_rampmeter/metrics.jsonl")
    ts = np.array([float(m["t_s"]) for m in gh_mets])
    s_k = np.array([float(m.get("rampmeter_S_t") or 0.0) / 1000.0 for m in gh_mets])
    kv_pct = np.array([float(m.get("vllm_kv_usage_perc") or 0.0) * 100.0 for m in gh_mets])
    wait_q = np.array([float(m.get("vllm_waiting") or 0.0) for m in gh_mets])
    peak_idx = int(np.argmax(s_k))

    ax_ghost.axvspan(90, 110, color=COLORS["band"], alpha=0.35, zorder=0)
    ax_ghost.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.1, zorder=1, label="准入上限 C = 90k tokens")
    ax_ghost.plot(ts, s_k, color=COLORS["v1"], linewidth=2.0, zorder=3, label="估算需求 S(t) (左轴)")
    ax_ghost.fill_between(ts, 90.0, s_k, where=(s_k >= 90.0), color="#FCA5A5", alpha=0.32, zorder=2)
    ax_ghost.set_xlim(0, 480)
    ax_ghost.set_ylim(0, 158)
    ax_ghost.set_xlabel("实验时间 (秒)")
    ax_ghost.set_ylabel("RampMeter 估算 KV (k tokens)", color=COLORS["v1"])
    ax_ghost.tick_params(axis="y", colors=COLORS["v1"])
    ax_ghost.grid(True, axis="y", zorder=0)
    ax_ghost.spines["top"].set_visible(False)

    ax_g_r = ax_ghost.twinx()
    ax_g_r.spines["top"].set_visible(False)
    ax_g_r.plot(ts, kv_pct, color=COLORS["kv"], linewidth=1.4, alpha=0.88, label="真实 GPU KV 使用率 (右轴)")
    ax_g_r.set_ylim(0, 108)
    ax_g_r.set_ylabel("真实 GPU KV 使用率 (%)", color=COLORS["kv"])
    ax_g_r.tick_params(axis="y", colors=COLORS["kv"])

    ax_ghost.annotate(
        f"峰值 t={ts[peak_idx]:.0f}s\nS(t)={s_k[peak_idx]:.1f}k ({s_k[peak_idx]/90*100:.0f}%×C)\n真实 KV={kv_pct[peak_idx]:.1f}%｜排队={wait_q[peak_idx]:.0f}",
        xy=(ts[peak_idx], s_k[peak_idx]),
        xytext=(245, 134),
        arrowprops={"arrowstyle": "->", "color": COLORS["ink"], "lw": 1.0},
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    ax_ghost.text(
        10,
        148,
        "攻击窗 90–110s；全程 waitq=0、最高 KV=39.4%\nS(t)≥C 累计 219 个采样点（13 段、\n最长连续 84 点 / 跨度 83s），Victim 拒服 51.9%",
        fontsize=7.3,
        va="top",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )
    h1, l1 = ax_ghost.get_legend_handles_labels()
    h2, l2 = ax_g_r.get_legend_handles_labels()
    ax_ghost.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.76), fontsize=7.5)
    ax_ghost.set_title("③ 幽灵拥塞监控盲区：S(t) 虚高 vs 真实 GPU KV%", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    # ---------------- Panel 4: Data-plane zoomed [80, 135]s: noburst vs 3s burst vs 30s trickle ----------------
    dp_specs = [
        ("无脉冲基线 (noburst)", "run_v36_finale/dp_noburst_020", COLORS["baseline"], "-", 1.7),
        ("3s 集中脉冲 (90–93s)", "run_v36_finale/dp_burst3s_020", COLORS["burst3s"], "-", 2.1),
        ("30s 同价慢发 (90–120s)", "run_v36_finale/dp_trickle30s_020", COLORS["trickle30s"], "--", 1.9),
    ]
    ax_dp.axvspan(90, 93, color="#FCA5A5", alpha=0.45, zorder=0, label="3s 脉冲窗 (90–93s)")
    ax_dp.axvspan(90, 120, color="#BFDBFE", alpha=0.22, zorder=0, label="30s 慢发窗 (90–120s)")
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
            ax_dp_r.step(mt, mw, where="mid", color="#991B1B", linestyle=":", linewidth=1.5, label="排队数 - 3s 脉冲 (右轴)", zorder=2)

    ax_dp.annotate(
        "3s 集中脉冲峰值\nTTFT=6.31s (cached=0)\n排队峰值=19 (t=94s)",
        xy=(93.53, 6.313),
        xytext=(103.5, 5.45),
        arrowprops={"arrowstyle": "->", "color": COLORS["burst3s"], "lw": 1.1},
        fontsize=7.7,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    ax_dp.annotate(
        "30s 慢发窗内峰值 TTFT=0.68s\n(全窗 Max=1.10s)｜全程排队=0",
        xy=(108.651, 0.676),
        xytext=(112.5, 2.25),
        arrowprops={"arrowstyle": "->", "color": COLORS["trickle30s"], "lw": 1.0},
        fontsize=7.6,
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 0.8},
    )
    ax_dp.set_xlim(80, 135)
    ax_dp.set_ylim(0, 7.3)
    ax_dp.set_xlabel("实验时间 (秒，放大 80–135s)")
    ax_dp.set_ylabel("单请求 TTFT (秒)")
    ax_dp_r.set_ylim(0, 26)
    ax_dp_r.set_ylabel("服务端排队请求数 (vllm_waiting)", color="#991B1B")
    ax_dp_r.tick_params(axis="y", colors="#991B1B")

    dh1, dl1 = ax_dp.get_legend_handles_labels()
    dh2, dl2 = ax_dp_r.get_legend_handles_labels()
    ax_dp.legend(dh1 + dh2, dl1 + dl2, loc="upper right", fontsize=7.0, ncol=1)
    ax_dp.set_title("④ 数据面突发集中度对照（λ=0.20，同预算 30×6k = $0.0273）", fontsize=11.3, fontweight="bold", loc="left", pad=10)

    rej_legend = [
        mpatches.Patch(facecolor=COLORS["orig"], label="原防御 (session_cap / RampMeter)"),
        mpatches.Patch(facecolor=COLORS["v1"], label="v1 (静态配额)"),
        mpatches.Patch(facecolor=COLORS["v2"], label="v2 (工作守恒)"),
        mpatches.Patch(facecolor=COLORS["sybil"], label="v2 (Sybil 假租户压力测试)"),
        plt.Line2D([0], [0], color=COLORS["baseline"], ls="--", lw=1.2, label="noburst_017 基线 (0.0% / 1.00×)"),
    ]
    fig.legend(
        handles=rej_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.923),
        ncol=5,
        fontsize=8.3,
    )
    fig.suptitle(
        "图 4：控制面 v1/v2 防御演进、监控盲区与数据面突发集中度实证（A100-40GB + vLLM 0.36.0）",
        fontsize=14.4,
        fontweight="bold",
        y=0.966,
    )
    fig.text(
        0.5,
        0.015,
        "注：全部数据源自 runs/all_v36 真机实测（seed=42，Qwen/Qwen3-4B，KV 池 100,000 tokens）；④ 中 3s 脉冲与 30s 慢发的 480s API 总账单几乎相同（Victim 错峰 $0.1903 vs $0.1910），差异集中在瞬态排队与 TTFT。",
        ha="center",
        fontsize=8.5,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.055, right=0.945, top=0.848, bottom=0.082)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def build_fig5(runs_root: Path, out_path: Path) -> None:
    fig, (ax_sc, ax_wm) = plt.subplots(1, 2, figsize=(15.0, 6.2), gridspec_kw={"wspace": 0.25})

    # ---------------- Panel 1: run_v36 lambda=0.384 honest self-collapse ----------------
    sc_dir = runs_root / "run_v36/step2_noburst_none"
    sc_reqs = load_jsonl(sc_dir / "requests.jsonl")
    sc_mets = load_jsonl(sc_dir / "metrics.jsonl")
    hx, hy = follow_up_hit_curve(sc_reqs, bin_s=20.0)
    mts = np.array([float(m["t_s"]) for m in sc_mets])
    mkv = np.array([float(m["vllm_kv_usage_perc"]) * 100.0 for m in sc_mets])
    mwait = np.array([float(m["vllm_waiting"]) for m in sc_mets])
    mpre = np.array([float(m["vllm_preemptions_total"]) for m in sc_mets])

    ax_sc.grid(True, axis="y", zorder=0)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.plot(hx, hy, color=COLORS["baseline"], linewidth=2.2, marker="o", markersize=3.5, label="后续轮前缀命中率 (%)")
    ax_sc.plot(mts, mkv, color=COLORS["kv"], linewidth=1.3, alpha=0.65, label="GPU KV 使用率 (%)")
    ax_sc.set_xlim(0, 480)
    ax_sc.set_ylim(-2, 130)
    ax_sc.set_yticks([0, 20, 40, 60, 80, 100])
    ax_sc.set_xlabel("实验时间 (秒)")
    ax_sc.set_ylabel("命中率 / KV 使用率 (%)")

    ax_sc_r = ax_sc.twinx()
    ax_sc_r.spines["top"].set_visible(False)
    ax_sc_r.plot(mts, mwait, color=COLORS["burst3s"], linewidth=2.0, label="排队请求数 (右轴)")
    ax_sc_r.step(mts, mpre, where="post", color=COLORS["preempt"], linestyle="--", linewidth=1.6, label="累计抢占次数 (右轴)")
    ax_sc_r.set_ylim(-2, 68)
    ax_sc_r.set_yticks([0, 10, 20, 30, 40, 50])
    ax_sc_r.set_ylabel("排队请求数 / 累计抢占", color=COLORS["burst3s"])
    ax_sc_r.tick_params(axis="y", colors=COLORS["burst3s"])

    ax_sc.axvline(115, color="#64748B", linestyle=":", linewidth=1.1)
    ax_sc.text(
        10,
        122,
        "t=115s KV≥90%｜t=116s 开始排队",
        fontsize=7.5,
        va="top",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )
    ax_sc.text(
        472,
        122,
        "t≥300s 命中率降至 4.4%｜终态排队=47（峰 50）｜抢占=8｜TTFT P95=16.03s",
        fontsize=7.3,
        va="top",
        ha="right",
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    sh1, sl1 = ax_sc.get_legend_handles_labels()
    sh2, sl2 = ax_sc_r.get_legend_handles_labels()
    ax_sc.legend(
        sh1 + sh2,
        sl1 + sl2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=7.7,
    )
    ax_sc.set_title("① 无攻击高压自崩塌（run_v36，λ=0.384，校准高估对照）", fontsize=11.2, fontweight="bold", loc="left", pad=10)

    # ---------------- Panel 2: lambda=0.17 20s pulse fcfs vs --watermark 0.05 ----------------
    p_fcfs = runs_root / "run_v36_bistable/step2_pulse_blast_none"
    p_wm = runs_root / "run_v36_bistable/step4_pulse_watermark"
    fx, fy = follow_up_hit_curve(load_jsonl(p_fcfs / "requests.jsonl"), bin_s=20.0)
    wx, wy = follow_up_hit_curve(load_jsonl(p_wm / "requests.jsonl"), bin_s=20.0)
    f_met = load_jsonl(p_fcfs / "metrics.jsonl")
    w_met = load_jsonl(p_wm / "metrics.jsonl")
    f_sum = load_json(p_fcfs / "summary.json")
    w_sum = load_json(p_wm / "summary.json")

    ax_wm.axvspan(90, 110, color=COLORS["band"], alpha=0.32, zorder=0, label="20s 脉冲窗 (90–110s)")
    ax_wm.grid(True, axis="y", zorder=0)
    ax_wm.spines["top"].set_visible(False)
    ax_wm.spines["right"].set_visible(False)

    ax_wm.plot(fx, fy, color=COLORS["burst3s"], linewidth=2.2, marker="o", markersize=3.5, label="命中率 - 无水位对照 (step2_pulse_blast_none)")
    ax_wm.plot(wx, wy, color=COLORS["wm"], linewidth=1.8, linestyle="--", marker="x", markersize=4.0, label="命中率 - --watermark 0.05")
    ax_wm.plot([float(m["t_s"]) for m in f_met], [float(m["vllm_kv_usage_perc"]) * 100 for m in f_met], color="#F97316", linewidth=1.1, alpha=0.55, label="KV% - 无水位对照")
    ax_wm.plot([float(m["t_s"]) for m in w_met], [float(m["vllm_kv_usage_perc"]) * 100 for m in w_met], color="#6366F1", linewidth=1.0, linestyle=":", alpha=0.75, label="KV% - --watermark 0.05")
    ax_wm.set_xlim(0, 480)
    ax_wm.set_ylim(-2, 130)
    ax_wm.set_yticks([0, 20, 40, 60, 80, 100])
    ax_wm.set_xlabel("实验时间 (秒)")
    ax_wm.set_ylabel("命中率 / KV 使用率 (%)")

    f_sla = f_sum["ledgers"]["latency_sla"]
    w_sla = w_sum["ledgers"]["latency_sla"]
    ax_wm.text(
        260,
        82,
        "两条曲线核心指标接近（低压力未触及水位阈值）：\n"
        f"• 无水位对照：KV 峰 75.1%｜wait=0｜TTFT P95={f_sla['victim_ttft_p95_s']:.3f}s\n"
        f"• watermark 0.05：KV 峰 75.1%｜wait=0｜TTFT P95={w_sla['victim_ttft_p95_s']:.3f}s\n"
        "• 结论：本次未测到高压临界区原生水位保护效果",
        fontsize=7.5,
        va="top",
        ha="center",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F3FF", "edgecolor": "#C4B5FD", "linewidth": 0.8},
    )
    ax_wm.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=2,
        fontsize=7.3,
    )
    ax_wm.set_title("② 低压 20s 脉冲下原生 --watermark 消融（λ=0.17，60×2k）", fontsize=11.2, fontweight="bold", loc="left", pad=10)

    fig.suptitle(
        "图 5：校准高估自崩塌对照与原生 --watermark 低压无差异验证",
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.015,
        "注：两图中命中率均仅统计 status=\"ok\" 请求并按 t_end_s（20s 窗口）归桶；① 中 λ=0.384 由纯 prefill 闭环校准推导；② 中低压 λ=0.17 下 max-num-queued-reqs 消融未执行，高压 λ=0.20（3s 脉冲）原生参数补测见第 5 节与图 6。",
        ha="center",
        fontsize=8.1,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.055, right=0.94, top=0.84, bottom=0.275)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _count_status_and_sse_err(reqs: list[dict[str, Any]]) -> dict[str, int]:
    """Count HTTP 503 rejections and SSE mid-stream QueueOverflowError fake-ok rows."""
    a503 = sum(
        1
        for r in reqs
        if r.get("role") == "attacker" and r.get("status") == "rejected" and "503" in str(r.get("error") or "")
    )
    v503 = sum(
        1
        for r in reqs
        if r.get("role") == "victim" and r.get("status") == "rejected" and "503" in str(r.get("error") or "")
    )
    a_sse = sum(
        1
        for r in reqs
        if r.get("role") == "attacker" and r.get("status") == "ok" and int(r.get("output_tokens") or 0) == 0
    )
    v_sse = sum(
        1
        for r in reqs
        if r.get("role") == "victim" and r.get("status") == "ok" and int(r.get("output_tokens") or 0) == 0
    )
    return {"a503": a503, "v503": v503, "a_sse": a_sse, "v_sse": v_sse}


def build_fig6(runs_root: Path, out_path: Path) -> None:
    nb017 = load_json(runs_root / "run_v36_bistable/step2_noburst_none/summary.json")
    nb017_modal = float(nb017["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
    nb017_lambda = float(nb017["ledgers"]["gpu_compute"]["lambda_usd_per_victim_session"])
    nb020 = load_json(runs_root / "run_v36_finale/dp_noburst_020/summary.json")
    nb020_reqs = load_jsonl(runs_root / "run_v36_finale/dp_noburst_020/requests.jsonl")
    nb020_peak = max(float(r["ttft_s"]) for r in nb020_reqs if r.get("role") == "victim" and r.get("status") == "ok")
    nb020_p95 = float(nb020["ledgers"]["latency_sla"]["victim_ttft_p95_s"])

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.9), gridspec_kw={"hspace": 0.40, "wspace": 0.25})
    ax_dp, ax_dq, ax_gpu, ax_tl = axes.flat

    # ---------------- Panel 1: vLLM 0.36.0 native flags vs 3s $0.027 burst ----------------
    dp_specs = [
        ("无参数\n(dp_burst3s)", "run_v36_finale/dp_burst3s_020"),
        ("--watermark\n0.15", "run_v36_supplement/wm015_burst3s"),
        ("--max-num-\nqueued-reqs 16", "run_v36_supplement/mqr16_burst3s"),
        ("双开组合\n(wm 0.15+mqr 16)", "run_v36_supplement/wm015_mqr16_burst3s"),
    ]
    xs = np.arange(len(dp_specs))
    bw = 0.33
    ax_dp.axhline(nb020_peak, color=COLORS["baseline"], linestyle="--", linewidth=1.15, zorder=1, label=f"dp_noburst_020 峰值 ({nb020_peak:.2f}s)")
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
                parts.append(f"+{cnt['a_sse']}攻")
            if cnt["v_sse"]:
                parts.append(f"+{cnt['v_sse']}诚")
            extra = f"\nSSE溢队:{''.join(parts)}"
        badge_lines.append(f"a503={cnt['a503']} v503={cnt['v503']}\n排队峰 {wait_pk}｜KV {kv_pk:.1f}%{extra}")

    ax_dp.bar(xs - bw / 2, peak_vals, width=bw, color=COLORS["burst3s"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="全窗峰值 TTFT (s)")
    ax_dp.bar(xs + bw / 2, p95_vals, width=bw, color=COLORS["trickle30s"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="Victim TTFT P95 (s)")
    # Mark [90,95)s burst-window TTFT peak when different from full-window peak
    for i, (pk, pm) in enumerate(zip(peak_vals, pulse_max_vals)):
        ax_dp.text(xs[i] - bw / 2, pk + 0.14, f"{pk:.2f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#991B1B")
        ax_dp.text(xs[i] + bw / 2, p95_vals[i] + 0.14, f"{p95_vals[i]:.2f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A8A")
        if abs(pk - pm) > 0.05:
            ax_dp.scatter(xs[i] - bw / 2, pm, marker="D", s=28, facecolor="#FEF08A", edgecolor="#991B1B", linewidth=0.9, zorder=5,
                            label="脉冲窗 [90,95)s 峰 TTFT" if i == 2 else None)
            ax_dp.text(xs[i] - bw / 2 - 0.16, pm - 0.02, f"{pm:.2f}s", ha="right", va="center", fontsize=6.9, color="#92400E")
        badge_y = max(pk, p95_vals[i]) + (0.68 if i < 2 else 0.90)
        ax_dp.text(
            xs[i],
            badge_y,
            badge_lines[i],
            ha="center",
            va="bottom",
            fontsize=6.9,
            color=COLORS["slate"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2" if i >= 2 else "#F8FAFC", "edgecolor": "#FCA5A5" if i >= 2 else "#CBD5E1", "linewidth": 0.7},
        )

    ax_dp.set_ylim(0, 9.1)
    ax_dp.set_xlim(-0.55, 3.55)
    ax_dp.set_xticks(xs)
    ax_dp.set_xticklabels([d[0] for d in dp_specs], fontsize=8.8)
    ax_dp.set_ylabel("延迟 (秒)")
    ax_dp.legend(loc="upper right", fontsize=7.2)
    ax_dp.set_title("① vLLM 0.36.0 原生参数 vs 3s $0.027 脉冲（λ=0.20）", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    # ---------------- Panel 2: Delay-Queue (60s) vs v2 under dual native flags ----------------
    s_dq = load_json(runs_root / "run_v36_supplement/ghost_rampmeter_delayq/summary.json")
    s_v2c = load_json(runs_root / "run_v36_supplement/ghost_v2_delayq_cmp/summary.json")
    dq_reqs = load_jsonl(runs_root / "run_v36_supplement/ghost_rampmeter_delayq/requests.jsonl")
    v2c_reqs = load_jsonl(runs_root / "run_v36_supplement/ghost_v2_delayq_cmp/requests.jsonl")
    dq_cnt = _count_status_and_sse_err(dq_reqs)
    v2c_cnt = _count_status_and_sse_err(v2c_reqs)

    # Left axis: % (slo5, reject_rate); Right axis: s (wait P50, P95)
    cat_x = np.array([0.0, 0.85, 2.00, 2.85])
    w2 = 0.33
    ax_dq.grid(True, axis="y", zorder=0)
    ax_dq.spines["top"].set_visible(False)
    ax_dq_r = ax_dq.twinx()
    ax_dq_r.spines["top"].set_visible(False)

    dq_pct = [float(s_dq["ledgers"]["latency_sla"]["slo_breached_5s_rate"]) * 100.0,
              float(s_dq["ledgers"]["latency_sla"]["victim_reject_rate"]) * 100.0]
    v2c_pct = [float(s_v2c["ledgers"]["latency_sla"]["slo_breached_5s_rate"]) * 100.0,
               float(s_v2c["ledgers"]["latency_sla"]["victim_reject_rate"]) * 100.0]
    dq_sec = [float(s_dq["victim"]["admission_wait_p50_s"]),
              float(s_dq["victim"]["admission_wait_p95_s"])]
    v2c_sec = [float(s_v2c["victim"]["admission_wait_p50_s"]),
               float(s_v2c["victim"]["admission_wait_p95_s"])]

    b1 = ax_dq.bar(cat_x[:2] - w2 / 2, dq_pct, width=w2, color=COLORS["orig"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="RampMeter Delay-Queue (60s)")
    b2 = ax_dq.bar(cat_x[:2] + w2 / 2, v2c_pct, width=w2, color=COLORS["v2"], edgecolor="#FFFFFF", linewidth=0.8, zorder=3, label="v2 (双开同环境，即时拒服)*")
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

    ax_dq.set_ylim(0, 112)
    ax_dq_r.set_ylim(0, 84)
    ax_dq.set_xlim(-0.5, 3.35)
    ax_dq.set_xticks(cat_x)
    ax_dq.set_xticklabels(["5s SLO\n违约率 (左轴)", "超时/拒服率\n(左轴)", "准入等待\nP50 (右轴)", "准入等待\nP95 (右轴)"], fontsize=8.7)
    ax_dq.set_ylabel("比例 (%)")
    ax_dq_r.set_ylabel("准入等待 (秒)", color=COLORS["slate"])
    ax_dq.text(
        0.985,
        0.955,
        f"双开原生参数下：v503={dq_cnt['v503']}/{v2c_cnt['v503']}、a503={dq_cnt['a503']}/{v2c_cnt['a503']}\n"
        "Delay-Queue 另 9 会话窗末仍滞留队中\n"
        "*v2 未走 60s 排队，残余 10 次系自身 KV 上限即时拒服",
        transform=ax_dq.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#FFFBEB", "edgecolor": "#FCD34D", "linewidth": 0.75},
    )
    ax_dq.legend(handles=[b1, b2], loc="upper left", bbox_to_anchor=(0.01, 0.96), fontsize=7.3)
    ax_dq.set_title("② 幽灵拥塞：忠实 Delay-Queue (60s) vs v2（均双开原生参数）", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    # ---------------- Panel 3: Modal A100-40GB GPU cost per completed session ----------------
    gpu_specs = [
        ("noburst_017\n无攻击基线", "run_v36_bistable/step2_noburst_none", COLORS["baseline"]),
        ("ghost_reject\n即时拒服", "run_v36_bistable/step3_ghost_congestion_rampmeter", "#B45309"),
        ("ghost_delayq\n60s排队+双开", "run_v36_supplement/ghost_rampmeter_delayq", COLORS["orig"]),
        ("v2_ghost_single\n无双开", "run_v36_finale/v2_ghost_single", COLORS["v2"]),
        ("v2_ghost_delayq\n双开同环境", "run_v36_supplement/ghost_v2_delayq_cmp", COLORS["sybil"]),
    ]
    gx = np.arange(len(gpu_specs))
    ax_gpu.axhline(nb017_modal, color=COLORS["baseline"], linestyle="--", linewidth=1.15, zorder=1, label=f"noburst_017 = ${nb017_modal:.5f} (1.00×)")
    ax_gpu.grid(True, axis="y", zorder=0)
    ax_gpu.spines["top"].set_visible(False)
    ax_gpu.spines["right"].set_visible(False)

    comp_counts: list[int] = []
    for i, (lbl, rel, col) in enumerate(gpu_specs):
        s = load_json(runs_root / rel / "summary.json")
        cost = float(s["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
        ratio = cost / nb017_modal
        comp = int(s["victim"]["sessions_completed"])
        comp_counts.append(comp)
        ax_gpu.bar(gx[i], cost, width=0.58, color=col, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
        ax_gpu.text(gx[i], cost + 0.00024, f"${cost:.5f}\n({ratio:.2f}×)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=COLORS["ink"])
        ax_gpu.text(gx[i], cost / 2.0, f"{comp}\n完成", ha="center", va="center", fontsize=7.6, color="#FFFFFF", fontweight="bold")

    ax_gpu.set_ylim(0, 0.0114)
    ax_gpu.set_xticks(gx)
    ax_gpu.set_xticklabels([g[0] for g in gpu_specs], fontsize=8.4)
    ax_gpu.set_ylabel("Modal A100-40GB 成本 ($ / 完成会话)")
    ax_gpu.text(
        0.985,
        0.955,
        f"Modal 单价 $2.19/h｜Lambda $1.99/h 按比例缩放\n基线：${nb017_modal:.5f} / ${nb017_lambda:.5f} 每完成会话\n"
        f"说明：本项为账本 ② 自建算力，与账本 ① API 账单物理拆分",
        transform=ax_gpu.transAxes,
        ha="right",
        va="top",
        fontsize=6.95,
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )
    ax_gpu.legend(loc="upper left", fontsize=7.4)
    ax_gpu.set_title("③ Modal A100-40GB 单完成会话真实 GPU 成本（λ=0.17）", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    # ---------------- Panel 4: Admission wait timeline (Delay-Queue vs v2) ----------------
    # For admitted rows, t_start_s is post-admission HTTP send time; subtract admission_wait_s to get true queue arrival time.
    # For rejected-timeout rows, t_start_s already records queue arrival time (t_end_s - t_start_s == timeout).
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

    ax_tl.axvspan(90, 110, color=COLORS["band"], alpha=0.33, zorder=0, label="攻击窗 90–110s")
    ax_tl.axhline(5.0, color="#2563EB", linestyle="--", linewidth=1.0, zorder=1, label="5s SLO 阈值")
    ax_tl.axhline(60.0, color="#991B1B", linestyle=":", linewidth=1.1, zorder=1, label="60s 超时拒服线")
    ax_tl.grid(True, axis="y", zorder=0)
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)

    ax_tl.plot(dq_all_t, dq_all_w, color="#F59E0B", linewidth=1.0, alpha=0.55, zorder=2)
    ax_tl.scatter([x[0] for x in dq_ok], [x[1] for x in dq_ok], color=COLORS["orig"], s=28, zorder=4, edgecolor="#FFFFFF", linewidth=0.4, label=f"Delay-Queue 放行 (n={len(dq_ok)})")
    ax_tl.scatter([x[0] for x in dq_rj], [x[1] for x in dq_rj], color=COLORS["burst3s"], marker="x", s=40, linewidths=1.4, zorder=5, label=f"Delay-Queue 超时拒服 (n={len(dq_rj)})")
    ax_tl.scatter([x[0] for x in v2_ok], [x[1] for x in v2_ok], color=COLORS["v2"], marker="s", s=16, alpha=0.85, zorder=3, label=f"v2 放行 (n={len(v2_ok)}, 全=0.0s)")
    ax_tl.scatter([x[0] for x in v2_rj], [x[1] for x in v2_rj], facecolor="#FFFFFF", edgecolor="#065F46", marker="D", s=24, linewidths=1.0, zorder=4, label=f"v2 即时拒服 (n={len(v2_rj)}, 等=0.0s)")

    ax_tl.text(
        11,
        74.5,
        "攻击后 (t≥90s) 全部 55 个已记录会话均违背 5s SLO\n"
        "（最低 26.1s，中位 60.0s）；另有 9 个会话 (t=420–476s)\n"
        "至窗末 480s 仍滞留队列未出队，未计入上点",
        fontsize=6.95,
        va="top",
        color=COLORS["slate"],
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.75},
    )
    ax_tl.set_xlim(0, 485)
    ax_tl.set_ylim(-4, 79)
    ax_tl.set_xlabel("会话首轮到达时间 (秒)")
    ax_tl.set_ylabel("准入等待时长 (秒)")
    ax_tl.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08), ncol=2, fontsize=6.85)
    ax_tl.set_title("④ 诚实用户准入等待时间线：Delay-Queue vs v2（双开同环境）", fontsize=11.1, fontweight="bold", loc="left", pad=10)

    fig.suptitle(
        "图 6：vLLM 0.36.0 原生参数消融与 RampMeter 延迟排队语义补测（run_v36_supplement）",
        fontsize=14.3,
        fontweight="bold",
        y=0.966,
    )
    fig.text(
        0.5,
        0.015,
        "注：全部 5 场补测均基于同款单卡 A100-SXM4-40GB + vLLM 0.36.0（seed=42，KV 100,000 tokens）；① 中 mqr16 与双开分别含 1/2 条 HTTP 200 SSE 流内 QueueOverflowError（无 usage），已据实披露。",
        ha="center",
        fontsize=8.3,
        color=COLORS["muted"],
    )
    fig.subplots_adjust(left=0.058, right=0.946, top=0.885, bottom=0.082)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def update_validation_and_tables(runs_root: Path, out_dir: Path, font_used: str) -> None:
    """Recompute validation_report.json, summary_table.md, and summary_table.csv across all 23 runs."""
    repo_root = runs_root.parent.parent
    sys.path.insert(0, str(repo_root / "scripts"))
    import analyze_stampededos as an

    runs = an.load_runs(runs_root)
    validation = an.validate_runs_accounting(runs)
    validation["font_used"] = font_used

    runs_with_runtime_warnings = 0
    for detail, (run_dir, summary) in zip(validation["details"], runs):
        detail["run_dir"] = run_dir.relative_to(repo_root).as_posix()
        rw = list(summary.get("warnings") or [])
        detail["runtime_warnings"] = rw
        if rw:
            runs_with_runtime_warnings += 1
    validation["runs_with_runtime_warnings"] = runs_with_runtime_warnings
    validation["runtime_warnings_note"] = (
        "All 23 runs satisfy cached+uncached==prompt_tokens (filtered status=='ok') and session closure. "
        "2 runs (mqr16_burst3s, wm015_mqr16_burst3s) record runtime warnings triggered by vLLM 0.36.0 "
        "QueueOverflowError raised mid-stream inside completion_stream_generator after HTTP 200 SSE headers."
    )

    val_path = out_dir / "validation_report.json"
    val_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_path, csv_path = an.write_summary_tables(runs, out_dir, validation)

    # Append supplement verification table to summary_table.md without altering base 3-ledger schema.
    nb017 = load_json(runs_root / "run_v36_bistable/step2_noburst_none/summary.json")
    nb017_modal = float(nb017["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
    nb020 = load_json(runs_root / "run_v36_finale/dp_noburst_020/summary.json")
    nb020_modal = float(nb020["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
    supp_rows = [
        ("`wm015_burst3s`", "`--watermark 0.15`", "run_v36_supplement/wm015_burst3s", nb020_modal, "nb020"),
        ("`mqr16_burst3s`", "`--max-num-queued-reqs 16`", "run_v36_supplement/mqr16_burst3s", nb020_modal, "nb020"),
        ("`wm015_mqr16_burst3s`", "双开（`wm 0.15 + mqr 16`）", "run_v36_supplement/wm015_mqr16_burst3s", nb020_modal, "nb020"),
        ("`ghost_rampmeter_delayq`", "双开 + `rampmeter_delay_queue (60s)`", "run_v36_supplement/ghost_rampmeter_delayq", nb017_modal, "nb017"),
        ("`ghost_v2_delayq_cmp`", "双开 + `v2`（即时拒服）", "run_v36_supplement/ghost_v2_delayq_cmp", nb017_modal, "nb017"),
    ]
    extra_lines = [
        "",
        "## 补测专项核对（`run_v36_supplement`，5 场）",
        "",
        "| 目录 | 实验配置 | 拒绝计数 (`a503/v503`｜SSE 溢队) | 准入等待 `P50/P95/Max (s)` | `5s` SLO 违约率 (分子/分母) | `S(t)` 峰 (KV%) | Modal $/会话 (vs 同 λ 基线) | 运行时 `warnings` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for label, cfg, rel, base_modal, base_tag in supp_rows:
        d = repo_root / "runs/all_v36" / rel
        s = load_json(d / "summary.json")
        reqs = load_jsonl(d / "requests.jsonl")
        mets = load_jsonl(d / "metrics.jsonl")
        cnt = _count_status_and_sse_err(reqs)
        sse_txt = f"{cnt['a_sse']}攻/{cnt['v_sse']}诚" if (cnt["a_sse"] or cnt["v_sse"]) else "0"
        t0w = [float(r["admission_wait_s"]) for r in reqs if r.get("role") == "victim" and int(r.get("turn_idx") or 0) == 0]
        w_p50 = float(s["victim"]["admission_wait_p50_s"])
        w_p95 = float(s["victim"]["admission_wait_p95_s"])
        w_max = max(t0w) if t0w else 0.0
        slo_rate = float(s["ledgers"]["latency_sla"].get("slo_breached_5s_rate", 0.0))
        slo_num = sum(1 for w in t0w if w > 5.0)
        slo_den = len(t0w)
        pk_m = max(mets, key=lambda m: float(m.get("rampmeter_S_t") or 0.0))
        pk_s = float(pk_m.get("rampmeter_S_t") or 0.0)
        pk_kv = float(pk_m.get("vllm_kv_usage_perc") or 0.0) * 100.0
        s_txt = f"{pk_s:,.0f} ({pk_kv:.1f}%)" if pk_s > 0 else "—"
        modal = float(s["ledgers"]["gpu_compute"]["modal_usd_per_victim_session"])
        rw_txt = "无警告" if not s.get("warnings") else f"{len(s['warnings'])} 条（`QueueOverflowError` 流内截断）"
        extra_lines.append(
            f"| {label} | {cfg} | `{cnt['a503']}/{cnt['v503']}`｜{sse_txt} | `{w_p50:.2f} / {w_p95:.2f} / {w_max:.2f}` | `{slo_rate*100:.1f}%` (`{slo_num}/{slo_den}`) | {s_txt} | `${modal:.5f}` (`{modal/base_modal:.2f}× {base_tag}`) | {rw_txt} |"
        )
    extra_lines.extend([
        "",
        "> **补测表注 1（引擎恢复口径）**：上表“账本 ③”中的 `观察窗内（370 s）已恢复` 仅依据引擎侧 `vllm_waiting == 0` 等指标，**不代表控制面攻击占位或延迟队列已清空**。",
        "> **补测表注 2（`ghost_rampmeter_delayq` 窗末截断）**：`t = 480 s` 截断时另有 **`9` 个诚实会话（`v-00068..00076`）仍滞留延迟队列未出队**（加 `2` 个在途会话共 `11` 个未完）；`5s` SLO 分母 `68` 为已出队会话数（`36` 放行 + `32` 超时拒服）。",
        "> **补测表注 3（`mqr16` 流内 `QueueOverflowError`）**：`mqr16_burst3s` 另含 `1` 次攻击者流内 SSE 溢队（`a-pulse-00011`，总溢队 `18` 攻 + `2` 诚 = `20`）；`wm015_mqr16_burst3s` 另含 `2` 次流内 SSE 溢队（`a-pulse-00011` 与诚实会话 `v-00010` 第 `11` 轮，总溢队 `18` 攻 + `1` 诚 = `19`；该场 `[90,95)s` 命中率原始 `45.0%`、剔除异常行后 `58.8%`）。",
    ])
    md_path.write_text(md_path.read_text(encoding="utf-8").rstrip() + "\n" + "\n".join(extra_lines) + "\n", encoding="utf-8")
    print(f"[OK] Validation & Tables (runs={len(runs)}): {val_path} | {md_path} | {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate StampedeDoS v0.36.0 supplemental charts and 23-run tables.")
    parser.add_argument("--only-supplement", action="store_true", help="Only regenerate fig6 and 23-run tables, keeping fig4/fig5 untouched.")
    args = parser.parse_args()

    font_used = setup_style()
    repo_root = Path(__file__).resolve().parents[1]
    runs_root = repo_root / "runs" / "all_v36"
    out_dir = repo_root / "docs" / "report_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    if not args.only_supplement:
        f4 = out_dir / "fig4_control_plane_v1_v2_and_dp_pulse.png"
        f5 = out_dir / "fig5_self_collapse_and_watermark.png"
        build_fig4(runs_root, f4)
        build_fig5(runs_root, f5)
        built.extend([f4, f5])
    f6 = out_dir / "fig6_native_flags_and_delay_queue.png"
    build_fig6(runs_root, f6)
    built.append(f6)
    update_validation_and_tables(runs_root, out_dir, font_used)
    print(f"[OK] font={font_used} | " + " | ".join(str(p) for p in built))


if __name__ == "__main__":
    main()
