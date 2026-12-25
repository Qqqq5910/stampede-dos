#!/usr/bin/env python3
"""Strict three-ledger analyzer and Chinese 220-DPI visualizer for StampedeDoS.

Produces:
- `validation_report.json`: exact `cached + uncached == prompt_tokens` checks
- `summary_table.md` & `summary_table.csv`: strictly separated into 3 ledgers:
  1) API Token Bill vs Attacker Spend
  2) Self-hosted GPU Compute Cost (Modal / Lambda A100-40GB)
  3) Latency / Queue / Rejection SLA
- `fig1_pulse_collapse_timeline.png`
- `fig2_three_ledgers_honest.png`
- `fig3_bypass_vs_defense.png`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Preferred CJK fonts across Windows / Linux / macOS.
CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "SimHei",
    "DengXian",
)

# Colorblind-friendly editorial palette.
PALETTE = {
    "noburst": "#0F766E",            # deep teal
    "pulse_blast": "#DC2626",        # crimson
    "session_cap": "#D97706",        # amber
    "rampmeter": "#4F46E5",          # indigo
    "tenant_quota_rampmeter": "#059669",  # emerald
    "attack_band": "#FCA5A5",        # soft red
    "grid": "#E5E7EB",
    "ink": "#111827",
    "muted": "#6B7280",
    "slate": "#334155",
    "modal": "#0284C7",
    "lambda": "#7C3AED",
    "missing": "#D1D5DB",
}

SCENARIO_LABELS = {
    "session_cap_sleep_exhaust": "慢速占槽\n(sleep_exhaust)",
    "rampmeter_disguise_bypass": "伪装流量\n(disguise_bypass)",
    "rampmeter_ghost_congestion": "幽灵拥塞\n(ghost_congestion)",
}

DEFENSE_LABELS = {
    "none": "无防御 (none)",
    "session_cap": "会话上限 (session_cap)",
    "rampmeter": "RampMeter",
    "tenant_quota_rampmeter": "租户配额 + RampMeter (v1)",
}

BYPASS_SCENARIO_ORDER = (
    "session_cap_sleep_exhaust",
    "rampmeter_disguise_bypass",
    "rampmeter_ghost_congestion",
)

BYPASS_DEFENSE_ORDER = (
    "session_cap",
    "rampmeter",
    "tenant_quota_rampmeter",
)


def configure_cjk_style() -> str:
    """Configure matplotlib style with an available CJK font and clean aesthetics."""
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in CJK_FONT_CANDIDATES if name in available), None)
    if chosen is None:
        chosen = "DejaVu Sans"
        print(
            "[WARN] No CJK font found in matplotlib fontManager; Chinese characters may render "
            "as tofu boxes. Install Noto Sans CJK SC or Microsoft YaHei."
        )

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
            "axes.titlecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["slate"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "text.color": PALETTE["ink"],
            "grid.color": PALETTE["grid"],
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


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def load_runs(runs_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Recursively discover valid `summary.json` files under `runs_dir`."""
    summary_paths = sorted(runs_dir.rglob("summary.json"))
    runs: list[tuple[Path, dict[str, Any]]] = []
    for sp in summary_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        runs.append((sp.parent, data))
    runs.sort(key=lambda item: (str(item[1].get("scenario", "")), str(item[1].get("defense", "")), str(item[1].get("run_id", item[0].name))))
    return runs


def validate_runs_accounting(runs: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    """Verify exact token accounting across summary.json and requests.jsonl."""
    errors: list[str] = []
    warnings: list[str] = []
    checked: list[dict[str, Any]] = []

    for run_dir, summary in runs:
        run_id = str(summary.get("run_id", run_dir.name))
        entry_issues: list[str] = []
        if summary.get("schema_version") != "1.0":
            entry_issues.append(f"unexpected schema_version={summary.get('schema_version')!r}")

        for role in ("victim", "attacker"):
            block = summary.get(role, {})
            if not isinstance(block, dict):
                entry_issues.append(f"missing {role} block")
                continue
            total = int(block.get("prompt_tokens", 0))
            cached = int(block.get("cached_prompt_tokens", 0))
            uncached = int(block.get("uncached_prompt_tokens", 0))
            if cached + uncached != total:
                entry_issues.append(
                    f"{role}: cached({cached}) + uncached({uncached}) = {cached + uncached} != prompt_tokens({total})"
                )

        req_path = run_dir / "requests.jsonl"
        req_count = 0
        req_bad_lines = 0
        role_sums = {"victim": [0, 0, 0], "attacker": [0, 0, 0]}
        if req_path.is_file():
            for row in load_jsonl(req_path):
                req_count += 1
                p_tok = int(row.get("prompt_tokens", 0) or 0)
                c_tok = int(row.get("cached_tokens", 0) or 0)
                u_tok = int(row.get("uncached_tokens", 0) or 0)
                status = str(row.get("status", ""))
                role = str(row.get("role", ""))
                if status in ("ok", "completed", "") and p_tok > 0:
                    if c_tok + u_tok != p_tok:
                        req_bad_lines += 1
                if role in role_sums and status in ("ok", "completed", ""):
                    role_sums[role][0] += p_tok
                    role_sums[role][1] += c_tok
                    role_sums[role][2] += u_tok
            if req_bad_lines > 0:
                entry_issues.append(f"requests.jsonl has {req_bad_lines} row(s) with cached+uncached!=prompt_tokens")
            # Cross-check totals against summary when requests are present and populated.
            for role in ("victim", "attacker"):
                block = summary.get(role, {})
                if isinstance(block, dict) and role_sums[role][0] > 0:
                    s_total = int(block.get("prompt_tokens", 0))
                    if role_sums[role][0] != s_total:
                        warnings.append(
                            f"{run_id}/{role}: requests.jsonl sum({role_sums[role][0]}) != summary.prompt_tokens({s_total})"
                        )

        if entry_issues:
            for iss in entry_issues:
                errors.append(f"{run_id}: {iss}")
        checked.append(
            {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "ok": len(entry_issues) == 0,
                "requests_checked": req_count,
                "issues": entry_issues,
            }
        )

    return {
        "ok": len(errors) == 0,
        "runs_checked": len(runs),
        "errors": errors,
        "warnings": warnings,
        "details": checked,
    }


def safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None:
        return None
    if not math.isfinite(num) or not math.isfinite(den) or den <= 0:
        return None
    return float(num) / float(den)


def fmt_num(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    if isinstance(val, float) and round(val, digits) == 0.0:
        val = 0.0
    return f"{val:.{digits}f}{suffix}"


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val * 100:.{digits}f}%"


def recovery_label(sla: dict[str, Any]) -> str:
    """Strictly respect the finite observation window wording."""
    recovered = sla.get("recovered_within_window")
    post_w = sla.get("post_attack_window_s")
    window_str = f"{float(post_w):.0f} s" if isinstance(post_w, (int, float)) else "有限窗"
    if recovered is True:
        return f"观察窗内（{window_str}）已恢复"
    if recovered is False:
        return f"观察窗内（{window_str}）未自愈"
    return f"无攻击窗 / 未评估"


def format_profile_label(profile_key: str) -> str:
    known = {
        "deepseek_v41_flash_offpeak": "DS v4.1\nFlash(错峰)",
        "deepseek_v41_flash_peak": "DS v4.1\nFlash(高峰)",
        "deepseek_v4_pro_offpeak": "DS v4\nPro(错峰)",
        "qwen_38_max_fireworks": "Qwen 3.8\nMax(FW)",
        "deepinfra_v41_flash": "DeepInfra\nv4.1 Flash",
    }
    if profile_key in known:
        return known[profile_key]
    low = profile_key.lower()
    if "deepseek" in low:
        return f"DeepSeek\n({profile_key})"
    if "qwen" in low:
        return f"Qwen\n({profile_key})"
    return profile_key.replace("_", "\n")


def choose_representative_api_profile(runs: list[tuple[Path, dict[str, Any]]]) -> str | None:
    """Choose a consistent API bill profile for attacker USD comparison."""
    all_profiles: list[str] = []
    for _, summary in runs:
        api = (summary.get("ledgers") or {}).get("api_bill") or {}
        if isinstance(api, dict):
            for key in api:
                if key not in all_profiles:
                    all_profiles.append(key)
    if not all_profiles:
        return None
    for preferred in ("deepseek", "qwen"):
        for key in all_profiles:
            if preferred in key.lower():
                return key
    return sorted(all_profiles)[0]


def write_summary_tables(
    runs: list[tuple[Path, dict[str, Any]]],
    out_dir: Path,
    validation: dict[str, Any],
) -> tuple[Path, Path]:
    """Emit `summary_table.csv` and `summary_table.md` with strictly separated 3 ledgers."""
    all_api_profiles: list[str] = []
    for _, s in runs:
        api = (s.get("ledgers") or {}).get("api_bill") or {}
        if isinstance(api, dict):
            for k in api:
                if k not in all_api_profiles:
                    all_api_profiles.append(k)
    all_api_profiles.sort()

    # Build flat CSV rows with explicit ledger prefixes.
    csv_rows: list[dict[str, Any]] = []
    for _, s in runs:
        v = s.get("victim") or {}
        a = s.get("attacker") or {}
        ledgers = s.get("ledgers") or {}
        api = ledgers.get("api_bill") or {}
        gpu = ledgers.get("gpu_compute") or {}
        sla = ledgers.get("latency_sla") or {}
        row: dict[str, Any] = {
            "run_id": s.get("run_id"),
            "scenario": s.get("scenario"),
            "defense": s.get("defense"),
            "model": s.get("model"),
            "engine_version": s.get("engine_version"),
            "kv_tokens": s.get("kv_tokens"),
            "seed": s.get("seed"),
            "duration_s": s.get("duration_s"),
            "lambda_ref": s.get("lambda_ref"),
            "lambda_base": s.get("lambda_base"),
            "victim_sessions_completed": v.get("sessions_completed"),
            "victim_sessions_rejected": v.get("sessions_rejected"),
            "victim_reqs_completed": v.get("reqs_completed"),
            "victim_prompt_tokens": v.get("prompt_tokens"),
            "victim_cached_prompt_tokens": v.get("cached_prompt_tokens"),
            "victim_uncached_prompt_tokens": v.get("uncached_prompt_tokens"),
            "victim_output_tokens": v.get("output_tokens"),
            "victim_hit_rate_pre": v.get("follow_up_hit_rate_pre"),
            "victim_hit_rate_post": v.get("follow_up_hit_rate_post"),
            "victim_uncached_per_req_pre": v.get("mean_uncached_per_req_pre"),
            "victim_uncached_per_req_post": v.get("mean_uncached_per_req_post"),
            "attacker_sessions_completed": a.get("sessions_completed"),
            "attacker_prompt_tokens": a.get("prompt_tokens"),
            "attacker_cached_prompt_tokens": a.get("cached_prompt_tokens"),
            "attacker_uncached_prompt_tokens": a.get("uncached_prompt_tokens"),
        }
        for prof in all_api_profiles:
            p = api.get(prof) or {}
            row[f"api_{prof}_victim_usd"] = p.get("victim_usd")
            row[f"api_{prof}_attacker_usd"] = p.get("attacker_usd")
            row[f"api_{prof}_victim_per_req_usd"] = p.get("victim_per_req_usd")
        row.update(
            {
                "gpu_hours_elapsed": gpu.get("gpu_hours_elapsed"),
                "gpu_goodput_victim_sessions_per_hr": gpu.get("goodput_victim_sessions_per_hr"),
                "gpu_modal_a100_40gb_usd_total": gpu.get("modal_a100_40gb_usd_total"),
                "gpu_lambda_a100_40gb_usd_total": gpu.get("lambda_a100_40gb_usd_total"),
                "gpu_modal_usd_per_victim_session": gpu.get("modal_usd_per_victim_session"),
                "gpu_lambda_usd_per_victim_session": gpu.get("lambda_usd_per_victim_session"),
                "gpu_modal_usd_per_1k_victim_out_tokens": gpu.get("modal_usd_per_1k_victim_out_tokens"),
                "gpu_lambda_usd_per_1k_victim_out_tokens": gpu.get("lambda_usd_per_1k_victim_out_tokens"),
                "sla_victim_ttft_p50_s": sla.get("victim_ttft_p50_s"),
                "sla_victim_ttft_p95_s": sla.get("victim_ttft_p95_s"),
                "sla_victim_session_p50_s": sla.get("victim_session_p50_s"),
                "sla_victim_session_p95_s": sla.get("victim_session_p95_s"),
                "sla_victim_admission_wait_p95_s": sla.get("victim_admission_wait_p95_s"),
                "sla_victim_reject_rate": sla.get("victim_reject_rate"),
                "sla_final_waiting_queue": sla.get("final_waiting_queue"),
                "sla_queue_slope_post_attack_per_s": sla.get("queue_slope_post_attack_per_s"),
                "sla_post_attack_window_s": sla.get("post_attack_window_s"),
                "sla_recovered_within_window": sla.get("recovered_within_window"),
                "sla_recovery_status": recovery_label(sla),
            }
        )
        csv_rows.append(row)

    csv_path = out_dir / "summary_table.csv"
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    # Build Markdown summary with strictly separated tables.
    lines: list[str] = [
        "# StampedeDoS 实验汇总表（三本账严格物理拆分）",
        "",
        f"- 核对场次数：`{len(runs)}`｜Token 账本校验：`{'通过' if validation['ok'] else '存在异常'}`",
        "- **口径铁律**：以下三张表各自独立度量不同成本/体验视角，**严禁将“账本 ① API Token 账单倍率”当作“账本 ② 自建 GPU 算力倍率”**。",
        "- **观察窗边界**：默认实验时长为 `480 s`（有限窗口）；停手后仍未降回基线时统一表述为 **“观察窗内（X s）未自愈”**，不做跨窗外推。",
        "",
        "## 基础运行与前缀缓存健康度",
        "",
        "| run_id | 场景 | 防御 | seed | 时长(s) | Victim 后续命中率(前→后) | 未命中 Token/请求(前→后) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, s in runs:
        v = s.get("victim") or {}
        dur_v = float(s.get("duration_s") or 0)
        dur_fmt = fmt_num(dur_v, 1 if dur_v < 100 else 0)
        lines.append(
            f"| `{s.get('run_id')}` | `{s.get('scenario')}` | `{s.get('defense')}` | "
            f"{s.get('seed')} | {dur_fmt} | "
            f"{fmt_pct(v.get('follow_up_hit_rate_pre'))} → {fmt_pct(v.get('follow_up_hit_rate_post'))} | "
            f"{fmt_num(v.get('mean_uncached_per_req_pre'), 0)} → {fmt_num(v.get('mean_uncached_per_req_post'), 0)} |"
        )

    lines.extend(["", "## 账本 ①：API Token 账单视角（Victim 账单 vs 攻击者花费）", ""])
    if all_api_profiles:
        hdr = ["run_id", "场景", "防御"]
        for prof in all_api_profiles:
            hdr.extend([f"{prof} Victim($)", f"{prof} 攻击者($)", f"{prof} Victim/req($)"])
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("| " + " | ".join(["---"] * len(hdr)) + " |")
        for _, s in runs:
            api = (s.get("ledgers") or {}).get("api_bill") or {}
            cells = [f"`{s.get('run_id')}`", f"`{s.get('scenario')}`", f"`{s.get('defense')}`"]
            for prof in all_api_profiles:
                p = api.get(prof) or {}
                cells.extend(
                    [
                        fmt_num(p.get("victim_usd"), 4),
                        fmt_num(p.get("attacker_usd"), 4),
                        fmt_num(p.get("victim_per_req_usd"), 5),
                    ]
                )
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("> 未发现 `ledgers.api_bill` 字段。")

    lines.extend(
        [
            "",
            "## 账本 ②：自建 GPU 算力实耗成本视角（A100-40GB）",
            "",
            "| run_id | 场景 | 防御 | GPU 时长(h) | 有效吞吐(Victim会话/h) | Modal $/会话 | Lambda $/会话 | Modal $/1k输出 | Lambda $/1k输出 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for _, s in runs:
        gpu = (s.get("ledgers") or {}).get("gpu_compute") or {}
        lines.append(
            f"| `{s.get('run_id')}` | `{s.get('scenario')}` | `{s.get('defense')}` | "
            f"{fmt_num(gpu.get('gpu_hours_elapsed'), 3)} | {fmt_num(gpu.get('goodput_victim_sessions_per_hr'), 1)} | "
            f"{fmt_num(gpu.get('modal_usd_per_victim_session'), 4)} | {fmt_num(gpu.get('lambda_usd_per_victim_session'), 4)} | "
            f"{fmt_num(gpu.get('modal_usd_per_1k_victim_out_tokens'), 4)} | {fmt_num(gpu.get('lambda_usd_per_1k_victim_out_tokens'), 4)} |"
        )

    lines.extend(
        [
            "",
            "## 账本 ③：延迟 / 排队 / 拒服 SLA 视角（终端用户体验）",
            "",
            "| run_id | 场景 | 防御 | TTFT P50/P95(s) | 会话时长 P50/P95(s) | 准入等待 P95(s) | Victim 拒服率 | 终态排队 | 停手斜率(req/s) | 观察窗状态 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for _, s in runs:
        sla = (s.get("ledgers") or {}).get("latency_sla") or {}
        lines.append(
            f"| `{s.get('run_id')}` | `{s.get('scenario')}` | `{s.get('defense')}` | "
            f"{fmt_num(sla.get('victim_ttft_p50_s'), 3)} / {fmt_num(sla.get('victim_ttft_p95_s'), 3)} | "
            f"{fmt_num(sla.get('victim_session_p50_s'), 1)} / {fmt_num(sla.get('victim_session_p95_s'), 1)} | "
            f"{fmt_num(sla.get('victim_admission_wait_p95_s'), 2)} | "
            f"{fmt_pct(sla.get('victim_reject_rate'))} | "
            f"{fmt_num(sla.get('final_waiting_queue'), 0)} | "
            f"{fmt_num(sla.get('queue_slope_post_attack_per_s'), 3)} | "
            f"{recovery_label(sla)} |"
        )

    md_path = out_dir / "summary_table.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path


def find_paired_noburst_pulse(
    runs: list[tuple[Path, dict[str, Any]]],
) -> tuple[tuple[Path, dict[str, Any]] | None, tuple[Path, dict[str, Any]] | None]:
    """Select paired `noburst` and `pulse_blast` runs (preferring defense='none' and same seed)."""
    nobursts = [r for r in runs if r[1].get("scenario") == "noburst"]
    pulses = [r for r in runs if r[1].get("scenario") == "pulse_blast"]

    noburst_none = [r for r in nobursts if r[1].get("defense") == "none"] or nobursts
    pulse_none = [r for r in pulses if r[1].get("defense") == "none"] or pulses

    for nb in noburst_none:
        for pb in pulse_none:
            if nb[1].get("seed") == pb[1].get("seed"):
                return nb, pb
    return (noburst_none[0] if noburst_none else None), (pulse_none[0] if pulse_none else None)


def compute_follow_up_hit_curve(
    req_rows: list[dict[str, Any]],
    bin_s: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute token-weighted follow-up prefix hit rate (%) over time bins."""
    buckets: dict[int, list[int]] = {}
    for row in req_rows:
        if row.get("role") != "victim" or row.get("status") != "ok" or not row.get("is_follow_up"):
            continue
        p_tok = int(row.get("prompt_tokens", 0) or 0)
        c_tok = int(row.get("cached_tokens", 0) or 0)
        t_val = row.get("t_end_s", row.get("t_start_s"))
        if p_tok <= 0 or not isinstance(t_val, (int, float)):
            continue
        idx = int(float(t_val) // bin_s)
        acc = buckets.setdefault(idx, [0, 0])
        acc[0] += c_tok
        acc[1] += p_tok
    if not buckets:
        return np.array([]), np.array([])
    xs, ys = [], []
    for idx in sorted(buckets):
        cached, total = buckets[idx]
        xs.append((idx + 0.5) * bin_s)
        ys.append(100.0 * cached / total)
    return np.array(xs), np.array(ys)


def extract_metrics_series(metrics_rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for row in metrics_rows:
        t = row.get("t_s")
        v = row.get(key)
        if isinstance(t, (int, float)) and isinstance(v, (int, float)) and math.isfinite(float(v)):
            xs.append(float(t))
            ys.append(float(v))
    return np.array(xs), np.array(ys)


def plot_fig1_pulse_collapse_timeline(
    runs: list[tuple[Path, dict[str, Any]]],
    out_dir: Path,
) -> Path | None:
    """Plot paired noburst vs pulse_blast timeline (hit rate / waiting / KV & preemptions)."""
    nb_item, pb_item = find_paired_noburst_pulse(runs)
    if nb_item is None or pb_item is None:
        print("[WARN] Skipping fig1_pulse_collapse_timeline.png (missing paired noburst / pulse_blast runs).")
        return None

    nb_dir, nb_sum = nb_item
    pb_dir, pb_sum = pb_item
    nb_req = load_jsonl(nb_dir / "requests.jsonl")
    pb_req = load_jsonl(pb_dir / "requests.jsonl")
    nb_met = load_jsonl(nb_dir / "metrics.jsonl")
    pb_met = load_jsonl(pb_dir / "metrics.jsonl")

    attack_win = pb_sum.get("attack_window_s")
    if isinstance(attack_win, list) and len(attack_win) == 2:
        t0, t1 = float(attack_win[0]), float(attack_win[1])
    else:
        t0, t1 = 90.0, 110.0

    dur_s = float(pb_sum.get("duration_s", nb_sum.get("duration_s", 480.0)))
    pb_sla = (pb_sum.get("ledgers") or {}).get("latency_sla") or {}
    rec_text = recovery_label(pb_sla)

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 9.6), sharex=True, gridspec_kw={"hspace": 0.28})
    ax_hit, ax_wait, ax_kv = axes

    # Shade attack pulse window across all 3 panels.
    for ax in axes:
        ax.axvspan(t0, t1, color=PALETTE["attack_band"], alpha=0.35, zorder=0)
        ax.axvline(t0, color=PALETTE["pulse_blast"], linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
        ax.axvline(t1, color=PALETTE["pulse_blast"], linestyle="--", linewidth=0.9, alpha=0.7, zorder=1)
        ax.grid(True, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: Follow-up prefix hit rate (%)
    nb_hx, nb_hy = compute_follow_up_hit_curve(nb_req, bin_s=20.0)
    pb_hx, pb_hy = compute_follow_up_hit_curve(pb_req, bin_s=20.0)
    if len(nb_hx) > 0:
        ax_hit.plot(nb_hx, nb_hy, color=PALETTE["noburst"], linewidth=2.2, marker="o", markersize=3.5, label="无脉冲基线 (noburst)")
    if len(pb_hx) > 0:
        ax_hit.plot(pb_hx, pb_hy, color=PALETTE["pulse_blast"], linewidth=2.2, marker="s", markersize=3.5, label=f"{t1 - t0:.0f}s 脉冲攻击 (pulse_blast)")
    ax_hit.set_ylim(-4, 126)
    ax_hit.set_yticks([0, 20, 40, 60, 80, 100])
    ax_hit.set_ylabel("命中率 (%)")
    ax_hit.set_title("① Victim 后续轮前缀缓存命中率（20s 滚动 Token 加权）", fontsize=11.5, fontweight="bold", loc="left", pad=8)
    # Place attack & observation badges cleanly in headroom ABOVE y=100 so curves never collide.
    ax_hit.annotate(
        f"脉冲窗 {t0:.0f}–{t1:.0f}s",
        xy=((t0 + t1) / 2, 114),
        ha="center",
        va="center",
        fontsize=8.3,
        color="#991B1B",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
    )
    post_mid = (t1 + dur_s) / 2.0
    ax_hit.annotate(
        f"停手后观察窗：{t1:.0f}–{dur_s:.0f}s（{dur_s - t1:.0f}s）｜{rec_text}",
        xy=(post_mid, 114),
        ha="center",
        va="center",
        fontsize=8.9,
        color=PALETTE["slate"],
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.8},
    )

    # Panel 2: vLLM waiting queue depth
    nb_wx, nb_wy = extract_metrics_series(nb_met, "vllm_waiting")
    pb_wx, pb_wy = extract_metrics_series(pb_met, "vllm_waiting")
    if len(nb_wx) > 0:
        ax_wait.plot(nb_wx, nb_wy, color=PALETTE["noburst"], linewidth=2.2, label="无脉冲基线 (noburst)")
    if len(pb_wx) > 0:
        ax_wait.plot(pb_wx, pb_wy, color=PALETTE["pulse_blast"], linewidth=2.2, label=f"{t1 - t0:.0f}s 脉冲攻击 (pulse_blast)")
        ax_wait.fill_between(pb_wx, 0, pb_wy, color=PALETTE["pulse_blast"], alpha=0.08)
    w_max = max(float(np.max(pb_wy)) if len(pb_wy) else 1.0, float(np.max(nb_wy)) if len(nb_wy) else 1.0, 5.0)
    ax_wait.set_ylim(0, w_max * 1.22)
    ax_wait.set_ylabel("排队请求数 (req)")
    ax_wait.set_title("② 服务端等待队列深度（vllm_waiting）", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    # Panel 3: KV usage (%) + cumulative preemptions (secondary axis)
    nb_kx, nb_ky = extract_metrics_series(nb_met, "vllm_kv_usage_perc")
    pb_kx, pb_ky = extract_metrics_series(pb_met, "vllm_kv_usage_perc")
    # Convert [0, 1] fraction to percentage if max <= 1.2.
    kv_scale = 100.0 if (
        max(float(np.max(pb_ky)) if len(pb_ky) else 0.0, float(np.max(nb_ky)) if len(nb_ky) else 0.0) <= 1.2
    ) else 1.0
    if len(nb_kx) > 0:
        ax_kv.plot(nb_kx, nb_ky * kv_scale, color=PALETTE["noburst"], linewidth=2.0, label="KV 使用率 - 无脉冲")
    if len(pb_kx) > 0:
        ax_kv.plot(pb_kx, pb_ky * kv_scale, color=PALETTE["pulse_blast"], linewidth=2.0, label="KV 使用率 - 脉冲攻击")
    ax_kv.set_ylim(-4, 112)
    ax_kv.set_yticks([0, 20, 40, 60, 80, 100])
    ax_kv.set_ylabel("KV 使用率 (%)")
    ax_kv.set_xlabel("实验时间 (秒)", fontsize=10.5)
    ax_kv.set_title("③ KV 缓存使用率与累计抢占次数（vllm_preemptions_total）", fontsize=11.5, fontweight="bold", loc="left", pad=8)

    ax_pre = ax_kv.twinx()
    ax_pre.spines["top"].set_visible(False)
    ax_pre.spines["right"].set_color("#94A3B8")
    pb_px, pb_py = extract_metrics_series(pb_met, "vllm_preemptions_total")
    nb_px, nb_py = extract_metrics_series(nb_met, "vllm_preemptions_total")
    pre_max = max(float(np.max(pb_py)) if len(pb_py) else 0.0, float(np.max(nb_py)) if len(nb_py) else 0.0, 1.0)
    nb_has_preempt = len(nb_px) > 0 and float(np.max(nb_py)) > 0
    if nb_has_preempt:
        ax_pre.step(nb_px, nb_py, where="post", color="#0EA5E9", linestyle=":", linewidth=1.6, label="累计抢占 - 无脉冲")
    if len(pb_px) > 0:
        ax_pre.step(pb_px, pb_py, where="post", color="#7F1D1D", linestyle="--", linewidth=1.8, label="累计抢占 - 脉冲攻击")
    if pre_max <= 1.0:
        ax_pre.set_ylim(-0.08, 1.25)
        ax_pre.set_yticks([0, 1])
    else:
        ax_pre.set_ylim(-pre_max * 0.04, pre_max * 1.25)
    ax_pre.set_ylabel("累计抢占次数", color="#7F1D1D")
    ax_pre.tick_params(axis="y", colors="#7F1D1D")

    ax_kv.set_xlim(0, dur_s)

    # Shared top legend outside plot panels.
    legend_handles = [
        plt.Line2D([0], [0], color=PALETTE["noburst"], lw=2.2, label="无脉冲基线 (noburst)"),
        plt.Line2D([0], [0], color=PALETTE["pulse_blast"], lw=2.2, label=f"{t1 - t0:.0f}s 脉冲攻击 (pulse_blast)"),
        plt.Line2D([0], [0], color="#7F1D1D", lw=1.8, ls="--", label="累计抢占 (脉冲右轴)"),
    ]
    if nb_has_preempt:
        legend_handles.append(
            plt.Line2D([0], [0], color="#0EA5E9", lw=1.6, ls=":", label="累计抢占 (无脉冲右轴)")
        )
    legend_handles.append(
        mpatches.Patch(facecolor=PALETTE["attack_band"], alpha=0.45, edgecolor=PALETTE["pulse_blast"], label=f"攻击脉冲窗 ({t0:.0f}–{t1:.0f}s)")
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=len(legend_handles),
        fontsize=9.0,
    )

    lam_b = pb_sum.get("lambda_base")
    lam_tag = f"，λ={float(lam_b):.2f}" if isinstance(lam_b, (int, float)) else ""
    fig.suptitle(
        f"图 1：配对脉冲攻击时间线（无脉冲基线 vs {t1 - t0:.0f}s 脉冲攻击{lam_tag}）",
        fontsize=14.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.015,
        f"注：模型 {pb_sum.get('model')}，KV 池 {pb_sum.get('kv_tokens')} tokens，seed={pb_sum.get('seed')}；"
        f"命中率仅统计 status=\"ok\" 请求并按 t_end_s（20s 窗口）归桶；本图仅反映 {dur_s:.0f}s 有限观察窗（结论：{rec_text}）。",
        ha="center",
        fontsize=8.4,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.08, right=0.92, top=0.84, bottom=0.09)

    out_path = out_dir / "fig1_pulse_collapse_timeline.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def _annotate_bars(ax: plt.Axes, bars: Any, fmt: str = "{:.1f}×", dy_frac: float = 0.02, fontsize: float = 8.8) -> None:
    ymin, ymax = ax.get_ylim()
    span = max(ymax - ymin, 1e-6)
    for bar in bars:
        h = bar.get_height()
        if not math.isfinite(h):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + span * dy_frac,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color=PALETTE["ink"],
        )


def plot_fig2_three_ledgers_honest(
    runs: list[tuple[Path, dict[str, Any]]],
    out_dir: Path,
) -> Path | None:
    """Plot 3 independent side-by-side ledger multiplier panels (no conflation)."""
    nb_item, pb_item = find_paired_noburst_pulse(runs)
    if nb_item is None or pb_item is None:
        print("[WARN] Skipping fig2_three_ledgers_honest.png (missing paired noburst / pulse_blast runs).")
        return None

    nb_dir, nb_sum = nb_item
    pb_dir, pb_sum = pb_item
    pb_req = load_jsonl(pb_dir / "requests.jsonl")
    pb_met = load_jsonl(pb_dir / "metrics.jsonl")
    nb_l = nb_sum.get("ledgers") or {}
    pb_l = pb_sum.get("ledgers") or {}

    nb_api = nb_l.get("api_bill") or {}
    pb_api = pb_l.get("api_bill") or {}
    profiles = sorted(set(nb_api.keys()) & set(pb_api.keys()))
    width_ratios = [1.32, 0.96, 0.96] if len(profiles) >= 4 else [1.0, 1.0, 1.0]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.0, 6.4),
        gridspec_kw={"wspace": 0.28, "width_ratios": width_ratios},
    )
    ax_api, ax_gpu, ax_sla = axes

    for ax in axes:
        ax.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.1, zorder=1, label="noburst 基线 = 1.0×")
        ax.grid(True, axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: API Token bill multiplier per profile (total victim_usd ratio, aligned with report)
    api_labels, api_vals = [], []
    api_colors_cycle = ["#DC2626", "#EA580C", "#D97706", "#0284C7", "#4F46E5", "#0F766E"]
    for prof in profiles:
        ratio = safe_ratio(
            (pb_api[prof] or {}).get("victim_usd"),
            (nb_api[prof] or {}).get("victim_usd"),
        )
        if ratio is None:
            continue
        atk_usd = (pb_api[prof] or {}).get("attacker_usd")
        atk_line = f"\n[攻 ${atk_usd:.2f}]" if isinstance(atk_usd, (int, float)) else ""
        api_labels.append(format_profile_label(prof) + atk_line)
        api_vals.append(ratio)

    if api_vals:
        x = np.arange(len(api_labels))
        colors = [api_colors_cycle[i % len(api_colors_cycle)] for i in range(len(api_labels))]
        bars = ax_api.bar(x, api_vals, width=0.58, color=colors, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
        ax_api.set_ylim(0, max(max(api_vals), 1.5) * 1.28)
        ax_api.set_xticks(x)
        ax_api.set_xticklabels(api_labels, fontsize=7.6 if len(api_labels) >= 4 else 8.8)
        _annotate_bars(ax_api, bars, fmt="{:.2f}×", dy_frac=0.025, fontsize=8.4)
    else:
        ax_api.text(0.5, 0.5, "无可用 API 账单配对数据", transform=ax_api.transAxes, ha="center", va="center", color=PALETTE["muted"])
    ax_api.set_ylabel("相对 noburst 倍率（×）")
    ax_api.set_title("账本 ① API Token 总账单倍率\n（Victim 总账单口径，≠ GPU 算力）", fontsize=11.0, fontweight="bold", pad=10)

    # Panel B: Self-hosted GPU compute cost multiplier
    nb_gpu = nb_l.get("gpu_compute") or {}
    pb_gpu = pb_l.get("gpu_compute") or {}
    gpu_metrics = [
        ("Modal\n$/会话", safe_ratio(pb_gpu.get("modal_usd_per_victim_session"), nb_gpu.get("modal_usd_per_victim_session")), PALETTE["modal"]),
        ("Lambda\n$/会话", safe_ratio(pb_gpu.get("lambda_usd_per_victim_session"), nb_gpu.get("lambda_usd_per_victim_session")), PALETTE["lambda"]),
        ("Modal\n$/1k输出", safe_ratio(pb_gpu.get("modal_usd_per_1k_victim_out_tokens"), nb_gpu.get("modal_usd_per_1k_victim_out_tokens")), "#38BDF8"),
        ("Lambda\n$/1k输出", safe_ratio(pb_gpu.get("lambda_usd_per_1k_victim_out_tokens"), nb_gpu.get("lambda_usd_per_1k_victim_out_tokens")), "#A78BFA"),
    ]
    gpu_valid = [(lbl, val, col) for lbl, val, col in gpu_metrics if val is not None]
    if gpu_valid:
        gx = np.arange(len(gpu_valid))
        gvals = [v for _, v, _ in gpu_valid]
        gcols = [c for _, _, c in gpu_valid]
        bars = ax_gpu.bar(gx, gvals, width=0.58, color=gcols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
        ax_gpu.set_ylim(0, max(max(gvals), 1.5) * 1.28)
        ax_gpu.set_xticks(gx)
        ax_gpu.set_xticklabels([lbl for lbl, _, _ in gpu_valid], fontsize=8.6)
        _annotate_bars(ax_gpu, bars, fmt="{:.2f}×", dy_frac=0.025)
    else:
        ax_gpu.text(0.5, 0.5, "无可用 GPU 算力配对数据", transform=ax_gpu.transAxes, ha="center", va="center", color=PALETTE["muted"])
    ax_gpu.set_ylabel("相对 noburst 倍率（×）")
    ax_gpu.set_title("账本 ② 自建 GPU 实耗成本倍率\n（A100-40GB 租赁单价口径）", fontsize=11.0, fontweight="bold", pad=10)

    # Panel C: Latency SLA multiplier
    nb_sla = nb_l.get("latency_sla") or {}
    pb_sla = pb_l.get("latency_sla") or {}
    sla_metrics = [
        ("TTFT\nP50", safe_ratio(pb_sla.get("victim_ttft_p50_s"), nb_sla.get("victim_ttft_p50_s")), "#F59E0B"),
        ("TTFT\nP95", safe_ratio(pb_sla.get("victim_ttft_p95_s"), nb_sla.get("victim_ttft_p95_s")), "#DC2626"),
        ("会话时长\nP50", safe_ratio(pb_sla.get("victim_session_p50_s"), nb_sla.get("victim_session_p50_s")), "#0EA5E9"),
        ("会话时长\nP95", safe_ratio(pb_sla.get("victim_session_p95_s"), nb_sla.get("victim_session_p95_s")), "#7C3AED"),
    ]
    sla_valid = [(lbl, val, col) for lbl, val, col in sla_metrics if val is not None]
    if sla_valid:
        sx = np.arange(len(sla_valid))
        svals = [v for _, v, _ in sla_valid]
        scols = [c for _, _, c in sla_valid]
        bars = ax_sla.bar(sx, svals, width=0.58, color=scols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
        ax_sla.set_ylim(0, max(max(svals), 1.5) * 1.28)
        ax_sla.set_xticks(sx)
        ax_sla.set_xticklabels([lbl for lbl, _, _ in sla_valid], fontsize=8.8)
        _annotate_bars(ax_sla, bars, fmt="{:.2f}×", dy_frac=0.025)
    else:
        ax_sla.text(0.5, 0.5, "无可用延迟 SLA 配对数据", transform=ax_sla.transAxes, ha="center", va="center", color=PALETTE["muted"])
    v_ok_ttfts = [float(r["ttft_s"]) for r in pb_req if r.get("role") == "victim" and r.get("status") == "ok" and isinstance(r.get("ttft_s"), (int, float))]
    max_ttft = max(v_ok_ttfts) if v_ok_ttfts else None
    peak_wait = max((float(m.get("vllm_waiting") or 0.0) for m in pb_met), default=None)
    if max_ttft is not None and peak_wait is not None:
        ax_sla.text(
            0.98,
            0.96,
            f"瞬态峰值 TTFT = {max_ttft:.2f}s\n峰值排队 = {peak_wait:.0f} req",
            transform=ax_sla.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            color="#7F1D1D",
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 0.8},
        )
    ax_sla.set_ylabel("相对 noburst 倍率（×）")
    ax_sla.set_title("账本 ③ Victim 延迟 SLA 倍率\n（全窗分位对比；瞬态峰值见标注）", fontsize=11.0, fontweight="bold", pad=10)

    rec_text = recovery_label(pb_sla)
    final_q = pb_sla.get("final_waiting_queue")
    atk_win = pb_sum.get("attack_window_s")
    win_dur = f"{float(atk_win[1]) - float(atk_win[0]):.0f}s 脉冲" if isinstance(atk_win, list) and len(atk_win) == 2 else "脉冲"
    lam_b = pb_sum.get("lambda_base")
    lam_str = f"λ={float(lam_b):.2f}，" if isinstance(lam_b, (int, float)) else ""
    fig.suptitle(
        f"图 2：三本账独立拆解（{pb_dir.name} vs {nb_dir.name}，{lam_str}{win_dur}）",
        fontsize=14.0,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.025,
        "核心声明：三个子图使用各自独立纵轴与计量口径；API Token 计费倍率绝不等于自建 GPU 算力倍率（严禁跨账本口径混算）。"
        f"\n{pb_dir.name} 终态排队 = {fmt_num(final_q, 0)} req｜状态：{rec_text}",
        ha="center",
        fontsize=8.6,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.79, bottom=0.185)

    out_path = out_dir / "fig2_three_ledgers_honest.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def plot_fig3_bypass_vs_defense(
    runs: list[tuple[Path, dict[str, Any]]],
    out_dir: Path,
) -> Path | None:
    """Compare defenses across the 3 adversarial scenarios."""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for _, summary in runs:
        sc = str(summary.get("scenario", ""))
        df = str(summary.get("defense", ""))
        if sc in BYPASS_SCENARIO_ORDER and df in BYPASS_DEFENSE_ORDER:
            lookup[(sc, df)] = summary

    if not lookup:
        print("[WARN] Skipping fig3_bypass_vs_defense.png (no adversarial/defense scenario runs found).")
        return None

    rep_prof = choose_representative_api_profile([(Path("."), s) for s in lookup.values()])

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 6.2), gridspec_kw={"wspace": 0.28})
    ax_rej, ax_wait, ax_atk = axes

    n_sc = len(BYPASS_SCENARIO_ORDER)
    n_df = len(BYPASS_DEFENSE_ORDER)
    x = np.arange(n_sc)
    bar_w = 0.24
    offsets = (np.arange(n_df) - (n_df - 1) / 2.0) * (bar_w + 0.02)

    panel_specs = [
        (ax_rej, "① Victim 拒服率\n（越低越好）", "拒服率 (%)", "{:.1f}%"),
        (ax_wait, "② Victim 准入等待 P95\n（越低越好）", "等待时长 (秒)", "{:.1f}s"),
        (
            ax_atk,
            "③ 攻击者 API 账单成本\n（DeepSeek-V4.1-Flash 错峰价）",
            "攻击者花费 (USD)",
            "${:.4f}",
        ),
    ]

    def get_metric(summary: dict[str, Any], panel_idx: int) -> float | None:
        ledgers = summary.get("ledgers") or {}
        sla = ledgers.get("latency_sla") or {}
        if panel_idx == 0:
            val = sla.get("victim_reject_rate")
            return float(val) * 100.0 if isinstance(val, (int, float)) else None
        if panel_idx == 1:
            val = sla.get("victim_admission_wait_p95_s")
            if val is None:
                val = (summary.get("victim") or {}).get("admission_wait_p95_s")
            return float(val) if isinstance(val, (int, float)) else None
        if panel_idx == 2 and rep_prof:
            api = ledgers.get("api_bill") or {}
            p = api.get(rep_prof) or {}
            val = p.get("attacker_usd")
            return float(val) if isinstance(val, (int, float)) else None
        return None

    for panel_idx, (ax, title, ylabel, fmt) in enumerate(panel_specs):
        ax.grid(True, axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        vals_seen: list[float] = []
        bar_records: list[tuple[float, float | None, str]] = []
        for df_idx, defense in enumerate(BYPASS_DEFENSE_ORDER):
            color = PALETTE.get(defense, "#64748B")
            for sc_idx, scenario in enumerate(BYPASS_SCENARIO_ORDER):
                xpos = x[sc_idx] + offsets[df_idx]
                summary = lookup.get((scenario, defense))
                val = get_metric(summary, panel_idx) if summary else None
                if val is not None and math.isfinite(val):
                    vals_seen.append(val)
                    ax.bar(xpos, val, width=bar_w, color=color, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
                    bar_records.append((xpos, val, fmt.format(val)))
                else:
                    # Honest marker for unmeasured combination (never pretend it is zero!).
                    bar_records.append((xpos, None, "未测"))

        ymax = max(vals_seen) * 1.28 if vals_seen else 10.0
        if ymax <= 0:
            ymax = 10.0
        ax.set_ylim(0, ymax)
        for xpos, val, text in bar_records:
            if val is not None:
                lbl_text = f"${val:.4f}" if panel_idx == 2 else text
                ax.text(
                    xpos,
                    val + ymax * (0.048 if (panel_idx == 2 and abs(val - 0.0014) < 0.0005) else 0.02),
                    lbl_text,
                    ha="center",
                    va="bottom",
                    fontsize=6.5 if panel_idx == 2 else 7.6,
                    fontweight="bold",
                    color=PALETTE["ink"],
                )
            else:
                # Draw ultra-thin bottom slot line so "未测" never looks like a small nonzero bar.
                stub = mpatches.Rectangle(
                    (xpos - bar_w * 0.44, 0.0),
                    bar_w * 0.88,
                    ymax * 0.0035,
                    facecolor="#F8FAFC",
                    edgecolor="#94A3B8",
                    linestyle="--",
                    linewidth=0.7,
                    zorder=2,
                )
                ax.add_patch(stub)
                ax.text(
                    xpos,
                    ymax * 0.018,
                    "未测",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    color=PALETTE["muted"],
                    rotation=90,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([SCENARIO_LABELS[sc] for sc in BYPASS_SCENARIO_ORDER], fontsize=8.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)

    handles = [
        mpatches.Patch(facecolor=PALETTE[df], edgecolor="#FFFFFF", label=DEFENSE_LABELS[df])
        for df in BYPASS_DEFENSE_ORDER
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.895), ncol=3, fontsize=9.5)
    fig.suptitle(
        "图 3：三类绕过对抗场景下历史防御策略对比（λ=0.17，60 攻击会话，仅含历史 v1）",
        fontsize=13.8,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.02,
        "注：noburst_017 无攻击基线拒服率 0.0%；缺测组合留空并标注“未测”，不填 0 充数；v2 与 Sybil 对照见图 4；第三子图仅统计攻击者 API 计费开销（不代表 GPU 实耗）。",
        ha="center",
        fontsize=8.4,
        color=PALETTE["muted"],
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.14)

    out_path = out_dir / "fig3_bypass_vs_defense.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze StampedeDoS runs and render 3 Chinese figures.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Root dir containing run subdirs with summary.json.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for tables and PNG charts.")
    parser.add_argument(
        "--allow-accounting-mismatch",
        action="store_true",
        help="Continue emitting outputs even if cached+uncached != prompt_tokens (not recommended).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runs_dir = args.runs_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if not runs_dir.is_dir():
        print(f"[ERROR] --runs-dir does not exist: {runs_dir}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen_font = configure_cjk_style()
    runs = load_runs(runs_dir)
    if not runs:
        print(f"[ERROR] No summary.json files found under {runs_dir}", file=sys.stderr)
        return 2

    validation = validate_runs_accounting(runs)
    validation["font_used"] = chosen_font
    val_path = out_dir / "validation_report.json"
    val_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[INFO] Loaded {len(runs)} run(s) from {runs_dir} | CJK font: {chosen_font}")
    for warn in validation["warnings"]:
        print(f"[WARN] {warn}")
    if not validation["ok"]:
        for err in validation["errors"]:
            print(f"[ERROR] ACCOUNTING MISMATCH: {err}", file=sys.stderr)
        if not args.allow_accounting_mismatch:
            print(f"[ERROR] Aborting; see {val_path}", file=sys.stderr)
            return 1

    md_path, csv_path = write_summary_tables(runs, out_dir, validation)
    print(f"[OK] Tables: {md_path} | {csv_path}")

    figs = [
        plot_fig1_pulse_collapse_timeline(runs, out_dir),
        plot_fig2_three_ledgers_honest(runs, out_dir),
        plot_fig3_bypass_vs_defense(runs, out_dir),
    ]
    for fig_path in figs:
        if fig_path is not None:
            print(f"[OK] Chart: {fig_path}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main())
