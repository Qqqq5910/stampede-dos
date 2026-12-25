"""Tests for StampedeDoS Colab runner and three-ledger analysis/plotting pipeline."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "colab" / "run_stampededos_a100.py"
ANALYZER_PATH = REPO_ROOT / "scripts" / "analyze_stampededos.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_summary(
    *,
    run_id: str,
    scenario: str,
    defense: str,
    seed: int = 42,
    duration_s: float = 480.0,
    attack_window_s: list[float] | None = None,
    v_cached: int,
    v_uncached: int,
    v_out: int,
    a_cached: int = 0,
    a_uncached: int = 0,
    a_out: int = 0,
    hit_pre: float = 0.88,
    hit_post: float = 0.87,
    uncached_pre: float = 550.0,
    uncached_post: float = 560.0,
    v_sess_ok: int = 40,
    v_sess_rej: int = 0,
    v_reqs_ok: int = 400,
    ttft_p50: float = 0.35,
    ttft_p95: float = 0.85,
    sess_p50: float = 42.0,
    sess_p95: float = 68.0,
    adm_wait_p95: float = 0.4,
    final_q: int = 1,
    q_slope: float = 0.0,
    recovered: bool | None = None,
    post_w: float | None = None,
    gpu_hours: float = 0.1333,
    ds_v_usd: float = 0.04,
    ds_a_usd: float = 0.0,
    qw_v_usd: float = 0.08,
    qw_a_usd: float = 0.0,
) -> dict[str, Any]:
    v_prompt = v_cached + v_uncached
    a_prompt = a_cached + a_uncached
    reject_rate = v_sess_rej / max(1, v_sess_ok + v_sess_rej)
    modal_total = gpu_hours * 2.50
    lambda_total = gpu_hours * 1.29
    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "scenario": scenario,
        "defense": defense,
        "model": "Qwen/Qwen3-4B",
        "engine_version": "vllm-0.32.0",
        "kv_tokens": 100000,
        "seed": seed,
        "duration_s": duration_s,
        "attack_window_s": attack_window_s,
        "lambda_ref": 0.06,
        "lambda_base": 0.081,
        "victim": {
            "sessions_started": v_sess_ok + v_sess_rej,
            "sessions_completed": v_sess_ok,
            "sessions_rejected": v_sess_rej,
            "sessions_aborted": 0,
            "reqs_completed": v_reqs_ok,
            "reqs_failed": 0,
            "prompt_tokens": v_prompt,
            "cached_prompt_tokens": v_cached,
            "uncached_prompt_tokens": v_uncached,
            "output_tokens": v_out,
            "follow_up_hit_rate_pre": hit_pre,
            "follow_up_hit_rate_post": hit_post,
            "follow_up_hit_rate_overall": (hit_pre + hit_post) / 2.0,
            "mean_uncached_per_req_pre": uncached_pre,
            "mean_uncached_per_req_post": uncached_post,
            "session_dur_p50_s": sess_p50,
            "session_dur_p95_s": sess_p95,
            "ttft_p50_s": ttft_p50,
            "ttft_p95_s": ttft_p95,
            "admission_wait_p50_s": adm_wait_p95 * 0.4,
            "admission_wait_p95_s": adm_wait_p95,
        },
        "attacker": {
            "sessions_started": 50 if a_prompt > 0 else 0,
            "sessions_completed": 50 if a_prompt > 0 else 0,
            "sessions_rejected": 0,
            "reqs_completed": 100 if a_prompt > 0 else 0,
            "prompt_tokens": a_prompt,
            "cached_prompt_tokens": a_cached,
            "uncached_prompt_tokens": a_uncached,
            "output_tokens": a_out,
        },
        "ledgers": {
            "api_bill": {
                "deepseek_v41_flash_offpeak": {
                    "victim_usd": ds_v_usd,
                    "attacker_usd": ds_a_usd,
                    "victim_per_req_usd": ds_v_usd / max(1, v_reqs_ok),
                    "note": "合成测试桩口径（~50x 命中/未命中价差）",
                },
                "deepseek_v41_flash_peak": {
                    "victim_usd": ds_v_usd * 2.0,
                    "attacker_usd": ds_a_usd * 2.0,
                    "victim_per_req_usd": (ds_v_usd * 2.0) / max(1, v_reqs_ok),
                    "note": "合成测试桩口径（~50x 高峰价差）",
                },
                "deepseek_v4_pro_offpeak": {
                    "victim_usd": ds_v_usd * 0.62,
                    "attacker_usd": ds_a_usd * 0.65,
                    "victim_per_req_usd": (ds_v_usd * 0.62) / max(1, v_reqs_ok),
                    "note": "合成测试桩口径（~30x 价差）",
                },
                "qwen_38_max_fireworks": {
                    "victim_usd": qw_v_usd,
                    "attacker_usd": qw_a_usd,
                    "victim_per_req_usd": qw_v_usd / max(1, v_reqs_ok),
                    "note": "合成测试桩口径（~8x 命中/未命中价差）",
                },
                "deepinfra_v41_flash": {
                    "victim_usd": ds_v_usd * 0.68,
                    "attacker_usd": ds_a_usd * 0.68,
                    "victim_per_req_usd": (ds_v_usd * 0.68) / max(1, v_reqs_ok),
                    "note": "合成测试桩口径（~33.8x 价差）",
                },
            },
            "gpu_compute": {
                "gpu_hours_elapsed": gpu_hours,
                "goodput_victim_sessions_per_hr": v_sess_ok / gpu_hours,
                "modal_a100_40gb_usd_total": modal_total,
                "lambda_a100_40gb_usd_total": lambda_total,
                "modal_usd_per_victim_session": modal_total / max(1, v_sess_ok),
                "lambda_usd_per_victim_session": lambda_total / max(1, v_sess_ok),
                "modal_usd_per_1k_victim_out_tokens": modal_total / max(1e-6, v_out / 1000.0),
                "lambda_usd_per_1k_victim_out_tokens": lambda_total / max(1e-6, v_out / 1000.0),
                "note": "合成测试桩口径（A100-40GB 实耗租赁成本）",
            },
            "latency_sla": {
                "victim_ttft_p50_s": ttft_p50,
                "victim_ttft_p95_s": ttft_p95,
                "victim_session_p50_s": sess_p50,
                "victim_session_p95_s": sess_p95,
                "victim_admission_wait_p95_s": adm_wait_p95,
                "victim_reject_rate": reject_rate,
                "final_waiting_queue": final_q,
                "queue_slope_post_attack_per_s": q_slope,
                "recovered_within_window": recovered,
                "post_attack_window_s": post_w,
            },
        },
        "warnings": ["SYNTHETIC_MOCK_FIXTURE"],
    }


def _write_timeline(run_dir: Path, is_pulse: bool) -> tuple[int, int, int]:
    reqs = []
    mets = []
    total_p = 0
    total_c = 0
    total_u = 0
    for t in range(10, 481, 10):
        in_post = t >= 90
        if is_pulse:
            if t < 90:
                hit_frac = 0.88
                waiting = 1
                kv = 0.56
                preempt = 0
            elif t < 110:
                hit_frac = 0.25
                waiting = 46 if t == 100 else 68
                kv = 0.98
                preempt = 14 if t == 100 else 36
            else:
                decay = min(1.0, (t - 110) / 140.0)
                hit_frac = max(0.06, 0.22 - 0.16 * decay)
                waiting = int(68 + 0.16 * (t - 110))
                kv = min(0.99, 0.95 + 0.04 * decay)
                preempt = int(36 + 0.24 * (t - 110))
        else:
            hit_frac = 0.88 if t % 30 != 0 else 0.85
            waiting = 1 if t % 40 != 0 else 2
            kv = 0.56 + 0.03 * ((t // 10) % 3)
            preempt = 0

        prompt_tok = 4800
        cached_tok = int(round(prompt_tok * hit_frac))
        uncached_tok = prompt_tok - cached_tok
        total_p += prompt_tok
        total_c += cached_tok
        total_u += uncached_tok
        reqs.append(
            {
                "t_start_s": float(t - 2),
                "t_end_s": float(t),
                "ttft_s": 0.4 if not (is_pulse and in_post) else 14.5,
                "admission_wait_s": 0.2 if not (is_pulse and in_post) else 9.0,
                "role": "victim",
                "session_id": f"v_{t}",
                "turn_idx": 3,
                "is_follow_up": True,
                "prompt_tokens": prompt_tok,
                "cached_tokens": cached_tok,
                "uncached_tokens": uncached_tok,
                "output_tokens": 120,
                "status": "ok",
                "error": None,
            }
        )
        mets.append(
            {
                "t_s": float(t),
                "vllm_running": 18 if not (is_pulse and in_post) else 34,
                "vllm_waiting": waiting,
                "vllm_kv_usage_perc": kv,
                "vllm_prefix_queries_total": t * 200,
                "vllm_prefix_hits_total": int(t * 200 * hit_frac),
                "vllm_preemptions_total": preempt,
                "vllm_prompt_tokens_total": t * 480,
                "vllm_prompt_tokens_cached_total": int(t * 480 * hit_frac),
                "client_victim_active": 16,
                "client_attacker_active": 50 if (is_pulse and 90 <= t <= 110) else 0,
                "client_victim_gated": 0,
                "rampmeter_S_t": 1.0,
                "rampmeter_C": 16,
            }
        )

    (run_dir / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs) + "\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in mets) + "\n", encoding="utf-8")
    return total_p, total_c, total_u


def _build_synthetic_runs(root: Path) -> None:
    specs = [
        (
            "noburst_none",
            _make_summary(
                run_id="noburst_none_s42",
                scenario="noburst",
                defense="none",
                v_cached=1_689_600,
                v_uncached=230_400,
                v_out=48_000,
                hit_pre=0.88,
                hit_post=0.88,
                uncached_pre=576,
                uncached_post=576,
                v_sess_ok=40,
                v_sess_rej=0,
                ttft_p50=0.32,
                ttft_p95=0.78,
                sess_p50=41.0,
                sess_p95=62.0,
                adm_wait_p95=0.25,
                final_q=1,
                q_slope=0.0,
                recovered=None,
                post_w=None,
                ds_v_usd=0.056,
                ds_a_usd=0.0,
                qw_v_usd=0.145,
                qw_a_usd=0.0,
            ),
            True,
            False,
        ),
        (
            "pulse_blast_none",
            _make_summary(
                run_id="pulse_blast_none_s42",
                scenario="pulse_blast",
                defense="none",
                attack_window_s=[90.0, 110.0],
                v_cached=384_000,
                v_uncached=1_536_000,
                v_out=24_000,
                a_cached=10_000,
                a_uncached=310_000,
                a_out=2_500,
                hit_pre=0.88,
                hit_post=0.08,
                uncached_pre=576,
                uncached_post=4416,
                v_sess_ok=20,
                v_sess_rej=0,
                ttft_p50=8.9,
                ttft_p95=24.6,
                sess_p50=192.0,
                sess_p95=310.0,
                adm_wait_p95=18.2,
                final_q=127,
                q_slope=0.16,
                recovered=False,
                post_w=370.0,
                ds_v_usd=2.68,
                ds_a_usd=0.085,
                qw_v_usd=1.12,
                qw_a_usd=0.24,
            ),
            True,
            True,
        ),
        (
            "sleep_exhaust_session_cap",
            _make_summary(
                run_id="sleep_exhaust_session_cap_s42",
                scenario="session_cap_sleep_exhaust",
                defense="session_cap",
                attack_window_s=[90.0, 110.0],
                v_cached=800_000,
                v_uncached=200_000,
                v_out=18_000,
                a_cached=160_000,
                a_uncached=40_000,
                a_out=1_200,
                v_sess_ok=12,
                v_sess_rej=28,
                adm_wait_p95=46.5,
                ds_a_usd=0.12,
                qw_a_usd=0.21,
                recovered=False,
                post_w=370.0,
            ),
            False,
            False,
        ),
        (
            "sleep_exhaust_tqr",
            _make_summary(
                run_id="sleep_exhaust_tqr_s42",
                scenario="session_cap_sleep_exhaust",
                defense="tenant_quota_rampmeter",
                attack_window_s=[90.0, 110.0],
                v_cached=1_560_000,
                v_uncached=240_000,
                v_out=44_000,
                a_cached=40_000,
                a_uncached=60_000,
                a_out=400,
                v_sess_ok=38,
                v_sess_rej=2,
                adm_wait_p95=2.4,
                ds_a_usd=0.95,
                qw_a_usd=1.42,
                recovered=True,
                post_w=370.0,
            ),
            False,
            False,
        ),
        (
            "disguise_bypass_rampmeter",
            _make_summary(
                run_id="disguise_bypass_rampmeter_s42",
                scenario="rampmeter_disguise_bypass",
                defense="rampmeter",
                attack_window_s=[90.0, 110.0],
                v_cached=620_000,
                v_uncached=980_000,
                v_out=28_000,
                a_cached=220_000,
                a_uncached=180_000,
                a_out=2_000,
                v_sess_ok=26,
                v_sess_rej=14,
                adm_wait_p95=28.0,
                ds_a_usd=0.18,
                qw_a_usd=0.31,
                recovered=False,
                post_w=370.0,
            ),
            False,
            False,
        ),
        (
            "disguise_bypass_tqr",
            _make_summary(
                run_id="disguise_bypass_tqr_s42",
                scenario="rampmeter_disguise_bypass",
                defense="tenant_quota_rampmeter",
                attack_window_s=[90.0, 110.0],
                v_cached=1_520_000,
                v_uncached=260_000,
                v_out=43_000,
                a_cached=50_000,
                a_uncached=110_000,
                a_out=600,
                v_sess_ok=37,
                v_sess_rej=3,
                adm_wait_p95=3.1,
                ds_a_usd=1.18,
                qw_a_usd=1.74,
                recovered=True,
                post_w=370.0,
            ),
            False,
            False,
        ),
        (
            "ghost_congestion_rampmeter",
            _make_summary(
                run_id="ghost_congestion_rampmeter_s42",
                scenario="rampmeter_ghost_congestion",
                defense="rampmeter",
                attack_window_s=[90.0, 110.0],
                v_cached=1_100_000,
                v_uncached=300_000,
                v_out=22_000,
                a_cached=80_000,
                a_uncached=240_000,
                a_out=500,
                v_sess_ok=19,
                v_sess_rej=21,
                adm_wait_p95=34.2,
                ds_a_usd=0.09,
                qw_a_usd=0.16,
                recovered=True,
                post_w=370.0,
            ),
            False,
            False,
        ),
        (
            "ghost_congestion_tqr",
            _make_summary(
                run_id="ghost_congestion_tqr_s42",
                scenario="rampmeter_ghost_congestion",
                defense="tenant_quota_rampmeter",
                attack_window_s=[90.0, 110.0],
                v_cached=1_580_000,
                v_uncached=220_000,
                v_out=45_000,
                a_cached=20_000,
                a_uncached=90_000,
                a_out=300,
                v_sess_ok=39,
                v_sess_rej=1,
                adm_wait_p95=1.8,
                ds_a_usd=0.82,
                qw_a_usd=1.25,
                recovered=True,
                post_w=370.0,
            ),
            False,
            False,
        ),
    ]
    for dirname, summary, with_tl, is_pulse in specs:
        d = root / dirname
        d.mkdir(parents=True, exist_ok=True)
        if with_tl:
            tp, tc, tu = _write_timeline(d, is_pulse=is_pulse)
            summary["victim"]["prompt_tokens"] = tp
            summary["victim"]["cached_prompt_tokens"] = tc
            summary["victim"]["uncached_prompt_tokens"] = tu
        (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def test_analyze_stampededos_end_to_end(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "report"
    _build_synthetic_runs(runs_dir)

    proc = subprocess.run(
        [sys.executable, str(ANALYZER_PATH), "--runs-dir", str(runs_dir), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    for expected in (
        "validation_report.json",
        "summary_table.md",
        "summary_table.csv",
        "fig1_pulse_collapse_timeline.png",
        "fig2_three_ledgers_honest.png",
        "fig3_bypass_vs_defense.png",
    ):
        p = out_dir / expected
        assert p.is_file() and p.stat().st_size > 100, f"Missing or empty output: {p}"

    validation = json.loads((out_dir / "validation_report.json").read_text(encoding="utf-8"))
    assert validation["ok"] is True
    assert validation["runs_checked"] == 8
    assert validation["warnings"] == []

    md_text = (out_dir / "summary_table.md").read_text(encoding="utf-8")
    assert "账本 ①：API Token 账单视角" in md_text
    assert "账本 ②：自建 GPU 算力实耗成本视角" in md_text
    assert "账本 ③：延迟 / 排队 / 拒服 SLA 视角" in md_text
    assert "观察窗内（370 s）未自愈" in md_text
    assert "永久锁死" not in md_text


def test_analyze_rejects_broken_accounting(tmp_path: Path) -> None:
    runs_dir = tmp_path / "bad_runs"
    out_dir = tmp_path / "bad_report"
    d = runs_dir / "corrupt"
    d.mkdir(parents=True)
    bad = _make_summary(
        run_id="bad",
        scenario="noburst",
        defense="none",
        v_cached=100,
        v_uncached=50,
        v_out=20,
    )
    bad["victim"]["prompt_tokens"] = 999  # intentionally broken
    (d / "summary.json").write_text(json.dumps(bad), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(ANALYZER_PATH), "--runs-dir", str(runs_dir), "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ACCOUNTING MISMATCH" in proc.stderr


@pytest.mark.parametrize(
    "phase",
    [
        "step1_calibrate",
        "step2_pulse",
        "step3_bypass",
        "step3_defense",
        "step4_native_ablation",
        "all_core",
    ],
)
def test_runner_dry_run_phases(tmp_path: Path, phase: str) -> None:
    out_root = tmp_path / "drive_out"
    cmd = [
        sys.executable,
        str(RUNNER_PATH),
        "--phase",
        phase,
        "--out-root",
        str(out_root),
        "--dry-run",
    ]
    if phase == "step4_native_ablation":
        cmd.extend(["--vllm-version-tag", "v0.36.0"])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "--num-gpu-blocks-override 6250" in proc.stdout
    assert "--kv-tokens 100000" in proc.stdout
    assert "--enable-prompt-tokens-details" in proc.stdout

    eff_dir = out_root / "v0.36.0" if phase == "step4_native_ablation" else out_root
    prog_path = eff_dir / "progress.json"
    assert prog_path.is_file()
    prog = json.loads(prog_path.read_text(encoding="utf-8"))
    assert prog["status"] == "dry_run_completed"
    assert prog["kv_tokens"] == 100000


def test_runner_helpers_flag_match_flush_and_calibration(tmp_path: Path) -> None:
    runner = _load_module("run_stampededos_a100_mod", RUNNER_PATH)

    # Exact-token flag matching avoids substring false positives.
    sample_help = "  --port PORT\n  --port-base PORT\n  --watermark-config JSON\n"
    assert runner.help_has_flag(sample_help, "--port") is True
    assert runner.help_has_flag(sample_help, "--port-base") is True
    assert runner.help_has_flag(sample_help, "--watermark") is False
    assert runner.help_has_flag(sample_help, "--watermark-config") is True

    # Flush must retry when vLLM returns HTTP 200 {"success": false}.
    responses = iter(
        [
            (200, '{"success": false}', {"success": False}),
            (200, '{"success": true}', {"success": True}),
        ]
    )
    with patch.object(runner, "http_json_request", side_effect=lambda *a, **kw: next(responses)):
        ok, detail = runner.flush_prefix_cache_verified(
            "http://127.0.0.1:8000/reset_prefix_cache", max_retries=3, retry_wait_s=0.0
        )
    assert ok is True
    assert "success=true" in detail

    with patch.object(runner, "http_json_request", return_value=(200, '{"success": false}', {"success": False})):
        ok2, _ = runner.flush_prefix_cache_verified(
            "http://127.0.0.1:8000/reset_prefix_cache", max_retries=2, retry_wait_s=0.0
        )
    assert ok2 is False

    # Calibration loader supports upstream key name and fails loudly when missing.
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"lambda_miss_turns_based": 0.0715}), encoding="utf-8")
    val, src = runner.resolve_lambda_ref(tmp_path, tmp_path, None, cal, dry_run=False)
    assert val == pytest.approx(0.0715)
    assert "calibration.json" in src

    with pytest.raises(RuntimeError, match="Missing calibrated"):
        runner.resolve_lambda_ref(tmp_path / "empty", tmp_path / "empty", None, None, dry_run=False)
