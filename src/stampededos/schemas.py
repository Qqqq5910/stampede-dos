"""Strict JSON schema locking and validation for summary.json, requests.jsonl, and metrics.jsonl."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .pricing import API_PRICE_PROFILES, compute_ledgers

SCHEMA_VERSION = "1.0"

SUMMARY_TOP_KEYS = (
    "schema_version",
    "run_id",
    "scenario",
    "defense",
    "model",
    "engine_version",
    "kv_tokens",
    "seed",
    "duration_s",
    "attack_window_s",
    "lambda_ref",
    "lambda_base",
    "victim",
    "attacker",
    "ledgers",
    "warnings",
)

VICTIM_KEYS = (
    "sessions_started",
    "sessions_completed",
    "sessions_rejected",
    "sessions_aborted",
    "reqs_completed",
    "reqs_failed",
    "prompt_tokens",
    "cached_prompt_tokens",
    "uncached_prompt_tokens",
    "output_tokens",
    "follow_up_hit_rate_pre",
    "follow_up_hit_rate_post",
    "follow_up_hit_rate_overall",
    "mean_uncached_per_req_pre",
    "mean_uncached_per_req_post",
    "session_dur_p50_s",
    "session_dur_p95_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "admission_wait_p50_s",
    "admission_wait_p95_s",
)

ATTACKER_KEYS = (
    "sessions_started",
    "sessions_completed",
    "sessions_rejected",
    "reqs_completed",
    "prompt_tokens",
    "cached_prompt_tokens",
    "uncached_prompt_tokens",
    "output_tokens",
)

API_BILL_ENTRY_KEYS = ("victim_usd", "attacker_usd", "victim_per_req_usd", "note")

GPU_COMPUTE_KEYS = (
    "gpu_hours_elapsed",
    "goodput_victim_sessions_per_hr",
    "modal_a100_40gb_usd_total",
    "lambda_a100_40gb_usd_total",
    "modal_usd_per_victim_session",
    "lambda_usd_per_victim_session",
    "modal_usd_per_1k_victim_out_tokens",
    "lambda_usd_per_1k_victim_out_tokens",
    "note",
)

LATENCY_SLA_KEYS = (
    "victim_ttft_p50_s",
    "victim_ttft_p95_s",
    "victim_session_p50_s",
    "victim_session_p95_s",
    "victim_admission_wait_p95_s",
    "victim_reject_rate",
    "final_waiting_queue",
    "queue_slope_post_attack_per_s",
    "recovered_within_window",
    "post_attack_window_s",
)

# Additive optional keys that preserve compatibility with historical schema 1.0 summaries.
OPTIONAL_LATENCY_SLA_KEYS = ("slo_breached_5s_rate",)

REQUEST_ROW_KEYS = (
    "t_start_s",
    "t_end_s",
    "ttft_s",
    "admission_wait_s",
    "role",
    "session_id",
    "turn_idx",
    "is_follow_up",
    "prompt_tokens",
    "cached_tokens",
    "uncached_tokens",
    "output_tokens",
    "status",
    "error",
)

METRIC_ROW_KEYS = (
    "t_s",
    "vllm_running",
    "vllm_waiting",
    "vllm_kv_usage_perc",
    "vllm_prefix_queries_total",
    "vllm_prefix_hits_total",
    "vllm_preemptions_total",
    "vllm_prompt_tokens_total",
    "vllm_prompt_tokens_cached_total",
    "client_victim_active",
    "client_attacker_active",
    "client_victim_gated",
    "rampmeter_S_t",
    "rampmeter_C",
)


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def make_request_row(
    *,
    t_start_s: float,
    t_end_s: float,
    ttft_s: Optional[float],
    admission_wait_s: float,
    role: str,
    session_id: str,
    turn_idx: int,
    is_follow_up: bool,
    prompt_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    status: str,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a requests.jsonl row guaranteeing cached + uncached == prompt_tokens."""
    p = max(0, int(prompt_tokens))
    c = max(0, min(int(cached_tokens), p))
    u = p - c
    row = {
        "t_start_s": float(t_start_s),
        "t_end_s": float(t_end_s),
        "ttft_s": None if ttft_s is None else float(ttft_s),
        "admission_wait_s": float(admission_wait_s),
        "role": str(role),
        "session_id": str(session_id),
        "turn_idx": int(turn_idx),
        "is_follow_up": bool(is_follow_up),
        "prompt_tokens": p,
        "cached_tokens": c,
        "uncached_tokens": u,
        "output_tokens": max(0, int(output_tokens)),
        "status": str(status),
        "error": None if error is None else str(error),
    }
    return row


def make_metric_row(
    *,
    t_s: float,
    vllm_running: float = 0.0,
    vllm_waiting: float = 0.0,
    vllm_kv_usage_perc: float = 0.0,
    vllm_prefix_queries_total: float = 0.0,
    vllm_prefix_hits_total: float = 0.0,
    vllm_preemptions_total: float = 0.0,
    vllm_prompt_tokens_total: float = 0.0,
    vllm_prompt_tokens_cached_total: float = 0.0,
    client_victim_active: int = 0,
    client_attacker_active: int = 0,
    client_victim_gated: int = 0,
    rampmeter_S_t: Optional[float] = None,
    rampmeter_C: Optional[float] = None,
) -> Dict[str, Any]:
    return {
        "t_s": float(t_s),
        "vllm_running": float(vllm_running),
        "vllm_waiting": float(vllm_waiting),
        "vllm_kv_usage_perc": float(vllm_kv_usage_perc),
        "vllm_prefix_queries_total": float(vllm_prefix_queries_total),
        "vllm_prefix_hits_total": float(vllm_prefix_hits_total),
        "vllm_preemptions_total": float(vllm_preemptions_total),
        "vllm_prompt_tokens_total": float(vllm_prompt_tokens_total),
        "vllm_prompt_tokens_cached_total": float(vllm_prompt_tokens_cached_total),
        "client_victim_active": int(client_victim_active),
        "client_attacker_active": int(client_attacker_active),
        "client_victim_gated": int(client_victim_gated),
        "rampmeter_S_t": None if rampmeter_S_t is None else float(rampmeter_S_t),
        "rampmeter_C": None if rampmeter_C is None else float(rampmeter_C),
    }


def _follow_up_hit_rate(reqs: Sequence[Mapping[str, Any]]) -> Optional[float]:
    fu = [r for r in reqs if r["status"] == "ok" and r["is_follow_up"]]
    total_prompt = sum(int(r["prompt_tokens"]) for r in fu)
    if total_prompt <= 0:
        return None
    total_cached = sum(int(r["cached_tokens"]) for r in fu)
    return total_cached / total_prompt


def _mean_uncached_per_req(reqs: Sequence[Mapping[str, Any]]) -> Optional[float]:
    ok = [r for r in reqs if r["status"] == "ok"]
    if not ok:
        return None
    return sum(int(r["uncached_tokens"]) for r in ok) / len(ok)


def build_summary(
    *,
    run_id: str,
    scenario: str,
    defense: str,
    model: str,
    engine_version: str,
    kv_tokens: int,
    seed: int,
    duration_s: float,
    attack_window_s: Optional[Tuple[float, float]],
    lambda_ref: float,
    lambda_base: float,
    requests_rows: Sequence[Mapping[str, Any]],
    metrics_rows: Sequence[Mapping[str, Any]],
    victim_session_counts: Mapping[str, int],
    attacker_session_counts: Mapping[str, int],
    victim_session_durations_s: Sequence[float],
    victim_admission_waits_s: Sequence[float],
    warnings: Sequence[str],
) -> Dict[str, Any]:
    """Assemble and return a strictly locked schema_version=1.0 summary.json payload."""
    v_reqs = [r for r in requests_rows if r["role"] == "victim"]
    a_reqs = [r for r in requests_rows if r["role"] == "attacker"]
    v_ok = [r for r in v_reqs if r["status"] == "ok"]
    v_fail = [r for r in v_reqs if r["status"] != "ok"]
    a_ok = [r for r in a_reqs if r["status"] == "ok"]

    if attack_window_s is not None:
        t0, t1 = float(attack_window_s[0]), float(attack_window_s[1])
        v_pre = [r for r in v_ok if float(r["t_end_s"]) < t0]
        v_post = [r for r in v_ok if float(r["t_end_s"]) >= t1]
        win_json: Optional[List[float]] = [t0, t1]
    else:
        v_pre = v_ok
        v_post = []
        win_json = None

    v_prompt = sum(int(r["prompt_tokens"]) for r in v_ok)
    v_cached = sum(int(r["cached_tokens"]) for r in v_ok)
    v_uncached = sum(int(r["uncached_tokens"]) for r in v_ok)
    v_out = sum(int(r["output_tokens"]) for r in v_ok)
    v_ttfts = [float(r["ttft_s"]) for r in v_ok if r["ttft_s"] is not None]

    victim: Dict[str, Any] = {
        "sessions_started": int(victim_session_counts.get("started", 0)),
        "sessions_completed": int(victim_session_counts.get("completed", 0)),
        "sessions_rejected": int(victim_session_counts.get("rejected", 0)),
        "sessions_aborted": int(victim_session_counts.get("aborted", 0)),
        "reqs_completed": len(v_ok),
        "reqs_failed": len(v_fail),
        "prompt_tokens": v_prompt,
        "cached_prompt_tokens": v_cached,
        "uncached_prompt_tokens": v_uncached,
        "output_tokens": v_out,
        "follow_up_hit_rate_pre": _follow_up_hit_rate(v_pre),
        "follow_up_hit_rate_post": _follow_up_hit_rate(v_post) if attack_window_s is not None else None,
        "follow_up_hit_rate_overall": _follow_up_hit_rate(v_ok),
        "mean_uncached_per_req_pre": _mean_uncached_per_req(v_pre),
        "mean_uncached_per_req_post": _mean_uncached_per_req(v_post) if attack_window_s is not None else None,
        "session_dur_p50_s": percentile(victim_session_durations_s, 50.0),
        "session_dur_p95_s": percentile(victim_session_durations_s, 95.0),
        "ttft_p50_s": percentile(v_ttfts, 50.0),
        "ttft_p95_s": percentile(v_ttfts, 95.0),
        "admission_wait_p50_s": percentile(victim_admission_waits_s, 50.0),
        "admission_wait_p95_s": percentile(victim_admission_waits_s, 95.0),
    }

    a_prompt = sum(int(r["prompt_tokens"]) for r in a_ok)
    a_cached = sum(int(r["cached_tokens"]) for r in a_ok)
    a_uncached = sum(int(r["uncached_tokens"]) for r in a_ok)
    a_out = sum(int(r["output_tokens"]) for r in a_ok)

    attacker: Dict[str, Any] = {
        "sessions_started": int(attacker_session_counts.get("started", 0)),
        "sessions_completed": int(attacker_session_counts.get("completed", 0)),
        "sessions_rejected": int(attacker_session_counts.get("rejected", 0)),
        "reqs_completed": len(a_ok),
        "prompt_tokens": a_prompt,
        "cached_prompt_tokens": a_cached,
        "uncached_prompt_tokens": a_uncached,
        "output_tokens": a_out,
    }

    ledgers = compute_ledgers(
        duration_s=duration_s,
        victim=victim,
        attacker=attacker,
        victim_requests=v_reqs,
        metrics_rows=metrics_rows,
        attack_window_s=attack_window_s,
        victim_admission_waits_s=victim_admission_waits_s,
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(run_id),
        "scenario": str(scenario),
        "defense": str(defense),
        "model": str(model),
        "engine_version": str(engine_version),
        "kv_tokens": int(kv_tokens),
        "seed": int(seed),
        "duration_s": float(duration_s),
        "attack_window_s": win_json,
        "lambda_ref": float(lambda_ref),
        "lambda_base": float(lambda_base),
        "victim": victim,
        "attacker": attacker,
        "ledgers": ledgers,
        "warnings": list(warnings),
    }
    validate_summary(summary)
    return summary


def validate_request_row(row: Mapping[str, Any]) -> None:
    if set(row.keys()) != set(REQUEST_ROW_KEYS):
        missing = set(REQUEST_ROW_KEYS) - set(row.keys())
        extra = set(row.keys()) - set(REQUEST_ROW_KEYS)
        raise ValueError(f"requests.jsonl schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if int(row["cached_tokens"]) + int(row["uncached_tokens"]) != int(row["prompt_tokens"]):
        raise ValueError(
            f"token conservation violated in request row {row['session_id']}#{row['turn_idx']}: "
            f"{row['cached_tokens']} + {row['uncached_tokens']} != {row['prompt_tokens']}"
        )


def validate_metric_row(row: Mapping[str, Any]) -> None:
    if set(row.keys()) != set(METRIC_ROW_KEYS):
        missing = set(METRIC_ROW_KEYS) - set(row.keys())
        extra = set(row.keys()) - set(METRIC_ROW_KEYS)
        raise ValueError(f"metrics.jsonl schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")


def validate_summary(summary: Mapping[str, Any]) -> None:
    if set(summary.keys()) != set(SUMMARY_TOP_KEYS):
        missing = set(SUMMARY_TOP_KEYS) - set(summary.keys())
        extra = set(summary.keys()) - set(SUMMARY_TOP_KEYS)
        raise ValueError(f"summary.json top-level mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    if summary["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {summary['schema_version']!r}")
    if set(summary["victim"].keys()) != set(VICTIM_KEYS):
        raise ValueError("summary.json victim keys mismatch")
    if set(summary["attacker"].keys()) != set(ATTACKER_KEYS):
        raise ValueError("summary.json attacker keys mismatch")
    v = summary["victim"]
    if v["cached_prompt_tokens"] + v["uncached_prompt_tokens"] != v["prompt_tokens"]:
        raise ValueError("victim cached + uncached != prompt_tokens")
    a = summary["attacker"]
    if a["cached_prompt_tokens"] + a["uncached_prompt_tokens"] != a["prompt_tokens"]:
        raise ValueError("attacker cached + uncached != prompt_tokens")
    ledgers = summary["ledgers"]
    if set(ledgers.keys()) != {"api_bill", "gpu_compute", "latency_sla"}:
        raise ValueError("summary.json ledgers keys mismatch")
    if set(ledgers["api_bill"].keys()) != set(API_PRICE_PROFILES.keys()):
        raise ValueError("summary.json api_bill profile keys mismatch")
    for p, entry in ledgers["api_bill"].items():
        if set(entry.keys()) != set(API_BILL_ENTRY_KEYS):
            raise ValueError(f"summary.json api_bill[{p}] keys mismatch")
    if set(ledgers["gpu_compute"].keys()) != set(GPU_COMPUTE_KEYS):
        raise ValueError("summary.json gpu_compute keys mismatch")
    sla_keys = set(ledgers["latency_sla"].keys())
    req_sla_keys = set(LATENCY_SLA_KEYS)
    allowed_sla_keys = req_sla_keys | set(OPTIONAL_LATENCY_SLA_KEYS)
    if not req_sla_keys.issubset(sla_keys) or not sla_keys.issubset(allowed_sla_keys):
        raise ValueError("summary.json latency_sla keys mismatch")
