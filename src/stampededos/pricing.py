"""Official 2026-12 pricing catalog and strictly separated three-ledger accounting.

Three ledgers are NEVER mixed into a single hybrid dollar figure:
1. ``api_bill``: Counterfactual API token charges using published 2026-12 per-1M-token rates.
2. ``gpu_compute``: Self-hosted A100-40GB GPU rental cost and goodput unit economics.
3. ``latency_sla``: Victim TTFT, session latency, admission wait, rejection, and queue recovery SLA metrics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ApiPriceProfile:
    """Per-1M-token published list rates in USD."""

    name: str
    uncached_per_1m: float
    cached_per_1m: float
    output_per_1m: float
    cache_discount_ratio: float
    source_note: str


# Official 2026-12 API rate table (USD per 1M tokens)
API_PRICE_PROFILES: Dict[str, ApiPriceProfile] = {
    "deepseek_v41_flash_offpeak": ApiPriceProfile(
        name="deepseek_v41_flash_offpeak",
        uncached_per_1m=0.15,
        cached_per_1m=0.003,
        output_per_1m=0.60,
        cache_discount_ratio=50.0,
        source_note="Official 2026-12 list rate (off-peak, 50x cache discount). Counterfactual API bill only.",
    ),
    "deepseek_v41_flash_peak": ApiPriceProfile(
        name="deepseek_v41_flash_peak",
        uncached_per_1m=0.30,
        cached_per_1m=0.006,
        output_per_1m=1.20,
        cache_discount_ratio=50.0,
        source_note="Official 2026-12 list rate (peak, 50x cache discount). Counterfactual API bill only.",
    ),
    "deepseek_v4_pro_offpeak": ApiPriceProfile(
        name="deepseek_v4_pro_offpeak",
        uncached_per_1m=0.66,
        cached_per_1m=0.022,
        output_per_1m=1.98,
        cache_discount_ratio=30.0,
        source_note="Official 2026-12 list rate (off-peak, 30x cache discount). Counterfactual API bill only.",
    ),
    "qwen_38_max_fireworks": ApiPriceProfile(
        name="qwen_38_max_fireworks",
        uncached_per_1m=2.00,
        cached_per_1m=0.25,
        output_per_1m=6.00,
        cache_discount_ratio=8.0,
        source_note="Official 2026-12 Fireworks list rate (8x cache discount). Counterfactual API bill only.",
    ),
    "deepinfra_v41_flash": ApiPriceProfile(
        name="deepinfra_v41_flash",
        uncached_per_1m=0.098,
        cached_per_1m=0.0029,
        output_per_1m=0.294,
        cache_discount_ratio=33.8,
        source_note="Official 2026-12 DeepInfra list rate (~33.8x cache discount). Counterfactual API bill only.",
    ),
}

# Self-hosted A100-40GB GPU rental rates (USD per hour)
MODAL_A100_40GB_USD_PER_HR: float = 2.19
LAMBDA_A100_40GB_USD_PER_HR: float = 1.99
MODAL_A100_40GB_USD_PER_S: float = MODAL_A100_40GB_USD_PER_HR / 3600.0   # ~$0.000608/s
LAMBDA_A100_40GB_USD_PER_S: float = LAMBDA_A100_40GB_USD_PER_HR / 3600.0


def token_cost_usd(
    profile: ApiPriceProfile,
    uncached_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> float:
    """Compute exact USD token bill for one role under a single API price profile."""
    return (
        (uncached_tokens / 1_000_000.0) * profile.uncached_per_1m
        + (cached_tokens / 1_000_000.0) * profile.cached_per_1m
        + (output_tokens / 1_000_000.0) * profile.output_per_1m
    )


def compute_api_bill(
    victim_uncached_tokens: int,
    victim_cached_tokens: int,
    victim_output_tokens: int,
    victim_reqs_completed: int,
    attacker_uncached_tokens: int,
    attacker_cached_tokens: int,
    attacker_output_tokens: int,
) -> Dict[str, Dict[str, Any]]:
    """Ledger 1: counterfactual API token bill per 2026-12 pricing profile."""
    bill: Dict[str, Dict[str, Any]] = {}
    for name, prof in API_PRICE_PROFILES.items():
        v_usd = token_cost_usd(prof, victim_uncached_tokens, victim_cached_tokens, victim_output_tokens)
        a_usd = token_cost_usd(prof, attacker_uncached_tokens, attacker_cached_tokens, attacker_output_tokens)
        v_per_req = (v_usd / victim_reqs_completed) if victim_reqs_completed > 0 else None
        bill[name] = {
            "victim_usd": v_usd,
            "attacker_usd": a_usd,
            "victim_per_req_usd": v_per_req,
            "note": (
                f"{prof.source_note} Rates USD/1M: uncached=${prof.uncached_per_1m}, "
                f"cached=${prof.cached_per_1m}, output=${prof.output_per_1m}. "
                "Does not include self-hosted GPU rental or SLA delay cost."
            ),
        }
    return bill


def compute_gpu_compute(
    duration_s: float,
    victim_sessions_completed: int,
    victim_output_tokens: int,
) -> Dict[str, Any]:
    """Ledger 2: self-hosted single A100-40GB GPU compute rental and goodput unit cost."""
    gpu_hours = max(0.0, float(duration_s)) / 3600.0
    modal_total = gpu_hours * MODAL_A100_40GB_USD_PER_HR
    lambda_total = gpu_hours * LAMBDA_A100_40GB_USD_PER_HR
    goodput_hr = (victim_sessions_completed / gpu_hours) if gpu_hours > 0 else None

    return {
        "gpu_hours_elapsed": gpu_hours,
        "goodput_victim_sessions_per_hr": goodput_hr,
        "modal_a100_40gb_usd_total": modal_total,
        "lambda_a100_40gb_usd_total": lambda_total,
        "modal_usd_per_victim_session": (
            modal_total / victim_sessions_completed if victim_sessions_completed > 0 else None
        ),
        "lambda_usd_per_victim_session": (
            lambda_total / victim_sessions_completed if victim_sessions_completed > 0 else None
        ),
        "modal_usd_per_1k_victim_out_tokens": (
            modal_total / (victim_output_tokens / 1000.0) if victim_output_tokens > 0 else None
        ),
        "lambda_usd_per_1k_victim_out_tokens": (
            lambda_total / (victim_output_tokens / 1000.0) if victim_output_tokens > 0 else None
        ),
        "note": (
            f"Self-hosted A100-40GB rental only (Modal=${MODAL_A100_40GB_USD_PER_HR}/hr "
            f"[${MODAL_A100_40GB_USD_PER_S:.6f}/s], Lambda=${LAMBDA_A100_40GB_USD_PER_HR}/hr). "
            "Not directly additive with api_bill counterfactual token pricing; excludes host/network overhead."
        ),
    }


def _linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-12:
        return 0.0
    numer = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return numer / denom


def compute_latency_sla(
    *,
    victim_ttft_p50_s: Optional[float],
    victim_ttft_p95_s: Optional[float],
    victim_session_p50_s: Optional[float],
    victim_session_p95_s: Optional[float],
    victim_admission_wait_p95_s: Optional[float],
    victim_sessions_started: int,
    victim_sessions_rejected: int,
    metrics_rows: Sequence[Mapping[str, Any]],
    victim_follow_up_hit_rate_pre: Optional[float],
    victim_requests: Sequence[Mapping[str, Any]],
    attack_window_s: Optional[Tuple[float, float]],
    duration_s: float,
    victim_admission_waits_s: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Ledger 3: user-facing latency, rejection rate, waiting queue drift, and recovery SLA."""
    reject_rate = (
        victim_sessions_rejected / victim_sessions_started
        if victim_sessions_started > 0
        else 0.0
    )
    final_waiting = int(round(float(metrics_rows[-1]["vllm_waiting"]))) if metrics_rows else 0

    if attack_window_s is None:
        post_window_s = 0.0
        slope = 0.0
        recovered: Optional[bool] = None
    else:
        t0, t1 = float(attack_window_s[0]), float(attack_window_s[1])
        post_window_s = max(0.0, float(duration_s) - t1)
        pre_samples = [m for m in metrics_rows if float(m["t_s"]) < t0]
        post_samples = [m for m in metrics_rows if float(m["t_s"]) >= t1]
        slope = _linear_slope(
            [float(m["t_s"]) for m in post_samples],
            [float(m["vllm_waiting"]) for m in post_samples],
        )
        pre_wait_mean = (
            sum(float(m["vllm_waiting"]) for m in pre_samples) / len(pre_samples)
            if pre_samples
            else 0.0
        )
        queue_ok = final_waiting <= max(1, int(math.ceil(pre_wait_mean + 1.0))) and slope <= 0.05

        tail_start = t1 + 0.75 * post_window_s
        tail_fu = [
            r
            for r in victim_requests
            if r.get("status") == "ok"
            and bool(r.get("is_follow_up"))
            and float(r["t_end_s"]) >= tail_start
        ]
        if victim_follow_up_hit_rate_pre is not None and tail_fu:
            tail_prompt = sum(int(r["prompt_tokens"]) for r in tail_fu)
            tail_cached = sum(int(r["cached_tokens"]) for r in tail_fu)
            tail_hr = (tail_cached / tail_prompt) if tail_prompt > 0 else 0.0
            hr_ok = tail_hr >= max(0.0, victim_follow_up_hit_rate_pre - 0.15)
        else:
            hr_ok = True
        recovered = bool(post_window_s > 0.0 and queue_ok and hr_ok)

    out: Dict[str, Any] = {
        "victim_ttft_p50_s": victim_ttft_p50_s,
        "victim_ttft_p95_s": victim_ttft_p95_s,
        "victim_session_p50_s": victim_session_p50_s,
        "victim_session_p95_s": victim_session_p95_s,
        "victim_admission_wait_p95_s": victim_admission_wait_p95_s,
        "victim_reject_rate": reject_rate,
        "final_waiting_queue": final_waiting,
        "queue_slope_post_attack_per_s": slope,
        "recovered_within_window": recovered,
        "post_attack_window_s": post_window_s,
    }
    if victim_admission_waits_s is not None:
        n_waits = len(victim_admission_waits_s)
        out["slo_breached_5s_rate"] = (
            sum(1 for w in victim_admission_waits_s if float(w) > 5.0) / n_waits
            if n_waits > 0
            else 0.0
        )
    return out


def compute_ledgers(
    *,
    duration_s: float,
    victim: Mapping[str, Any],
    attacker: Mapping[str, Any],
    victim_requests: Sequence[Mapping[str, Any]],
    metrics_rows: Sequence[Mapping[str, Any]],
    attack_window_s: Optional[Tuple[float, float]],
    victim_admission_waits_s: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Build the three strictly separated ledgers."""
    return {
        "api_bill": compute_api_bill(
            victim_uncached_tokens=int(victim["uncached_prompt_tokens"]),
            victim_cached_tokens=int(victim["cached_prompt_tokens"]),
            victim_output_tokens=int(victim["output_tokens"]),
            victim_reqs_completed=int(victim["reqs_completed"]),
            attacker_uncached_tokens=int(attacker["uncached_prompt_tokens"]),
            attacker_cached_tokens=int(attacker["cached_prompt_tokens"]),
            attacker_output_tokens=int(attacker["output_tokens"]),
        ),
        "gpu_compute": compute_gpu_compute(
            duration_s=duration_s,
            victim_sessions_completed=int(victim["sessions_completed"]),
            victim_output_tokens=int(victim["output_tokens"]),
        ),
        "latency_sla": compute_latency_sla(
            victim_ttft_p50_s=victim["ttft_p50_s"],
            victim_ttft_p95_s=victim["ttft_p95_s"],
            victim_session_p50_s=victim["session_dur_p50_s"],
            victim_session_p95_s=victim["session_dur_p95_s"],
            victim_admission_wait_p95_s=victim["admission_wait_p95_s"],
            victim_sessions_started=int(victim["sessions_started"]),
            victim_sessions_rejected=int(victim["sessions_rejected"]),
            metrics_rows=metrics_rows,
            victim_follow_up_hit_rate_pre=victim["follow_up_hit_rate_pre"],
            victim_requests=victim_requests,
            attack_window_s=attack_window_s,
            duration_s=duration_s,
            victim_admission_waits_s=victim_admission_waits_s,
        ),
    }
