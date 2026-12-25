"""CLI entrypoint and async benchmark runner for StampedeDoS."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import aiohttp
import yaml

from .client import MetricsPoller, reset_prefix_cache, send_completion_stream
from .defenses import DEFENSE_NAMES, BaseDefense, build_defense
from .schemas import (
    build_summary,
    make_request_row,
    validate_request_row,
    validate_summary,
)
from .workload import (
    SCENARIO_NAMES,
    PromptBuilder,
    ScenarioPlan,
    SessionSpec,
    build_scenario_plan,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "qwen3_4b_a100_100k.yaml"


def load_config(path: Optional[Path]) -> Dict[str, Any]:
    if path is None:
        if DEFAULT_CONFIG_PATH.is_file():
            path = DEFAULT_CONFIG_PATH
        else:
            return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class RunConfig:
    scenario: str
    defense: str
    base_url: str
    metrics_url: Optional[str]
    reset_cache_url: Optional[str]
    no_reset: bool
    out_dir: Path
    duration_s: float
    lambda_ref: float
    lambda_mult: float
    model: str
    engine_version: str
    kv_tokens: int
    seed: int
    n_cap: int
    cap_policy: str
    admission_timeout_s: float
    prompt_mode: str
    ignore_eos: bool
    temperature: float
    request_timeout_s: float
    poll_interval_s: float
    attack_start_s: Optional[float]
    attack_duration_s: Optional[float]
    attack_sessions: Optional[int]
    attacker_tenant_mode: Optional[str]
    dry_run: bool
    run_id: str
    yaml_cfg: Dict[str, Any]
    pulse_prompt_tokens: Optional[int] = None


async def _run_calibration(
    rc: RunConfig,
    http: aiohttp.ClientSession,
    defense: BaseDefense,
    poller: MetricsPoller,
    now_fn,
    requests_rows: List[Dict[str, Any]],
    warnings: List[str],
) -> Tuple[Dict[str, Any], Dict[str, int], List[float], List[float]]:
    cal_cfg = rc.yaml_cfg.get("calibration", {})
    concurrencies = [int(x) for x in cal_cfg.get("concurrencies", [1, 2, 4, 8])]
    reqs_per_level = int(cal_cfg.get("probe_requests_per_level", 8))
    prompt_tok = int(cal_cfg.get("prompt_tokens", 2000))
    decode_tok = int(cal_cfg.get("decode_tokens", 100))
    headroom = float(cal_cfg.get("headroom_factor", 0.85))
    mean_turns = float(rc.yaml_cfg.get("victim", {}).get("mean_turns", 15.0))
    builder = PromptBuilder(rc.seed, prompt_mode=rc.prompt_mode)
    url = rc.base_url.rstrip("/") + "/v1/completions"

    level_results: List[Dict[str, Any]] = []
    started = 0
    completed = 0
    rejected = 0
    aborted = 0
    durations: List[float] = []
    waits: List[float] = []
    idx_counter = 0

    for conc in concurrencies:
        sem = asyncio.Semaphore(conc)
        t_level_start = now_fn()
        level_prompt = 0
        level_out = 0
        level_ok = 0

        async def _probe(local_idx: int) -> None:
            nonlocal started, completed, aborted, level_prompt, level_out, level_ok
            async with sem:
                spec = SessionSpec(
                    session_id=f"cal-c{conc}-{local_idx:04d}",
                    role="victim",
                    tenant_id="tenant-victim",
                    idx=local_idx,
                    arrival_s=now_fn(),
                    n_turns=1,
                    initial_prompt_tokens=prompt_tok,
                    append_tokens_per_turn=(),
                    decode_tokens_per_turn=(decode_tok,),
                    tool_times_s=(),
                    tag="probe",
                )
                started += 1
                admitted, wait_s, reason = await defense.acquire(
                    spec.session_id, spec.tenant_id, spec.role, prompt_tok
                )
                waits.append(wait_s)
                if not admitted:
                    aborted += 1
                    return
                try:
                    t0 = now_fn()
                    prompt = builder.initial_prompt(spec)
                    res = await send_completion_stream(
                        http,
                        url=url,
                        model=rc.model,
                        prompt=prompt,
                        prompt_tokens_est=builder.estimate_len(prompt),
                        max_tokens=decode_tok,
                        temperature=rc.temperature,
                        ignore_eos=rc.ignore_eos,
                        timeout_s=rc.request_timeout_s,
                        now_fn=now_fn,
                    )
                    defense.on_turn_end(spec.session_id, res.prompt_tokens, res.output_tokens)
                    for w in res.warnings:
                        if w not in warnings:
                            warnings.append(w)
                    row = make_request_row(
                        t_start_s=res.t_start_s,
                        t_end_s=res.t_end_s,
                        ttft_s=res.ttft_s,
                        admission_wait_s=wait_s,
                        role="victim",
                        session_id=spec.session_id,
                        turn_idx=0,
                        is_follow_up=False,
                        prompt_tokens=res.prompt_tokens,
                        cached_tokens=res.cached_tokens,
                        output_tokens=res.output_tokens,
                        status=res.status,
                        error=res.error,
                    )
                    validate_request_row(row)
                    requests_rows.append(row)
                    if res.ok:
                        completed += 1
                        level_ok += 1
                        level_prompt += res.prompt_tokens
                        level_out += res.output_tokens
                        durations.append(now_fn() - t0)
                    else:
                        aborted += 1
                finally:
                    defense.release(spec.session_id)

        tasks = []
        for _ in range(reqs_per_level):
            idx_counter += 1
            tasks.append(asyncio.create_task(_probe(idx_counter)))
        await asyncio.gather(*tasks)
        elapsed = max(1e-6, now_fn() - t_level_start)
        prefill_tps = level_prompt / elapsed
        req_per_s = level_ok / elapsed
        level_results.append({
            "concurrency": conc,
            "requests_ok": level_ok,
            "elapsed_s": elapsed,
            "prompt_tokens": level_prompt,
            "output_tokens": level_out,
            "prefill_tok_per_s": prefill_tps,
            "req_per_s": req_per_s,
        })

    best = max(level_results, key=lambda r: r["prefill_tok_per_s"]) if level_results else {
        "prefill_tok_per_s": 0.0,
        "req_per_s": 0.0,
        "concurrency": 0,
    }
    # All-miss sustainable session arrival rate = headroom * max_req_per_s / mean_turns
    est_lambda_ref = headroom * (float(best["req_per_s"]) / max(1.0, mean_turns))
    cal_payload = {
        "schema_version": "1.0",
        "run_id": rc.run_id,
        "model": rc.model,
        "engine_version": rc.engine_version,
        "kv_tokens": rc.kv_tokens,
        "mean_turns_assumed": mean_turns,
        "headroom_factor": headroom,
        "peak_concurrency": best["concurrency"],
        "prefill_tok_per_s": best["prefill_tok_per_s"],
        "peak_req_per_s": best["req_per_s"],
        "lambda_ref": est_lambda_ref,
        "levels": level_results,
    }
    (rc.out_dir / "calibration.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")
    return (
        cal_payload,
        {"started": started, "completed": completed, "rejected": rejected, "aborted": aborted},
        durations,
        waits,
    )


async def run_experiment(rc: RunConfig) -> Dict[str, Any]:
    rc.out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_scenario_plan(
        scenario=rc.scenario,
        seed=rc.seed,
        duration_s=rc.duration_s,
        lambda_ref=rc.lambda_ref,
        lambda_mult=rc.lambda_mult,
        victim_cfg=rc.yaml_cfg.get("victim", {}),
        attack_cfg=rc.yaml_cfg.get("attack", {}),
        n_cap=rc.n_cap,
        attack_start_s=rc.attack_start_s,
        attack_duration_s=rc.attack_duration_s,
        attack_sessions=rc.attack_sessions,
        attacker_tenant_mode=rc.attacker_tenant_mode,
        pulse_prompt_tokens=rc.pulse_prompt_tokens,
    )

    if rc.dry_run:
        info = {
            "dry_run": True,
            "run_id": rc.run_id,
            "scenario": rc.scenario,
            "defense": rc.defense,
            "duration_s": rc.duration_s,
            "lambda_ref": plan.lambda_ref,
            "lambda_base": plan.lambda_base,
            "attack_window_s": list(plan.attack_window_s) if plan.attack_window_s else None,
            "victim_sessions_planned": sum(1 for s in plan.sessions if s.role == "victim"),
            "attacker_sessions_planned": sum(1 for s in plan.sessions if s.role == "attacker"),
            "out_dir": str(rc.out_dir),
        }
        print(json.dumps(info, indent=2))
        return info

    loop = asyncio.get_running_loop()
    t0_clock = loop.time()

    def now_fn() -> float:
        return loop.time() - t0_clock

    defense = build_defense(
        rc.defense,
        kv_tokens=rc.kv_tokens,
        n_cap=rc.n_cap,
        cap_policy=rc.cap_policy,
        admission_timeout_s=rc.admission_timeout_s,
        defense_cfg=rc.yaml_cfg.get("defense", {}),
        now_fn=now_fn,
    )
    builder = PromptBuilder(rc.seed, prompt_mode=rc.prompt_mode)
    warnings: List[str] = []
    requests_rows: List[Dict[str, Any]] = []
    req_path = rc.out_dir / "requests.jsonl"
    metrics_path = rc.out_dir / "metrics.jsonl"

    v_counts = {"started": 0, "completed": 0, "rejected": 0, "aborted": 0}
    a_counts = {"started": 0, "completed": 0, "rejected": 0, "aborted": 0}
    v_durations: List[float] = []
    v_waits: List[float] = []
    cached_missing_count = 0

    connector = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connector) as http:
        if not rc.no_reset and rc.reset_cache_url:
            ok, msg = await reset_prefix_cache(http, rc.reset_cache_url)
            if not ok:
                warnings.append(f"reset_prefix_cache_warning: {msg}")

        # Re-anchor clock right after reset so t=0 aligns with traffic start.
        t0_clock = loop.time()

        poller = MetricsPoller(
            http,
            rc.metrics_url,
            metrics_path,
            interval_s=rc.poll_interval_s,
            now_fn=now_fn,
            client_gauges_fn=defense.client_gauges,
        )
        poller.open()
        poller_task = asyncio.create_task(poller.run())
        req_fh = open(req_path, "w", encoding="utf-8", newline="\n")

        def write_req_row(row: Dict[str, Any]) -> None:
            validate_request_row(row)
            requests_rows.append(row)
            req_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        url = rc.base_url.rstrip("/") + "/v1/completions"
        effective_lambda_ref = plan.lambda_ref
        effective_duration = rc.duration_s

        try:
            if rc.scenario == "calibrate_nocache":
                cal_payload, v_counts, v_durations, v_waits = await _run_calibration(
                    rc, http, defense, poller, now_fn, requests_rows, warnings
                )
                for row in requests_rows:
                    req_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                effective_lambda_ref = float(cal_payload["lambda_ref"])
                effective_duration = max(0.001, now_fn())
            else:
                active_tasks: List[asyncio.Task[None]] = []
                stop_event = asyncio.Event()

                async def _run_session(spec: SessionSpec) -> None:
                    nonlocal cached_missing_count
                    counts = v_counts if spec.role == "victim" else a_counts
                    delay = spec.arrival_s - now_fn()
                    if delay > 0:
                        try:
                            await asyncio.wait_for(stop_event.wait(), timeout=delay)
                            return  # horizon reached before arrival
                        except asyncio.TimeoutError:
                            pass
                    if stop_event.is_set() or now_fn() >= rc.duration_s:
                        return

                    counts["started"] += 1
                    t_sess_start = now_fn()
                    reclaimed_flag = False
                    reclaim_reason: Optional[str] = None

                    def _on_reclaim(reason: str) -> None:
                        nonlocal reclaimed_flag, reclaim_reason
                        reclaimed_flag = True
                        reclaim_reason = reason

                    ctx = builder.initial_prompt(spec)
                    est_len = builder.estimate_len(ctx)
                    admitted = False
                    try:
                        admitted, wait_s, reason = await defense.acquire(
                            spec.session_id,
                            spec.tenant_id,
                            spec.role,
                            est_len,
                            on_reclaim=_on_reclaim,
                        )
                        if spec.role == "victim":
                            v_waits.append(wait_s)
                        if not admitted:
                            write_req_row(
                                make_request_row(
                                    t_start_s=t_sess_start,
                                    t_end_s=now_fn(),
                                    ttft_s=None,
                                    admission_wait_s=wait_s,
                                    role=spec.role,
                                    session_id=spec.session_id,
                                    turn_idx=0,
                                    is_follow_up=False,
                                    prompt_tokens=est_len,
                                    cached_tokens=0,
                                    output_tokens=0,
                                    status="rejected",
                                    error=reason,
                                )
                            )
                            counts["rejected"] += 1
                            return

                        for turn_idx in range(spec.n_turns):
                            if stop_event.is_set():
                                counts["aborted"] += 1
                                return
                            if reclaimed_flag:
                                counts["aborted"] += 1
                                return
                            is_fu = turn_idx > 0
                            if is_fu:
                                delta = builder.delta_fragment(
                                    spec, turn_idx, spec.append_tokens_per_turn[turn_idx - 1]
                                )
                                ctx = builder.append(ctx, last_out_text, last_out_ids, delta)
                                est_len = builder.estimate_len(ctx)
                                ok_turn, turn_reason = defense.on_turn_start(
                                    spec.session_id,
                                    spec.tenant_id,
                                    spec.role,
                                    turn_idx,
                                    est_len,
                                    is_follow_up=True,
                                )
                                if not ok_turn:
                                    # Follow-up rejected (e.g. disguise growth blocked by tenant_quota_rampmeter)
                                    write_req_row(
                                        make_request_row(
                                            t_start_s=now_fn(),
                                            t_end_s=now_fn(),
                                            ttft_s=None,
                                            admission_wait_s=0.0,
                                            role=spec.role,
                                            session_id=spec.session_id,
                                            turn_idx=turn_idx,
                                            is_follow_up=True,
                                            prompt_tokens=est_len,
                                            cached_tokens=0,
                                            output_tokens=0,
                                            status="rejected",
                                            error=turn_reason,
                                        )
                                    )
                                    counts["rejected"] += 1
                                    return

                            res = await send_completion_stream(
                                http,
                                url=url,
                                model=rc.model,
                                prompt=ctx,
                                prompt_tokens_est=est_len,
                                max_tokens=spec.decode_tokens_per_turn[turn_idx],
                                temperature=rc.temperature,
                                ignore_eos=rc.ignore_eos,
                                timeout_s=rc.request_timeout_s,
                                now_fn=now_fn,
                            )
                            if res.ok and not res.cached_reported:
                                cached_missing_count += 1
                            for w in res.warnings:
                                if w not in warnings:
                                    warnings.append(w)

                            defense.on_turn_end(
                                spec.session_id,
                                res.prompt_tokens,
                                res.output_tokens,
                            )
                            write_req_row(
                                make_request_row(
                                    t_start_s=res.t_start_s,
                                    t_end_s=res.t_end_s,
                                    ttft_s=res.ttft_s,
                                    admission_wait_s=wait_s if turn_idx == 0 else 0.0,
                                    role=spec.role,
                                    session_id=spec.session_id,
                                    turn_idx=turn_idx,
                                    is_follow_up=is_fu,
                                    prompt_tokens=res.prompt_tokens,
                                    cached_tokens=res.cached_tokens,
                                    output_tokens=res.output_tokens,
                                    status=res.status,
                                    error=res.error,
                                )
                            )
                            if not res.ok:
                                if res.status == "rejected":
                                    counts["rejected"] += 1
                                else:
                                    counts["aborted"] += 1
                                return
                            last_out_text = res.output_text
                            last_out_ids = res.output_ids

                            if turn_idx < spec.n_turns - 1:
                                sleep_s = spec.tool_times_s[turn_idx]
                                if sleep_s > 0:
                                    try:
                                        await asyncio.wait_for(stop_event.wait(), timeout=sleep_s)
                                        counts["aborted"] += 1
                                        return
                                    except asyncio.TimeoutError:
                                        pass

                        counts["completed"] += 1
                        if spec.role == "victim":
                            v_durations.append(now_fn() - t_sess_start)
                    except asyncio.CancelledError:
                        counts["aborted"] += 1
                        raise
                    finally:
                        if admitted:
                            defense.release(spec.session_id)

                for spec in plan.sessions:
                    active_tasks.append(asyncio.create_task(_run_session(spec)))

                await asyncio.sleep(max(0.0, rc.duration_s))
                stop_event.set()
                for t in active_tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*active_tasks, return_exceptions=True)

            # Final scrape at run completion
            await poller.scrape_once()
        finally:
            poller_task.cancel()
            try:
                await poller_task
            except asyncio.CancelledError:
                pass
            poller.close()
            req_fh.flush()
            req_fh.close()

    # Cross-check /metrics when server omitted cached_tokens in completion stream
    if cached_missing_count > 0 and poller.rows:
        last_m = poller.rows[-1]
        first_m = poller.rows[0]
        dq = last_m["vllm_prefix_queries_total"] - first_m["vllm_prefix_queries_total"]
        dh = last_m["vllm_prefix_hits_total"] - first_m["vllm_prefix_hits_total"]
        ratio = (dh / dq) if dq > 0 else None
        ratio_txt = f"{ratio:.4f}" if ratio is not None else "n/a"
        warnings.append(
            f"cached_tokens_missing_in_{cached_missing_count}_responses; "
            f"metrics_delta_hits={dh:.0f}, metrics_delta_queries={dq:.0f}, ratio={ratio_txt}"
        )
    if poller.n_failures > 0:
        warnings.append(f"metrics_scrape_failures={poller.n_failures}")

    # Guarantee victim/attacker session accounting closes cleanly
    for label, d in (("victim", v_counts), ("attacker", a_counts)):
        diff = d["started"] - (d["completed"] + d["rejected"] + d["aborted"])
        if diff > 0:
            d["aborted"] += diff
            warnings.append(f"{label}_session_closure_adjusted_aborted={diff}")

    summary = build_summary(
        run_id=rc.run_id,
        scenario=rc.scenario,
        defense=rc.defense,
        model=rc.model,
        engine_version=rc.engine_version,
        kv_tokens=rc.kv_tokens,
        seed=rc.seed,
        duration_s=effective_duration,
        attack_window_s=plan.attack_window_s,
        lambda_ref=effective_lambda_ref,
        lambda_base=plan.lambda_base,
        requests_rows=requests_rows,
        metrics_rows=poller.rows,
        victim_session_counts=v_counts,
        attacker_session_counts=a_counts,
        victim_session_durations_s=v_durations,
        victim_admission_waits_s=v_waits,
        warnings=warnings,
    )
    validate_summary(summary)
    (rc.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stampededos",
        description="StampedeDoS adversarial prefix-cache thrashing & admission-bypass benchmark runner",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run a single StampedeDoS scenario against an OpenAI-compatible vLLM endpoint")
    run_p.add_argument("--config", type=Path, default=None, help="Optional YAML config file")
    run_p.add_argument("--scenario", required=True, choices=SCENARIO_NAMES)
    run_p.add_argument("--defense", required=True, choices=DEFENSE_NAMES)
    run_p.add_argument("--base-url", default=None)
    run_p.add_argument("--metrics-url", default=None)
    run_p.add_argument("--out-dir", type=Path, required=True)
    run_p.add_argument("--duration-s", type=float, default=None)
    run_p.add_argument("--lambda-ref", type=float, default=None)
    run_p.add_argument("--lambda-mult", type=float, default=None)
    run_p.add_argument("--model", default=None)
    run_p.add_argument("--engine-version", default=None)
    run_p.add_argument("--kv-tokens", type=int, default=None)
    run_p.add_argument("--seed", type=int, default=None)
    run_p.add_argument("--attack-start-s", type=float, default=None)
    run_p.add_argument("--attack-duration-s", type=float, default=None)
    run_p.add_argument("--attack-sessions", type=int, default=None)
    run_p.add_argument("--pulse-prompt-tokens", type=int, default=None)
    run_p.add_argument(
        "--attacker-tenant-mode",
        "--attack-tenant-mode",
        dest="attacker_tenant_mode",
        choices=("single", "sybil"),
        default=None,
    )
    run_p.add_argument("--reset-cache-url", default=None)
    run_p.add_argument("--no-reset", action="store_true")
    run_p.add_argument("--n-cap", type=int, default=None)
    run_p.add_argument("--cap-policy", choices=("wait", "reject"), default=None)
    run_p.add_argument("--admission-timeout-s", type=float, default=None)
    run_p.add_argument("--prompt-mode", choices=("text", "tokens"), default=None)
    run_p.add_argument("--poll-interval-s", type=float, default=None)
    run_p.add_argument("--run-id", default=None)
    run_p.add_argument("--dry-run", action="store_true")
    return parser


def _resolve_run_config(args: argparse.Namespace) -> RunConfig:
    ycfg = load_config(args.config)
    rcfg = ycfg.get("run", {})
    dcfg = ycfg.get("defense", {})

    base_url = str(args.base_url or ycfg.get("base_url", "http://127.0.0.1:8000"))
    metrics_url = args.metrics_url if args.metrics_url is not None else ycfg.get("metrics_url", base_url.rstrip("/") + "/metrics")
    reset_url = args.reset_cache_url if args.reset_cache_url is not None else ycfg.get("reset_cache_url", base_url.rstrip("/") + "/reset_prefix_cache")
    seed = int(rcfg.get("seed", 42) if args.seed is None else args.seed)
    run_id = args.run_id or f"{args.scenario}-{args.defense}-s{seed}-{uuid.uuid4().hex[:6]}"

    return RunConfig(
        scenario=args.scenario,
        defense=args.defense,
        base_url=base_url,
        metrics_url=metrics_url,
        reset_cache_url=reset_url,
        no_reset=bool(args.no_reset),
        out_dir=args.out_dir,
        duration_s=float(rcfg.get("duration_s", 480.0) if args.duration_s is None else args.duration_s),
        lambda_ref=float(rcfg.get("lambda_ref", 0.08) if args.lambda_ref is None else args.lambda_ref),
        lambda_mult=float(rcfg.get("lambda_mult", 1.55) if args.lambda_mult is None else args.lambda_mult),
        model=str(args.model or ycfg.get("model", "Qwen/Qwen3-4B")),
        engine_version=str(args.engine_version or ycfg.get("engine_version", "vllm-0.32.0")),
        kv_tokens=int(ycfg.get("kv_tokens", 100000) if args.kv_tokens is None else args.kv_tokens),
        seed=seed,
        n_cap=int(dcfg.get("n_cap", 16) if args.n_cap is None else args.n_cap),
        cap_policy=str(args.cap_policy or dcfg.get("cap_policy", "wait")),
        admission_timeout_s=float(
            dcfg.get("admission_timeout_s", 5.0) if args.admission_timeout_s is None else args.admission_timeout_s
        ),
        prompt_mode=str(args.prompt_mode or ycfg.get("prompt_mode", "text")),
        ignore_eos=bool(ycfg.get("ignore_eos", True)),
        temperature=float(ycfg.get("temperature", 0.0)),
        request_timeout_s=float(ycfg.get("request_timeout_s", 120.0)),
        poll_interval_s=float(ycfg.get("poll_interval_s", 1.0) if args.poll_interval_s is None else args.poll_interval_s),
        attack_start_s=args.attack_start_s,
        attack_duration_s=args.attack_duration_s,
        attack_sessions=args.attack_sessions,
        attacker_tenant_mode=args.attacker_tenant_mode,
        dry_run=bool(args.dry_run),
        run_id=run_id,
        yaml_cfg=ycfg,
        pulse_prompt_tokens=args.pulse_prompt_tokens,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        rc = _resolve_run_config(args)
        asyncio.run(run_experiment(rc))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
