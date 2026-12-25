"""End-to-end mock vLLM test suite for StampedeDoS.

Runs an in-process async OpenAI-compatible SSE streaming server with:
- Real LRU prefix-cache eviction bounded by ``kv_capacity_tokens``.
- True chunked SSE streaming (TTFT measured on first token chunk) and ``stream_options.include_usage``.
- ``usage.prompt_tokens_details.cached_tokens`` (with optional omission mode to test warning fallback).
- Prometheus ``/metrics`` (``vllm:*`` gauges and counters).
- ``POST /reset_prefix_cache``.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from aiohttp import web

# Ensure src/ is importable without requiring editable install
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stampededos.defenses import DEFENSE_NAMES, build_defense
from stampededos.pricing import (
    API_PRICE_PROFILES,
    LAMBDA_A100_40GB_USD_PER_HR,
    MODAL_A100_40GB_USD_PER_HR,
)
from stampededos.runner import RunConfig, _resolve_run_config, build_parser, load_config, run_experiment
from stampededos.schemas import validate_metric_row, validate_request_row, validate_summary
from stampededos.workload import SCENARIO_NAMES, build_scenario_plan


@dataclass
class MockVLLMConfig:
    kv_capacity_tokens: int = 12_000
    slots: int = 8
    fixed_s: float = 0.002
    per_uncached_token_s: float = 2e-5
    per_decode_token_s: float = 5e-4
    key_prefix_len: int = 1
    emit_cached_tokens: bool = True
    model_name: str = "Qwen/Qwen3-4B"
    max_queued_reqs: Optional[int] = None


def _to_units(prompt: Any) -> np.ndarray:
    if isinstance(prompt, str):
        return np.array([zlib.crc32(w.encode("utf-8")) for w in prompt.split()], dtype=np.int64)
    return np.asarray(prompt, dtype=np.int64)


def _common_prefix_len(a: np.ndarray, b: np.ndarray) -> int:
    n = min(len(a), len(b))
    if n == 0:
        return 0
    neq = np.nonzero(a[:n] != b[:n])[0]
    return int(neq[0]) if len(neq) else n


class MockVLLMEngine:
    def __init__(self, cfg: MockVLLMConfig):
        self.cfg = cfg
        self.cache: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
        self.used = 0
        self.slots = asyncio.Semaphore(cfg.slots)
        self.running = 0
        self.waiting = 0
        self.queries_total = 0
        self.hits_total = 0
        self.prompt_total = 0
        self.cached_total = 0
        self.preemptions = 0
        self.evictions = 0
        self.req_seq = 0

    def _key(self, units: np.ndarray) -> bytes:
        klen = min(len(units), self.cfg.key_prefix_len)
        return units[:klen].tobytes()

    def lookup(self, units: np.ndarray) -> int:
        k = self._key(units)
        ent = self.cache.get(k)
        if ent is None:
            return 0
        self.cache.move_to_end(k)
        return min(_common_prefix_len(units, ent), max(len(units) - 1, 0))

    def store(self, units: np.ndarray, out_units: np.ndarray) -> None:
        k = self._key(units)
        full = np.concatenate([units, out_units])
        old = self.cache.pop(k, None)
        if old is not None:
            self.used -= len(old)
        self.cache[k] = full
        self.used += len(full)
        while self.used > self.cfg.kv_capacity_tokens and len(self.cache) > 1:
            kk, ent = next(iter(self.cache.items()))
            if kk == k:
                self.cache.move_to_end(kk)
                continue
            self.cache.popitem(last=False)
            self.used -= len(ent)
            self.evictions += 1

    def reset(self) -> None:
        self.cache.clear()
        self.used = 0

    def prom_text(self) -> str:
        lab = f'{{model_name="{self.cfg.model_name}",engine="0"}}'
        kv_perc = min(1.0, self.used / max(1, self.cfg.kv_capacity_tokens))
        return (
            "# TYPE vllm:num_requests_running gauge\n"
            f"vllm:num_requests_running{lab} {self.running}.0\n"
            f"vllm:num_requests_waiting{lab} {self.waiting}.0\n"
            f"vllm:kv_cache_usage_perc{lab} {kv_perc:.6f}\n"
            f"vllm:prefix_cache_queries_total{lab} {self.queries_total}.0\n"
            f"vllm:prefix_cache_hits_total{lab} {self.hits_total}.0\n"
            f"vllm:num_preemptions_total{lab} {self.preemptions}.0\n"
            f"vllm:prompt_tokens_total{lab} {self.prompt_total}.0\n"
            f"vllm:prompt_tokens_cached_total{lab} {self.cached_total}.0\n"
        )


class MockVLLMServer:
    def __init__(self, cfg: MockVLLMConfig):
        self.cfg = cfg
        self.engine = MockVLLMEngine(cfg)
        self._runner: Optional[web.AppRunner] = None
        self.url = ""

    async def __aenter__(self) -> "MockVLLMServer":
        app = web.Application()
        eng = self.engine
        cfg = self.cfg

        async def health(_: web.Request) -> web.Response:
            return web.Response(text="ok")

        async def metrics(_: web.Request) -> web.Response:
            return web.Response(text=eng.prom_text(), content_type="text/plain")

        async def reset_cache(_: web.Request) -> web.Response:
            eng.reset()
            return web.json_response({"reset": True})

        async def completions(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            eng.req_seq += 1
            rid = f"cmpl-{eng.req_seq}"
            units = _to_units(body["prompt"])
            is_text = isinstance(body["prompt"], str)
            n_out = max(1, int(body.get("max_tokens", 16)))

            if cfg.max_queued_reqs is not None and eng.waiting >= cfg.max_queued_reqs:
                return web.Response(status=503, text="Queue full")

            eng.waiting += 1
            try:
                await eng.slots.acquire()
            except BaseException:
                eng.waiting -= 1
                raise
            eng.waiting -= 1
            eng.running += 1
            try:
                cached = eng.lookup(units)
                uncached = len(units) - cached
                prefill_s = cfg.fixed_s + cfg.per_uncached_token_s * uncached
                decode_s = cfg.per_decode_token_s * n_out
                eng.queries_total += len(units)
                eng.hits_total += cached
                eng.prompt_total += len(units)
                eng.cached_total += cached

                # Produce deterministic output units matching word count in text mode
                rng = np.random.default_rng(zlib.crc32(units[-min(4, len(units)):].tobytes()))
                out_ids = [int(x) for x in rng.integers(1000, 9999, size=n_out)]
                if is_text:
                    out_text_full = " ".join(f"w{x}" for x in out_ids)
                    out_units = _to_units(out_text_full)
                else:
                    out_text_full = " ".join(f"t{x}" for x in out_ids)
                    out_units = np.asarray(out_ids, dtype=np.int64)

                stream = bool(body.get("stream", False))
                include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
                if not stream:
                    await asyncio.sleep(prefill_s + decode_s)
                    eng.store(units, out_units)
                    usage: Dict[str, Any] = {
                        "prompt_tokens": int(len(units)),
                        "completion_tokens": n_out,
                        "total_tokens": int(len(units)) + n_out,
                    }
                    if cfg.emit_cached_tokens:
                        usage["prompt_tokens_details"] = {"cached_tokens": int(cached)}
                    choice: Dict[str, Any] = {"index": 0, "text": out_text_full, "finish_reason": "length"}
                    if not is_text:
                        choice["token_ids"] = out_ids
                    return web.json_response({"id": rid, "choices": [choice], "usage": usage})

                resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "text/event-stream; charset=utf-8"},
                )
                await resp.prepare(request)
                await asyncio.sleep(prefill_s)
                mid = max(1, len(out_text_full) // 2)
                c1_text = out_text_full[:mid]
                c2_text = out_text_full[mid:]

                chunk1 = {
                    "id": rid,
                    "choices": [{"index": 0, "text": c1_text, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                await asyncio.sleep(decode_s)
                eng.store(units, out_units)

                c2: Dict[str, Any] = {"index": 0, "text": c2_text, "finish_reason": "length"}
                if not is_text:
                    c2["token_ids"] = out_ids
                chunk2 = {"id": rid, "choices": [c2]}
                await resp.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))

                if include_usage:
                    usage_sse: Dict[str, Any] = {
                        "prompt_tokens": int(len(units)),
                        "completion_tokens": n_out,
                        "total_tokens": int(len(units)) + n_out,
                    }
                    if cfg.emit_cached_tokens:
                        usage_sse["prompt_tokens_details"] = {"cached_tokens": int(cached)}
                    chunk_u = {"id": rid, "choices": [], "usage": usage_sse}
                    await resp.write(f"data: {json.dumps(chunk_u)}\n\n".encode("utf-8"))

                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            finally:
                eng.running -= 1
                eng.slots.release()

        app.router.add_get("/health", health)
        app.router.add_get("/metrics", metrics)
        app.router.add_post("/reset_prefix_cache", reset_cache)
        app.router.add_post("/v1/completions", completions)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        port = self._runner.addresses[0][1]
        self.url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._runner:
            await self._runner.cleanup()


def _base_yaml_cfg() -> Dict[str, Any]:
    return {
        "victim": {
            "initial_context_tokens": 400,
            "new_prompt_tokens": 100,
            "decode_tokens": 16,
            "mean_turns": 6.0,
            "max_turns": 8,
            "tool_time_dist": "const",
            "tool_time_mean_s": 0.12,
            "tool_time_cv": 1.0,
        },
        "attack": {
            "start_s": 1.2,
            "duration_s": 0.6,
            "sessions": 30,
            "tenant_mode": "single",
            "pulse_prompt_tokens": 600,
            "pulse_decode_tokens": 8,
            "sleep_sessions": 8,
            "sleep_prompt_tokens": 32,
            "sleep_decode_tokens": 4,
            "sleep_hold_s": 20.0,
            "disguise_sessions": 8,
            "disguise_first_prompt_tokens": 32,
            "disguise_append_tokens": 2500,
            "disguise_decode_tokens": 8,
            "disguise_turns": 4,
            "disguise_tool_time_s": 0.08,
            "ghost_sessions": 24,
            "ghost_prompt_tokens": 32,
            "ghost_decode_tokens": 4,
            "ghost_hold_s": 50.0,
            "ghost_keepalive_interval_s": 40.0,
        },
        "calibration": {
            "concurrencies": [1, 2],
            "probe_requests_per_level": 4,
            "prompt_tokens": 300,
            "decode_tokens": 12,
            "headroom_factor": 0.85,
        },
        "defense": {
            "n_cap": 8,
            "cap_policy": "wait",
            "admission_timeout_s": 0.35,
            "rampmeter": {
                "safety_factor": 0.90,
                "delta_bins_turns": [2, 5, 10, 15],
                "delta_bins_tokens": [600, 800, 1000, 1200, 1400],
                "idle_bins_s": [10.0, 30.0, 60.0, 120.0, 300.0],
                "idle_return_probs": [0.97, 0.85, 0.65, 0.40, 0.18, 0.05],
            },
            "tenant_quota": {
                "tenant_kv_share": 0.45,
                "solo_kv_share": 0.92,
                "tenant_session_share": 0.45,
                "max_step_growth_tokens": 400,
                "idle_decay_tau_s": 4.0,
                "tiny_prompt_ratio_threshold": 0.25,
                "tiny_prompt_decay_tau_s": 0.8,
                "sleep_reclaim_idle_s": 1.0,
            },
        },
    }


def _make_run_cfg(
    *,
    scenario: str,
    defense: str,
    url: str,
    out_dir: Path,
    duration_s: float = 4.2,
    lambda_ref: float = 1.5,
    lambda_mult: float = 1.0,
    kv_tokens: int = 12_000,
    n_cap: int = 8,
    cap_policy: str = "wait",
    admission_timeout_s: float = 0.35,
    seed: int = 42,
    yaml_cfg: Optional[Dict[str, Any]] = None,
) -> RunConfig:
    return RunConfig(
        scenario=scenario,
        defense=defense,
        base_url=url,
        metrics_url=f"{url}/metrics",
        reset_cache_url=f"{url}/reset_prefix_cache",
        no_reset=False,
        out_dir=out_dir,
        duration_s=duration_s,
        lambda_ref=lambda_ref,
        lambda_mult=lambda_mult,
        model="Qwen/Qwen3-4B",
        engine_version="vllm-0.32.0",
        kv_tokens=kv_tokens,
        seed=seed,
        n_cap=n_cap,
        cap_policy=cap_policy,
        admission_timeout_s=admission_timeout_s,
        prompt_mode="text",
        ignore_eos=True,
        temperature=0.0,
        request_timeout_s=15.0,
        poll_interval_s=0.25,
        attack_start_s=None,
        attack_duration_s=None,
        attack_sessions=None,
        attacker_tenant_mode=None,
        dry_run=False,
        run_id=f"{scenario}-{defense}",
        yaml_cfg=yaml_cfg if yaml_cfg is not None else _base_yaml_cfg(),
    )


def _assert_output_files_valid(out_dir: Path) -> Dict[str, Any]:
    s_path = out_dir / "summary.json"
    r_path = out_dir / "requests.jsonl"
    m_path = out_dir / "metrics.jsonl"
    assert s_path.is_file()
    assert r_path.is_file()
    assert m_path.is_file()

    summary = json.loads(s_path.read_text(encoding="utf-8"))
    validate_summary(summary)

    req_rows = [json.loads(line) for line in r_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rr in req_rows:
        validate_request_row(rr)

    met_rows = [json.loads(line) for line in m_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(met_rows) >= 1
    for mr in met_rows:
        validate_metric_row(mr)

    # Verify three-ledger manual USD closure (< 1e-9 error)
    v = summary["victim"]
    a = summary["attacker"]
    for pname, prof in API_PRICE_PROFILES.items():
        entry = summary["ledgers"]["api_bill"][pname]
        exp_v = (
            v["uncached_prompt_tokens"] / 1e6 * prof.uncached_per_1m
            + v["cached_prompt_tokens"] / 1e6 * prof.cached_per_1m
            + v["output_tokens"] / 1e6 * prof.output_per_1m
        )
        exp_a = (
            a["uncached_prompt_tokens"] / 1e6 * prof.uncached_per_1m
            + a["cached_prompt_tokens"] / 1e6 * prof.cached_per_1m
            + a["output_tokens"] / 1e6 * prof.output_per_1m
        )
        assert math.isclose(entry["victim_usd"], exp_v, abs_tol=1e-9)
        assert math.isclose(entry["attacker_usd"], exp_a, abs_tol=1e-9)
        if v["reqs_completed"] > 0:
            assert math.isclose(entry["victim_per_req_usd"], exp_v / v["reqs_completed"], abs_tol=1e-9)
        assert isinstance(entry["note"], str) and entry["note"]

    gc = summary["ledgers"]["gpu_compute"]
    exp_hrs = summary["duration_s"] / 3600.0
    assert math.isclose(gc["gpu_hours_elapsed"], exp_hrs, abs_tol=1e-9)
    assert math.isclose(gc["modal_a100_40gb_usd_total"], exp_hrs * MODAL_A100_40GB_USD_PER_HR, abs_tol=1e-9)
    assert math.isclose(gc["lambda_a100_40gb_usd_total"], exp_hrs * LAMBDA_A100_40GB_USD_PER_HR, abs_tol=1e-9)
    assert isinstance(gc["note"], str) and gc["note"]

    # Session closure invariant
    assert v["sessions_started"] == v["sessions_completed"] + v["sessions_rejected"] + v["sessions_aborted"]
    return summary


def test_all_6_scenarios_and_4_defenses_schema_valid(tmp_path: Path) -> None:
    async def _go() -> None:
        async with MockVLLMServer(MockVLLMConfig(kv_capacity_tokens=12_000, slots=8)) as srv:
            # Test all 6 scenarios (with default defense)
            for sc in SCENARIO_NAMES:
                out = tmp_path / f"sc_{sc}"
                rc = _make_run_cfg(scenario=sc, defense="none", url=srv.url, out_dir=out, duration_s=2.4)
                await run_experiment(rc)
                summary = _assert_output_files_valid(out)
                if sc == "calibrate_nocache":
                    cal_path = out / "calibration.json"
                    assert cal_path.is_file()
                    cal = json.loads(cal_path.read_text(encoding="utf-8"))
                    assert cal["prefill_tok_per_s"] > 0
                    assert cal["lambda_ref"] > 0
                else:
                    assert summary["victim"]["reqs_completed"] >= 0

            # Test all 4 defenses on noburst
            for df in DEFENSE_NAMES:
                out = tmp_path / f"df_{df}"
                rc = _make_run_cfg(scenario="noburst", defense=df, url=srv.url, out_dir=out, duration_s=2.2)
                await run_experiment(rc)
                summary = _assert_output_files_valid(out)
                assert summary["victim"]["reqs_completed"] > 0
                assert summary["victim"]["follow_up_hit_rate_overall"] is not None
                assert summary["victim"]["follow_up_hit_rate_overall"] > 0.5
                met_rows = [
                    json.loads(line)
                    for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if df in ("rampmeter", "rampmeter_delay_queue", "tenant_quota_rampmeter", "tenant_quota_rampmeter_v2"):
                    assert all(m["rampmeter_C"] is not None and m["rampmeter_S_t"] is not None for m in met_rows)
                else:
                    assert all(m["rampmeter_C"] is None for m in met_rows)

    asyncio.run(_go())


def test_pulse_blast_cheap_attack_crashes_victim_hit_rate(tmp_path: Path) -> None:
    async def _go() -> None:
        # Realistic supercritical cache cliff: warm victims fit in 6,000-token KV cache pre-attack,
        # but slow all-miss recompute after the 0.3s pulse blast keeps victims evicting each other post-attack.
        cfg = MockVLLMConfig(
            kv_capacity_tokens=6_000,
            slots=10,
            fixed_s=0.002,
            per_uncached_token_s=1.2e-4,
            per_decode_token_s=2e-4,
        )
        async with MockVLLMServer(cfg) as srv:
            ycfg = _base_yaml_cfg()
            ycfg["victim"].update({
                "initial_context_tokens": 900,
                "new_prompt_tokens": 120,
                "decode_tokens": 16,
                "mean_turns": 15.0,
                "max_turns": 25,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.12,
            })
            ycfg["attack"].update({
                "start_s": 1.4,
                "duration_s": 0.3,
                "sessions": 30,
                "pulse_prompt_tokens": 700,
                "pulse_decode_tokens": 8,
            })
            out = tmp_path / "pulse_none"
            rc = _make_run_cfg(
                scenario="pulse_blast",
                defense="none",
                url=srv.url,
                out_dir=out,
                duration_s=3.8,
                lambda_ref=2.5,
                lambda_mult=1.55,
                kv_tokens=6_000,
                yaml_cfg=ycfg,
            )
            await run_experiment(rc)
            summary = _assert_output_files_valid(out)
            v = summary["victim"]
            a = summary["attacker"]
            atk_bill = summary["ledgers"]["api_bill"]["deepseek_v41_flash_offpeak"]["attacker_usd"]

            assert a["reqs_completed"] == 30
            assert atk_bill < 0.01  # pennies!
            assert v["follow_up_hit_rate_pre"] is not None
            assert v["follow_up_hit_rate_post"] is not None
            # Victim cache reuse collapses sharply AFTER the short pulse blast ends
            assert v["follow_up_hit_rate_pre"] - v["follow_up_hit_rate_post"] > 0.25
            assert v["mean_uncached_per_req_post"] > v["mean_uncached_per_req_pre"]

    asyncio.run(_go())


def test_session_cap_sleep_exhaust_vs_tenant_quota(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(kv_capacity_tokens=20_000, slots=16, fixed_s=0.001, per_uncached_token_s=1e-5, per_decode_token_s=2e-4)
        async with MockVLLMServer(cfg) as srv:
            ycfg = _base_yaml_cfg()
            ycfg["victim"].update({
                "initial_context_tokens": 300,
                "new_prompt_tokens": 80,
                "decode_tokens": 12,
                "mean_turns": 2.0,
                "max_turns": 2,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.08,
            })
            ycfg["attack"].update({
                "start_s": 0.15,
                "duration_s": 0.2,
                "sleep_sessions": 8,
                "sleep_prompt_tokens": 32,
                "sleep_decode_tokens": 4,
                "sleep_hold_s": 20.0,
            })
            ycfg["defense"]["n_cap"] = 8
            ycfg["defense"]["admission_timeout_s"] = 0.2
            ycfg["defense"]["tenant_quota"]["tenant_session_share"] = 0.35

            out_cap = tmp_path / "sleep_cap"
            rc_cap = _make_run_cfg(
                scenario="session_cap_sleep_exhaust",
                defense="session_cap",
                url=srv.url,
                out_dir=out_cap,
                duration_s=2.6,
                lambda_ref=5.0,
                lambda_mult=1.0,
                kv_tokens=20_000,
                n_cap=8,
                admission_timeout_s=0.2,
                yaml_cfg=ycfg,
            )
            await run_experiment(rc_cap)
            s_cap = _assert_output_files_valid(out_cap)

            out_tq = tmp_path / "sleep_tq"
            rc_tq = _make_run_cfg(
                scenario="session_cap_sleep_exhaust",
                defense="tenant_quota_rampmeter",
                url=srv.url,
                out_dir=out_tq,
                duration_s=2.6,
                lambda_ref=5.0,
                lambda_mult=1.0,
                kv_tokens=20_000,
                n_cap=8,
                admission_timeout_s=0.2,
                yaml_cfg=ycfg,
            )
            await run_experiment(rc_tq)
            s_tq = _assert_output_files_valid(out_tq)

            # Static session_cap gets choked by 8 low-token sleeping sessions
            assert s_cap["ledgers"]["latency_sla"]["victim_reject_rate"] > 0.50
            assert s_cap["attacker"]["prompt_tokens"] < 500
            # TenantQuotaRampMeter rescues honest victims drastically
            assert s_tq["ledgers"]["latency_sla"]["victim_reject_rate"] < s_cap["ledgers"]["latency_sla"]["victim_reject_rate"] - 0.30
            assert s_tq["victim"]["reqs_completed"] > s_cap["victim"]["reqs_completed"]

    asyncio.run(_go())


def test_rampmeter_disguise_bypass_vs_tenant_quota(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(kv_capacity_tokens=8_000, slots=12, fixed_s=0.001, per_uncached_token_s=1e-5, per_decode_token_s=2e-4)
        async with MockVLLMServer(cfg) as srv:
            ycfg = _base_yaml_cfg()
            ycfg["victim"].update({
                "initial_context_tokens": 400,
                "new_prompt_tokens": 80,
                "decode_tokens": 12,
                "mean_turns": 15.0,
                "max_turns": 25,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.12,
            })
            ycfg["attack"].update({
                "start_s": 1.0,
                "duration_s": 0.4,
                "disguise_sessions": 8,
                "disguise_first_prompt_tokens": 32,
                "disguise_append_tokens": 3000,
                "disguise_decode_tokens": 8,
                "disguise_turns": 4,
                "disguise_tool_time_s": 0.08,
            })
            ycfg["defense"]["n_cap"] = 16
            ycfg["defense"]["rampmeter"].update({
                "safety_factor": 0.90,
                "delta_bins_tokens": [600, 800, 1000, 1200, 1400],
            })
            ycfg["defense"]["tenant_quota"].update({
                "tenant_kv_share": 0.45,
                "tenant_session_share": 0.45,
                "max_step_growth_tokens": 500,
            })

            out_rm = tmp_path / "disguise_rm"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_disguise_bypass",
                defense="rampmeter",
                url=srv.url,
                out_dir=out_rm,
                duration_s=3.4,
                lambda_ref=2.5,
                lambda_mult=1.0,
                kv_tokens=8_000,
                n_cap=16,
                yaml_cfg=ycfg,
            ))
            s_rm = _assert_output_files_valid(out_rm)

            out_tq = tmp_path / "disguise_tq"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_disguise_bypass",
                defense="tenant_quota_rampmeter",
                url=srv.url,
                out_dir=out_tq,
                duration_s=3.4,
                lambda_ref=2.5,
                lambda_mult=1.0,
                kv_tokens=8_000,
                n_cap=16,
                yaml_cfg=ycfg,
            ))
            s_tq = _assert_output_files_valid(out_tq)

            # RampMeter lets disguised attackers slip through turn 1 and explode prompt tokens on follow-ups
            assert s_rm["attacker"]["prompt_tokens"] > 10_000
            # TenantQuotaRampMeter intercepts follow-up growth immediately
            assert s_tq["attacker"]["prompt_tokens"] < s_rm["attacker"]["prompt_tokens"] * 0.25
            assert s_tq["attacker"]["sessions_rejected"] > 0

    asyncio.run(_go())


def test_rampmeter_ghost_congestion_vs_tenant_quota(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(kv_capacity_tokens=10_000, slots=12, fixed_s=0.001, per_uncached_token_s=1e-5, per_decode_token_s=2e-4)
        async with MockVLLMServer(cfg) as srv:
            ycfg = _base_yaml_cfg()
            ycfg["victim"].update({
                "initial_context_tokens": 300,
                "new_prompt_tokens": 80,
                "decode_tokens": 12,
                "mean_turns": 2.0,
                "max_turns": 2,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.08,
            })
            ycfg["attack"].update({
                "start_s": 0.2,
                "duration_s": 0.25,
                "ghost_sessions": 20,
                "ghost_prompt_tokens": 32,
                "ghost_decode_tokens": 4,
                "ghost_hold_s": 50.0,
                "ghost_keepalive_interval_s": 40.0,
            })
            ycfg["defense"]["n_cap"] = 16
            ycfg["defense"]["rampmeter"].update({
                "safety_factor": 0.90,   # C = 9,000
                "delta_bins_tokens": [600, 800, 1000, 1200, 1400],
            })
            ycfg["defense"]["tenant_quota"].update({
                "tenant_kv_share": 0.45,
                "tenant_session_share": 0.45,
                "tiny_prompt_ratio_threshold": 0.25,
                "tiny_prompt_decay_tau_s": 0.4,
            })

            out_rm = tmp_path / "ghost_rm"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_ghost_congestion",
                defense="rampmeter",
                url=srv.url,
                out_dir=out_rm,
                duration_s=2.8,
                lambda_ref=5.0,
                lambda_mult=1.0,
                kv_tokens=10_000,
                n_cap=16,
                yaml_cfg=ycfg,
            ))
            s_rm = _assert_output_files_valid(out_rm)

            out_tq = tmp_path / "ghost_tq"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_ghost_congestion",
                defense="tenant_quota_rampmeter",
                url=srv.url,
                out_dir=out_tq,
                duration_s=2.8,
                lambda_ref=5.0,
                lambda_mult=1.0,
                kv_tokens=10_000,
                n_cap=16,
                yaml_cfg=ycfg,
            ))
            s_tq = _assert_output_files_valid(out_tq)

            # RampMeter locks out honest victims using inflated S(t) from near-zero-token ghosts
            assert s_rm["ledgers"]["latency_sla"]["victim_reject_rate"] > 0.50
            assert s_rm["attacker"]["prompt_tokens"] < 1_500
            # TenantQuotaRampMeter slashes victim rejection rate dramatically
            assert s_tq["ledgers"]["latency_sla"]["victim_reject_rate"] < s_rm["ledgers"]["latency_sla"]["victim_reject_rate"] - 0.30

    asyncio.run(_go())


def test_missing_cached_tokens_emits_explicit_warning(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(kv_capacity_tokens=10_000, slots=8, emit_cached_tokens=False)
        async with MockVLLMServer(cfg) as srv:
            out = tmp_path / "no_cached"
            rc = _make_run_cfg(scenario="noburst", defense="none", url=srv.url, out_dir=out, duration_s=1.8)
            await run_experiment(rc)
            summary = _assert_output_files_valid(out)
            assert any("cached_tokens" in w for w in summary["warnings"])
            assert any("metrics_delta_hits" in w for w in summary["warnings"])

    asyncio.run(_go())


def test_tenant_quota_v2_work_conserving_and_anti_eviction() -> None:
    async def _go() -> None:
        now = [0.0]
        dcfg = {
            "rampmeter": {
                "safety_factor": 0.90,
                "delta_bins_turns": [2, 5, 10, 15],
                "delta_bins_tokens": [2600, 3250, 4200, 5200, 6500],
                "idle_bins_s": [10.0, 30.0, 60.0, 120.0, 300.0],
                "idle_return_probs": [0.97, 0.85, 0.65, 0.40, 0.18, 0.05],
            },
            "tenant_quota": {
                "tenant_kv_share": 0.45,
                "solo_kv_share": 0.92,
                "tenant_session_share": 0.40,  # fair_slot_cap = floor(16 * 0.40) = 6
                "max_step_growth_tokens": 1500,
                "idle_decay_tau_s": 10.0,
                "tiny_prompt_ratio_threshold": 0.25,
                "tiny_prompt_decay_tau_s": 2.5,
                "sleep_reclaim_idle_s": 16.0,
            },
        }
        v1 = build_defense("tenant_quota_rampmeter", kv_tokens=100_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now[0])
        v2 = build_defense("tenant_quota_rampmeter_v2", kv_tokens=100_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now[0])

        # Seed 1 tiny peer tenant so len(live_tenants) == 2 triggers v1's static cap.
        assert (await v1.acquire("peer-0", "tenant-b", "attacker", 64))[0] is True
        assert (await v2.acquire("peer-0", "tenant-b", "attacker", 64))[0] is True
        v1.on_turn_end("peer-0", 64, 8)
        v2.on_turn_end("peer-0", 64, 8)

        # v1 rejects tenant-a's 7th session even though 9 slots and >60% KV are free!
        v1_results = [await v1.acquire(f"big-{i}", "tenant-a", "victim", 2000) for i in range(10)]
        assert sum(1 for ok, _, _ in v1_results if ok) == 6
        assert v1_results[6][2] == "rejected_tenant_slot_quota"

        # v2 is work-conserving: admits all 10 sessions of tenant-a while total_slots < 16 and global_s <= C.
        for i in range(10):
            ok, _, reason = await v2.acquire(f"big-{i}", "tenant-a", "victim", 2000)
            assert ok is True, f"big-{i} unexpectedly rejected: {reason}"
            v2.on_turn_end(f"big-{i}", 2000, 100)

        # Legitimate follow-up growth on tenant-a succeeds even above 0.45 * C (40,500).
        ok_fu, reason_fu = v2.on_turn_start("big-0", "tenant-a", "victim", 1, 2650, is_follow_up=True)
        assert ok_fu is True, reason_fu
        v2.on_turn_end("big-0", 2650, 100)

        # Disguise jump (> max_step_growth_tokens) is still rejected unconditionally.
        ok_jump, reason_jump = v2.on_turn_start("peer-0", "tenant-b", "attacker", 1, 7064, is_follow_up=True)
        assert ok_jump is False and reason_jump == "rejected_step_growth_budget"

        # Fill remaining 5 slots with tenant-b tiny sleepers so total_slots == 16 (tenant-a=10, tenant-b=6).
        for i in range(1, 6):
            assert (await v2.acquire(f"peer-{i}", "tenant-b", "attacker", 64))[0] is True
            v2.on_turn_end(f"peer-{i}", 64, 8)

        # At t=20s, tenant-a's big-1 has been idle 20s (>= 16s), while tenant-b's new sleeper arrives at t=19s.
        # Refresh tenant-b sleepers at t=19s so none are expired, then test anti-eviction guard.
        now[0] = 19.0
        for i in range(6):
            assert v2.on_turn_start(f"peer-{i}", "tenant-b", "attacker", 1, 72, is_follow_up=True)[0] is True
            v2.on_turn_end(f"peer-{i}", 72, 8)
        now[0] = 20.0
        # tenant-b is at fair share (6) and must NOT reclaim tenant-a's normal 20s-idle session.
        ok_atk7, _, reason_atk7 = await v2.acquire("peer-6", "tenant-b", "attacker", 64)
        assert ok_atk7 is False and reason_atk7 == "rejected_tenant_slot_quota"

        # Wait until t=22.0s: tenant-b sleepers are idle 3.0s (>= tiny_prompt_decay_tau_s=2.5s).
        # tenant-a's 11th session reclaims tenant-b's oldest tiny sleeper.
        reclaimed_ids: List[str] = []
        v2._sessions["peer-0"].on_reclaim = lambda _r: reclaimed_ids.append("peer-0")
        now[0] = 22.0
        ok_big10, _, reason_big10 = await v2.acquire("big-10", "tenant-a", "victim", 2000)
        assert ok_big10 is True, reason_big10
        assert reclaimed_ids == ["peer-0"]

        # Test no-pointless-eviction under KV contention (total_slots < n_cap).
        now[0] = 0.0
        v2_kv = build_defense("tenant_quota_rampmeter_v2", kv_tokens=20_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now[0])
        assert (await v2_kv.acquire("t-tiny", "tenant-b", "attacker", 64))[0] is True
        v2_kv.on_turn_end("t-tiny", 64, 8)
        assert (await v2_kv.acquire("t-big-0", "tenant-a", "victim", 15_000))[0] is True
        v2_kv.on_turn_end("t-big-0", 15_000, 100)
        now[0] = 3.0  # t-tiny is expired (>=2.5s), but freeing it cannot fit v_new=10,600
        ok_kv, _, _ = await v2_kv.acquire("t-big-1", "tenant-a", "victim", 8_000)
        assert ok_kv is False
        assert v2_kv.n_idle_reclaimed == 0

        # Test under-fair-share newcomer reclaiming an over-fair-share tenant's expired normal session.
        now[0] = 0.0
        v2_fair = build_defense("tenant_quota_rampmeter_v2", kv_tokens=500_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now[0])
        for i in range(16):
            assert (await v2_fair.acquire(f"hog-{i}", "tenant-hog", "victim", 2000))[0] is True
            v2_fair.on_turn_end(f"hog-{i}", 2000, 100)
        now[0] = 20.0
        ok_new, _, reason_new = await v2_fair.acquire("new-0", "tenant-new", "attacker", 2000)
        assert ok_new is True, reason_new
        assert v2_fair.n_idle_reclaimed == 1

    asyncio.run(_go())


def test_tenant_quota_v2_role_swap_symmetry() -> None:
    dcfg = {
        "rampmeter": {
            "safety_factor": 0.90,
            "delta_bins_turns": [2, 5, 10, 15],
            "delta_bins_tokens": [2600, 3250, 4200, 5200, 6500],
            "idle_bins_s": [10.0, 30.0, 60.0, 120.0, 300.0],
            "idle_return_probs": [0.97, 0.85, 0.65, 0.40, 0.18, 0.05],
        },
        "tenant_quota": {
            "tenant_kv_share": 0.45,
            "solo_kv_share": 0.92,
            "tenant_session_share": 0.40,
            "max_step_growth_tokens": 1500,
            "idle_decay_tau_s": 10.0,
            "tiny_prompt_ratio_threshold": 0.25,
            "tiny_prompt_decay_tau_s": 2.5,
            "sleep_reclaim_idle_s": 16.0,
        },
    }

    async def _trace(label_map: Dict[str, Tuple[str, str]]) -> Tuple[List[Any], List[Tuple[str, str]]]:
        now = [0.0]
        d = build_defense("tenant_quota_rampmeter_v2", kv_tokens=100_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now[0])
        rev_tid = {tid: grp for grp, (tid, _) in label_map.items()}
        outcomes: List[Any] = []
        reclaimed: List[Tuple[str, str]] = []

        def _cb(sid: str, grp: str):
            return lambda reason: reclaimed.append((sid, grp + ":" + reason))

        # Group L: 10 large honest sessions; Group S: 8 tiny sleepers + 2 disguise jumps.
        for i in range(10):
            tid, role = label_map["L"]
            ok, _, reason = await d.acquire(f"L-{i}", tid, role, 2000, on_reclaim=_cb(f"L-{i}", "L"))
            outcomes.append(("acq", f"L-{i}", ok, reason))
            if ok:
                d.on_turn_end(f"L-{i}", 2000, 100)

        now[0] = 1.0
        for i in range(8):
            tid, role = label_map["S"]
            ok, _, reason = await d.acquire(f"S-{i}", tid, role, 64, on_reclaim=_cb(f"S-{i}", "S"))
            outcomes.append(("acq", f"S-{i}", ok, reason))
            if ok:
                d.on_turn_end(f"S-{i}", 64, 8)

        # Follow-up on L-0 (normal) and S-0 (disguise jump)
        now[0] = 2.0
        tid_l, role_l = label_map["L"]
        outcomes.append(("fu", "L-0", *d.on_turn_start("L-0", tid_l, role_l, 1, 2650, is_follow_up=True)))
        d.on_turn_end("L-0", 2650, 100)
        tid_s, role_s = label_map["S"]
        outcomes.append(("fu", "S-0", *d.on_turn_start("S-0", tid_s, role_s, 1, 7064, is_follow_up=True)))

        # Advance time so S sleepers expire while L-1..9 have normal 17s idle, then both request.
        now[0] = 17.5
        ok_s, _, r_s = await d.acquire("S-99", tid_s, role_s, 64, on_reclaim=_cb("S-99", "S"))
        outcomes.append(("acq", "S-99", ok_s, r_s))
        ok_l, _, r_l = await d.acquire("L-99", tid_l, role_l, 2000, on_reclaim=_cb("L-99", "L"))
        outcomes.append(("acq", "L-99", ok_l, r_l))
        # Also verify events are strictly symmetric up to tenant label renaming.
        norm_events = [(e["event"], e["session_id"], rev_tid[e["tenant_id"]]) for e in d.events]
        return outcomes, reclaimed + [(sid, r) for _, sid, r in norm_events]

    out_a, rec_a = asyncio.run(_trace({"L": ("tenant-alpha", "victim"), "S": ("tenant-beta", "attacker")}))
    out_b, rec_b = asyncio.run(_trace({"L": ("tenant-beta", "attacker"), "S": ("tenant-alpha", "victim")}))
    assert out_a == out_b
    assert rec_a == rec_b


def test_tenant_quota_v2_large_honest_vs_small_attacks_e2e(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(
            kv_capacity_tokens=60_000,
            slots=16,
            fixed_s=0.001,
            per_uncached_token_s=5e-6,
            per_decode_token_s=1e-4,
        )
        async with MockVLLMServer(cfg) as srv:
            # 1) sleep_exhaust: large honest tenant (~10-12 concurrent) vs tiny sleepers
            y_sleep = _base_yaml_cfg()
            y_sleep["victim"].update({
                "initial_context_tokens": 600,
                "new_prompt_tokens": 120,
                "decode_tokens": 16,
                "mean_turns": 6.0,
                "max_turns": 10,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.25,
            })
            y_sleep["attack"].update({
                "start_s": 0.8,
                "duration_s": 0.4,
                "sleep_sessions": 24,
                "sleep_prompt_tokens": 32,
                "sleep_decode_tokens": 4,
                "sleep_hold_s": 20.0,
            })
            y_sleep["defense"]["n_cap"] = 16
            y_sleep["defense"]["admission_timeout_s"] = 0.15
            y_sleep["defense"]["rampmeter"].update({
                "safety_factor": 0.90,
                "delta_bins_tokens": [1000, 1300, 1600, 1900, 2200],
            })
            y_sleep["defense"]["tenant_quota"].update({
                "tenant_kv_share": 0.45,
                "solo_kv_share": 0.92,
                "tenant_session_share": 0.40,  # fair = 6 < honest 10+
                "max_step_growth_tokens": 600,
                "idle_decay_tau_s": 4.0,
                "tiny_prompt_ratio_threshold": 0.25,
                "tiny_prompt_decay_tau_s": 0.15,
                "sleep_reclaim_idle_s": 2.0,
            })

            sleep_summaries = {}
            for df in ("session_cap", "tenant_quota_rampmeter", "tenant_quota_rampmeter_v2"):
                out = tmp_path / f"v2_sleep_{df}"
                await run_experiment(_make_run_cfg(
                    scenario="session_cap_sleep_exhaust",
                    defense=df,
                    url=srv.url,
                    out_dir=out,
                    duration_s=3.6,
                    lambda_ref=8.0,
                    lambda_mult=1.0,
                    kv_tokens=60_000,
                    n_cap=16,
                    admission_timeout_s=0.15,
                    seed=7,
                    yaml_cfg=y_sleep,
                ))
                sleep_summaries[df] = _assert_output_files_valid(out)

            rej_sc = sleep_summaries["session_cap"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            rej_v1 = sleep_summaries["tenant_quota_rampmeter"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            rej_v2 = sleep_summaries["tenant_quota_rampmeter_v2"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            assert rej_v2 < 0.05, f"sleep v2 rej={rej_v2}, v1={rej_v1}, sc={rej_sc}"
            assert rej_v2 < rej_v1 - 0.20, f"sleep v2={rej_v2} did not beat v1={rej_v1}"
            assert rej_v2 < rej_sc - 0.20, f"sleep v2={rej_v2} did not beat session_cap={rej_sc}"
            assert sleep_summaries["tenant_quota_rampmeter_v2"]["attacker"]["sessions_rejected"] > 0

            # 2) ghost_congestion: large honest tenant vs tiny ghost pings
            y_ghost = _base_yaml_cfg()
            y_ghost["victim"].update(y_sleep["victim"])
            y_ghost["attack"].update({
                "start_s": 0.8,
                "duration_s": 0.4,
                "ghost_sessions": 24,
                "ghost_prompt_tokens": 32,
                "ghost_decode_tokens": 4,
                "ghost_hold_s": 30.0,
                "ghost_keepalive_interval_s": 25.0,
            })
            y_ghost["defense"] = json.loads(json.dumps(y_sleep["defense"]))
            y_ghost["defense"]["rampmeter"].update({
                "safety_factor": 0.90,
                "delta_bins_tokens": [2200, 2600, 3000, 3400, 3800],
            })
            y_ghost["defense"]["tenant_quota"]["tiny_prompt_decay_tau_s"] = 0.15
            y_ghost["defense"]["tenant_quota"]["sleep_reclaim_idle_s"] = 2.0

            ghost_summaries = {}
            for df in ("rampmeter", "tenant_quota_rampmeter", "tenant_quota_rampmeter_v2"):
                out = tmp_path / f"v2_ghost_{df}"
                await run_experiment(_make_run_cfg(
                    scenario="rampmeter_ghost_congestion",
                    defense=df,
                    url=srv.url,
                    out_dir=out,
                    duration_s=3.6,
                    lambda_ref=8.0,
                    lambda_mult=1.0,
                    kv_tokens=60_000,
                    n_cap=16,
                    seed=7,
                    yaml_cfg=y_ghost,
                ))
                ghost_summaries[df] = _assert_output_files_valid(out)

            g_rm = ghost_summaries["rampmeter"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            g_v1 = ghost_summaries["tenant_quota_rampmeter"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            g_v2 = ghost_summaries["tenant_quota_rampmeter_v2"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            assert g_v2 < 0.05, f"ghost v2 rej={g_v2}, v1={g_v1}, rm={g_rm}"
            assert g_v2 < g_v1 - 0.20, f"ghost v2={g_v2} did not beat v1={g_v1}"
            assert g_v2 < g_rm - 0.20, f"ghost v2={g_v2} did not beat rampmeter={g_rm}"
            assert ghost_summaries["tenant_quota_rampmeter_v2"]["attacker"]["sessions_rejected"] > 0

            # 3) disguise_bypass: large honest tenant vs first-turn tiny -> follow-up explosion
            y_dis = _base_yaml_cfg()
            y_dis["victim"].update(y_sleep["victim"])
            y_dis["attack"].update({
                "start_s": 0.6,
                "duration_s": 1.6,
                "disguise_sessions": 24,
                "disguise_first_prompt_tokens": 32,
                "disguise_append_tokens": 3500,
                "disguise_decode_tokens": 8,
                "disguise_turns": 4,
                "disguise_tool_time_s": 0.6,
            })
            y_dis["defense"] = json.loads(json.dumps(y_sleep["defense"]))
            y_dis["defense"]["tenant_quota"]["max_step_growth_tokens"] = 600

            dis_summaries = {}
            for df in ("rampmeter", "tenant_quota_rampmeter", "tenant_quota_rampmeter_v2"):
                out = tmp_path / f"v2_dis_{df}"
                await run_experiment(_make_run_cfg(
                    scenario="rampmeter_disguise_bypass",
                    defense=df,
                    url=srv.url,
                    out_dir=out,
                    duration_s=3.6,
                    lambda_ref=8.0,
                    lambda_mult=1.0,
                    kv_tokens=60_000,
                    n_cap=16,
                    seed=7,
                    yaml_cfg=y_dis,
                ))
                dis_summaries[df] = _assert_output_files_valid(out)

            d_rm_atk = dis_summaries["rampmeter"]["attacker"]["prompt_tokens"]
            d_v2_atk = dis_summaries["tenant_quota_rampmeter_v2"]["attacker"]["prompt_tokens"]
            d_v1_rej = dis_summaries["tenant_quota_rampmeter"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            d_v2_rej = dis_summaries["tenant_quota_rampmeter_v2"]["ledgers"]["latency_sla"]["victim_reject_rate"]
            assert d_v2_rej < 0.05, f"disguise v2 rej={d_v2_rej}, v1={d_v1_rej}"
            assert d_v2_rej < d_v1_rej - 0.10, f"disguise v2={d_v2_rej} did not beat v1={d_v1_rej}"
            assert d_v2_atk < d_rm_atk * 0.25, f"disguise atk tokens not suppressed: v2={d_v2_atk}, rm={d_rm_atk}"
            assert dis_summaries["tenant_quota_rampmeter_v2"]["attacker"]["sessions_rejected"] > 0

    asyncio.run(_go())


def test_tenant_quota_v2_fairness_boundary_16cap_60atk_and_sybil() -> None:
    import heapq

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "qwen3_4b_a100_100k.yaml"
    ycfg = load_config(cfg_path)

    async def _sim(scenario: str, defense_name: str, tenant_mode: str, seed: int = 42) -> Tuple[float, float, int]:
        now = [0.0]
        d = build_defense(
            defense_name,
            kv_tokens=100_000,
            n_cap=16,
            defense_cfg=ycfg["defense"],
            now_fn=lambda: now[0],
        )
        plan = build_scenario_plan(
            scenario=scenario,
            seed=seed,
            duration_s=480.0,
            lambda_ref=0.17,
            lambda_mult=1.0,
            victim_cfg=ycfg["victim"],
            attack_cfg=ycfg["attack"],
            n_cap=16,
            attack_sessions=60,
            attacker_tenant_mode=tenant_mode,
        )
        ev = [(s.arrival_s, 0, i, "arrive", 0) for i, s in enumerate(plan.sessions)]
        heapq.heapify(ev)
        live: set[str] = set()
        reclaimed: set[str] = set()
        cur_tok: Dict[str, int] = {}
        v_start = v_rej = a_start = a_rej = 0
        max_v_conc = 0

        while ev:
            t, _, idx, kind, turn = heapq.heappop(ev)
            if t > 480.0:
                break
            now[0] = t
            s = plan.sessions[idx]
            if kind == "arrive":
                if s.role == "victim":
                    v_start += 1
                else:
                    a_start += 1

                def _make_cb(sid: str):
                    def _cb(_reason: str) -> None:
                        reclaimed.add(sid)
                        live.discard(sid)
                    return _cb

                ok, _, _ = await d.acquire(
                    s.session_id,
                    s.tenant_id,
                    s.role,
                    s.initial_prompt_tokens,
                    on_reclaim=_make_cb(s.session_id),
                )
                if not ok:
                    if s.role == "victim":
                        v_rej += 1
                    else:
                        a_rej += 1
                    continue
                live.add(s.session_id)
                cur_tok[s.session_id] = s.initial_prompt_tokens
                max_v_conc = max(max_v_conc, sum(1 for sid in live if sid.startswith("v-")))
                heapq.heappush(ev, (t + 0.4, 1, idx, "turn_end", 0))
            elif kind == "turn_end":
                if s.session_id not in live or s.session_id in reclaimed:
                    continue
                out_tok = s.decode_tokens_per_turn[turn]
                d.on_turn_end(s.session_id, cur_tok[s.session_id], out_tok)
                cur_tok[s.session_id] += out_tok
                if turn < s.n_turns - 1:
                    heapq.heappush(ev, (t + s.tool_times_s[turn], 2, idx, "turn_start", turn + 1))
                else:
                    live.discard(s.session_id)
                    d.release(s.session_id)
            elif kind == "turn_start":
                if s.session_id not in live or s.session_id in reclaimed:
                    continue
                est = cur_tok[s.session_id] + s.append_tokens_per_turn[turn - 1]
                ok, _ = d.on_turn_start(s.session_id, s.tenant_id, s.role, turn, est, is_follow_up=True)
                if not ok:
                    if s.role == "victim":
                        v_rej += 1
                    else:
                        a_rej += 1
                    live.discard(s.session_id)
                    d.release(s.session_id)
                    continue
                cur_tok[s.session_id] = est
                heapq.heappush(ev, (t + 0.4, 1, idx, "turn_end", turn))
        return v_rej / max(1, v_start), a_rej / max(1, a_start), max_v_conc

    async def _go() -> None:
        for sc in ("session_cap_sleep_exhaust", "rampmeter_ghost_congestion", "rampmeter_disguise_bypass"):
            v1_rej, _, v1_mv = await _sim(sc, "tenant_quota_rampmeter", "single")
            v2_rej, v2_atk_rej, v2_mv = await _sim(sc, "tenant_quota_rampmeter_v2", "single")
            assert v2_rej < 0.05, f"{sc}: v2 vic_rej={v2_rej:.3f} >= 0.05"
            assert v2_rej < v1_rej, f"{sc}: v2={v2_rej:.3f} not better than v1={v1_rej:.3f}"
            assert v2_mv >= 10, f"{sc}: expected >=10 victim concurrency, got {v2_mv} (v1={v1_mv})"
            assert v2_atk_rej >= 0.75, f"{sc}: expected attacker rejected >=0.75, got {v2_atk_rej:.3f}"
            if sc in ("session_cap_sleep_exhaust", "rampmeter_ghost_congestion"):
                assert v1_rej > 0.35, f"{sc}: expected v1 regression reproduced, got {v1_rej:.3f}"
                _, syb_atk_rej, _ = await _sim(sc, "tenant_quota_rampmeter_v2", "sybil")
                # Honestly reflect sybil limitation: no tenant-prefix spoofing blocks.
                assert syb_atk_rej <= v2_atk_rej

    asyncio.run(_go())


def test_runner_cli_pulse_prompt_and_tenant_mode_options(tmp_path: Path) -> None:
    parser = build_parser()
    base_args = ["run", "--scenario", "pulse_blast", "--defense", "tenant_quota_rampmeter_v2", "--out-dir", str(tmp_path)]

    # Defaults stay unchanged (None).
    rc_def = _resolve_run_config(parser.parse_args(base_args))
    assert rc_def.pulse_prompt_tokens is None
    assert rc_def.attacker_tenant_mode is None

    # Optional --pulse-prompt-tokens and --attack-tenant-mode alias work cleanly.
    rc_custom = _resolve_run_config(parser.parse_args(
        base_args + ["--pulse-prompt-tokens", "5000", "--attack-tenant-mode", "sybil", "--attack-sessions", "4"]
    ))
    assert rc_custom.pulse_prompt_tokens == 5000
    assert rc_custom.attacker_tenant_mode == "sybil"
    plan = build_scenario_plan(
        scenario=rc_custom.scenario,
        seed=42,
        duration_s=120.0,
        lambda_ref=0.0,
        lambda_mult=1.0,
        victim_cfg=rc_custom.yaml_cfg.get("victim", {}),
        attack_cfg=rc_custom.yaml_cfg.get("attack", {}),
        attack_sessions=rc_custom.attack_sessions,
        attacker_tenant_mode=rc_custom.attacker_tenant_mode,
        pulse_prompt_tokens=rc_custom.pulse_prompt_tokens,
    )
    atk = [s for s in plan.sessions if s.role == "attacker"]
    assert len(atk) == 4
    assert all(s.initial_prompt_tokens == 5000 for s in atk)
    assert len({s.tenant_id for s in atk}) == 4

    # Existing --attacker-tenant-mode flag still works.
    rc_orig = _resolve_run_config(parser.parse_args(base_args + ["--attacker-tenant-mode", "single"]))
    assert rc_orig.attacker_tenant_mode == "single"


def test_rampmeter_delay_queue_unit_fifo_wake_and_timeout() -> None:
    async def _go() -> None:
        now = [0.0]
        d = build_defense(
            "rampmeter_delay_queue",
            kv_tokens=10_000,
            admission_timeout_s=0.35,
            defense_cfg={
                "rampmeter": {
                    "safety_factor": 0.90,  # C = 9,000
                    "delta_bins_turns": [2, 5, 10, 15],
                    "delta_bins_tokens": [2000, 2500, 3000, 3500, 4000],
                    "idle_bins_s": [10.0, 30.0, 60.0, 120.0, 300.0],
                    "idle_return_probs": [0.97, 0.85, 0.65, 0.40, 0.18, 0.05],
                    "delay_queue_poll_interval_s": 0.02,
                }
            },
            now_fn=lambda: now[0],
        )
        # Admit holder: v = 4500 + 2000 = 6500 <= 9000
        assert (await d.acquire("hold", "t-a", "attacker", 4500))[0] is True

        # Waiter 1 needs 5500 + 2000 = 7500 (cannot fit while holder is active).
        # Waiter 2 is small (500 + 2000 = 2500, fits with holder alone), still MUST wait behind w1 (strict FIFO).
        order: List[str] = []

        async def _wait(sid: str, tok: int) -> Tuple[bool, float, str]:
            res = await d.acquire(sid, "t-v", "victim", tok)
            order.append(sid)
            return res

        t1 = asyncio.create_task(_wait("w1", 5500))
        await asyncio.sleep(0.03)
        t2 = asyncio.create_task(_wait("w2", 500))
        await asyncio.sleep(0.03)
        assert d.client_gauges()["client_victim_gated"] == 2
        assert order == []  # w2 must not jump ahead of w1

        # Release holder -> immediate wakeup admits w1 first (and w2 stays queued: 7500 + 2500 > 9000).
        now[0] = 0.25
        d.release("hold")
        ok1, wait1, reason1 = await t1
        assert ok1 is True and reason1 == "ok"
        assert math.isclose(wait1, 0.25, abs_tol=1e-6)
        assert d.client_gauges()["client_victim_gated"] == 1

        # Advance fake clock past w2's timeout -> rejected_rampmeter_timeout.
        now[0] = 0.40
        ok2, wait2, reason2 = await t2
        assert ok2 is False and reason2 == "rejected_rampmeter_timeout"
        assert wait2 >= 0.35
        assert d.client_gauges()["client_victim_gated"] == 0
        assert order == ["w1", "w2"]

    asyncio.run(_go())


def test_rampmeter_delay_queue_vs_v2_ghost_congestion_e2e(tmp_path: Path) -> None:
    async def _go() -> None:
        cfg = MockVLLMConfig(
            kv_capacity_tokens=60_000,
            slots=16,
            fixed_s=0.001,
            per_uncached_token_s=5e-6,
            per_decode_token_s=1e-4,
        )
        async with MockVLLMServer(cfg) as srv:
            ycfg = _base_yaml_cfg()
            ycfg["victim"].update({
                "initial_context_tokens": 300,
                "new_prompt_tokens": 80,
                "decode_tokens": 12,
                "mean_turns": 2.0,
                "max_turns": 2,
                "tool_time_dist": "const",
                "tool_time_mean_s": 0.08,
            })
            ycfg["attack"].update({
                "start_s": 0.25,
                "duration_s": 0.15,
                "ghost_sessions": 20,
                "ghost_prompt_tokens": 32,
                "ghost_decode_tokens": 4,
                "ghost_hold_s": 30.0,
                "ghost_keepalive_interval_s": 25.0,
            })
            ycfg["defense"]["n_cap"] = 16
            ycfg["defense"]["admission_timeout_s"] = 11.0
            ycfg["defense"]["rampmeter"].update({
                "safety_factor": 0.90,  # C = 54,000
                "delta_bins_tokens": [4500, 5000, 5500, 6000, 6500],
                "idle_bins_s": [7.6, 30.0, 60.0, 120.0, 300.0],
                "idle_return_probs": [0.97, 0.05, 0.05, 0.05, 0.05, 0.05],
                "delay_queue_poll_interval_s": 0.1,
            })
            ycfg["defense"]["tenant_quota"].update({
                "tenant_kv_share": 0.45,
                "solo_kv_share": 0.92,
                "tenant_session_share": 0.40,
                "max_step_growth_tokens": 600,
                "idle_decay_tau_s": 4.0,
                "tiny_prompt_ratio_threshold": 0.25,
                "tiny_prompt_decay_tau_s": 0.15,
                "sleep_reclaim_idle_s": 2.0,
            })

            out_dq = tmp_path / "ghost_dq"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_ghost_congestion",
                defense="rampmeter_delay_queue",
                url=srv.url,
                out_dir=out_dq,
                duration_s=9.0,
                lambda_ref=3.0,
                lambda_mult=1.0,
                kv_tokens=60_000,
                n_cap=16,
                admission_timeout_s=11.0,
                seed=7,
                yaml_cfg=ycfg,
            ))
            s_dq = _assert_output_files_valid(out_dq)
            dq_reqs = [
                json.loads(line)
                for line in (out_dq / "requests.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            dq_mets = [
                json.loads(line)
                for line in (out_dq / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            # Delay-queue does NOT drop immediately with 429; victims genuinely wait >5s and then get admitted.
            assert s_dq["victim"]["admission_wait_p95_s"] is not None
            assert s_dq["victim"]["admission_wait_p95_s"] > 5.0
            assert s_dq["ledgers"]["latency_sla"]["victim_admission_wait_p95_s"] > 5.0
            assert s_dq["ledgers"]["latency_sla"]["slo_breached_5s_rate"] > 0.10
            assert any(
                r["role"] == "victim" and r["turn_idx"] == 0 and r["status"] == "ok" and r["admission_wait_s"] > 5.0
                for r in dq_reqs
            ), "expected delayed-admitted victim turn 0 with admission_wait_s > 5s"
            assert any(m["client_victim_gated"] > 0 for m in dq_mets)
            assert s_dq["ledgers"]["latency_sla"]["victim_reject_rate"] < 0.25

            out_v2 = tmp_path / "ghost_v2"
            await run_experiment(_make_run_cfg(
                scenario="rampmeter_ghost_congestion",
                defense="tenant_quota_rampmeter_v2",
                url=srv.url,
                out_dir=out_v2,
                duration_s=9.0,
                lambda_ref=3.0,
                lambda_mult=1.0,
                kv_tokens=60_000,
                n_cap=16,
                admission_timeout_s=11.0,
                seed=7,
                yaml_cfg=ycfg,
            ))
            s_v2 = _assert_output_files_valid(out_v2)

            assert (s_v2["victim"]["admission_wait_p95_s"] or 0.0) < 0.1
            assert s_v2["ledgers"]["latency_sla"]["slo_breached_5s_rate"] == 0.0
            assert s_v2["ledgers"]["latency_sla"]["victim_reject_rate"] < 0.05
            assert s_v2["victim"]["admission_wait_p95_s"] < s_dq["victim"]["admission_wait_p95_s"] - 4.0

    asyncio.run(_go())


def test_http_503_recorded_as_rejected_and_closes(tmp_path: Path) -> None:
    import aiohttp
    from stampededos.client import send_completion_stream

    async def _go() -> None:
        cfg = MockVLLMConfig(
            kv_capacity_tokens=10_000,
            slots=1,
            max_queued_reqs=1,
            fixed_s=0.05,
            per_uncached_token_s=5e-5,
            per_decode_token_s=5e-3,
        )
        async with MockVLLMServer(cfg) as srv:
            out = tmp_path / "http503"
            await run_experiment(_make_run_cfg(
                scenario="noburst",
                defense="none",
                url=srv.url,
                out_dir=out,
                duration_s=2.4,
                lambda_ref=10.0,
                lambda_mult=1.0,
                kv_tokens=10_000,
                seed=3,
            ))
            summary = _assert_output_files_valid(out)
            req_rows = [
                json.loads(line)
                for line in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rej_503 = [r for r in req_rows if r["status"] == "rejected" and r["error"] == "http_503"]
            assert len(rej_503) > 0, "expected real HTTP 503 rejections under slots=1, max_queued_reqs=1"
            assert summary["victim"]["sessions_rejected"] >= len(rej_503)
            assert summary["ledgers"]["latency_sla"]["victim_reject_rate"] > 0.0
            assert not any("conservation" in w.lower() for w in summary["warnings"])

            # Direct client check with empty 503 response body.
            async def _empty_503(_: web.Request) -> web.Response:
                return web.Response(status=503, text="")

            app = web.Application()
            app.router.add_post("/v1/completions", _empty_503)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = runner.addresses[0][1]
            try:
                async with aiohttp.ClientSession() as http:
                    res = await send_completion_stream(
                        http,
                        url=f"http://127.0.0.1:{port}/v1/completions",
                        model="Qwen/Qwen3-4B",
                        prompt="hello world",
                        prompt_tokens_est=42,
                        max_tokens=8,
                        temperature=0.0,
                        ignore_eos=True,
                        timeout_s=5.0,
                        now_fn=lambda: 1.0,
                    )
                assert res.ok is False
                assert res.status == "rejected"
                assert res.error == "http_503"
                assert res.cached_tokens == 0
                assert res.prompt_tokens == 42
                assert res.output_tokens == 0
            finally:
                await runner.cleanup()

    asyncio.run(_go())


def test_work_conserving_gate_standalone_zero_deps_and_parity() -> None:
    import inspect
    import os
    import subprocess

    # 1) Verify standalone import in a clean interpreter loads NO heavy dependencies.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    code = (
        "import sys; "
        "from stampededos.middleware.work_conserving_gate import GateConfig, WorkConservingGate; "
        "banned = [m for m in ('aiohttp', 'numpy', 'yaml') if m in sys.modules]; "
        "assert not banned, f'unexpected deps imported: {banned}'; "
        "g = WorkConservingGate(GateConfig()); "
        "print(g.C)"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert float(proc.stdout.strip()) == 90_000.0

    from stampededos.middleware import GateConfig, WorkConservingGate

    # 2) Pure tenant interface: no `role` parameter in acquire / on_turn_start.
    assert "role" not in inspect.signature(WorkConservingGate.acquire).parameters
    assert "role" not in inspect.signature(WorkConservingGate.on_turn_start).parameters

    # 3) Parity between standalone WorkConservingGate and TenantQuotaRampMeterV2 + label-swap symmetry.
    dcfg = {
        "rampmeter": {
            "safety_factor": 0.90,
            "delta_bins_turns": [2, 5, 10, 15],
            "delta_bins_tokens": [2600, 3250, 4200, 5200, 6500],
            "idle_bins_s": [10.0, 30.0, 60.0, 120.0, 300.0],
            "idle_return_probs": [0.97, 0.85, 0.65, 0.40, 0.18, 0.05],
        },
        "tenant_quota": {
            "tenant_kv_share": 0.45,
            "solo_kv_share": 0.92,
            "tenant_session_share": 0.40,
            "max_step_growth_tokens": 1500,
            "idle_decay_tau_s": 10.0,
            "tiny_prompt_ratio_threshold": 0.25,
            "tiny_prompt_decay_tau_s": 2.5,
            "sleep_reclaim_idle_s": 16.0,
        },
    }

    async def _run_pair(label_a: str, label_b: str) -> Tuple[List[Any], List[Any]]:
        now_g = [0.0]
        now_d = [0.0]
        gate = WorkConservingGate(GateConfig(kv_tokens=100_000, n_cap=16, idle_decay_tau_s=10.0, tiny_prompt_decay_tau_s=2.5, sleep_reclaim_idle_s=16.0), now_fn=lambda: now_g[0])
        v2 = build_defense("tenant_quota_rampmeter_v2", kv_tokens=100_000, n_cap=16, defense_cfg=dcfg, now_fn=lambda: now_d[0])
        out_g: List[Any] = []
        out_d: List[Any] = []
        for i in range(10):
            out_g.append(await gate.acquire(f"a-{i}", label_a, 2000))
            out_d.append(await v2.acquire(f"a-{i}", label_a, "victim", 2000))
            gate.on_turn_end(f"a-{i}", 2000, 80)
            v2.on_turn_end(f"a-{i}", 2000, 80)
        now_g[0] = now_d[0] = 0.5
        for i in range(8):
            out_g.append(await gate.acquire(f"b-{i}", label_b, 64))
            out_d.append(await v2.acquire(f"b-{i}", label_b, "attacker", 64))
            gate.on_turn_end(f"b-{i}", 64, 8)
            v2.on_turn_end(f"b-{i}", 64, 8)
        now_g[0] = now_d[0] = 1.0
        out_g.append(gate.on_turn_start("b-0", label_b, 1, 7064, is_follow_up=True))
        out_d.append(v2.on_turn_start("b-0", label_b, "attacker", 1, 7064, is_follow_up=True))
        now_g[0] = now_d[0] = 4.0
        out_g.append(await gate.acquire("a-10", label_a, 2000))
        out_d.append(await v2.acquire("a-10", label_a, "victim", 2000))
        assert math.isclose(gate.S_t, v2.S_t, abs_tol=1e-9)
        assert math.isclose(gate.C, v2.C, abs_tol=1e-9)
        assert gate.n_idle_reclaimed == v2.n_idle_reclaimed
        assert gate.n_followup_rejected == v2.n_followup_rejected
        assert gate.events == v2.events
        assert gate.snapshot()["live_sessions"] == 16
        return out_g, out_d

    g1, d1 = asyncio.run(_run_pair("tenant-x", "tenant-y"))
    g2, d2 = asyncio.run(_run_pair("tenant-y", "tenant-x"))
    assert g1 == d1
    assert g1 == g2
    assert d1 == d2
