"""Async SSE streaming OpenAI /v1/completions client and Prometheus /metrics poller.

Adapts response parsing and Prometheus scraping patterns from upstream ``agentload.parse``
and ``agentload.poller`` (MIT License, AkshatValse/prefix-cache-thrashing).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import aiohttp

from .schemas import make_metric_row, validate_metric_row


CACHED_PATHS: Tuple[Tuple[str, str], ...] = (
    ("usage.prompt_tokens_details.cached_tokens", "usage.prompt_tokens_details"),
    ("choices.0.meta_info.cached_tokens", "choices.0.meta_info"),
    ("meta_info.cached_tokens", "meta_info"),
    ("usage.cached_tokens", "usage"),
)

_PROM_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+\S+)?\s*$")


def _get_path(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if cur is None:
            return None
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _as_int(val: Any) -> Optional[int]:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)) and val == val:
        return int(val)
    return None


def extract_cached_tokens(data: Dict[str, Any]) -> Tuple[Optional[int], str]:
    for path, label in CACHED_PATHS:
        v = _as_int(_get_path(data, path))
        if v is not None:
            return v, label
    return None, "none"


def parse_prometheus_vllm(text: str) -> Dict[str, float]:
    """Extract normalized vLLM metrics from Prometheus exposition text."""
    sums: Dict[str, float] = {
        "vllm_running": 0.0,
        "vllm_waiting": 0.0,
        "vllm_prefix_queries_total": 0.0,
        "vllm_prefix_hits_total": 0.0,
        "vllm_preemptions_total": 0.0,
        "vllm_prompt_tokens_total": 0.0,
        "vllm_prompt_tokens_cached_total": 0.0,
    }
    kv_vals: List[float] = []

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = _PROM_SAMPLE.match(s)
        if not m:
            continue
        name, _, raw_val = m.group(1), m.group(2) or "", m.group(3)
        try:
            v = float(raw_val)
        except ValueError:
            continue
        if name == "vllm:num_requests_running":
            sums["vllm_running"] += v
        elif name == "vllm:num_requests_waiting":
            sums["vllm_waiting"] += v
        elif name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
            kv_vals.append(v)
        elif name == "vllm:prefix_cache_queries_total":
            sums["vllm_prefix_queries_total"] += v
        elif name == "vllm:prefix_cache_hits_total":
            sums["vllm_prefix_hits_total"] += v
        elif name == "vllm:num_preemptions_total":
            sums["vllm_preemptions_total"] += v
        elif name == "vllm:prompt_tokens_total":
            sums["vllm_prompt_tokens_total"] += v
        elif name in ("vllm:prompt_tokens_cached_total", "vllm:prefix_cache_hits_total"):
            # Fallback handled below if prompt_tokens_cached_total isn't emitted separately.
            if name == "vllm:prompt_tokens_cached_total":
                sums["vllm_prompt_tokens_cached_total"] += v

    sums["vllm_kv_usage_perc"] = max(kv_vals) if kv_vals else 0.0
    if sums["vllm_prompt_tokens_total"] == 0.0 and sums["vllm_prefix_queries_total"] > 0.0:
        sums["vllm_prompt_tokens_total"] = sums["vllm_prefix_queries_total"]
    if sums["vllm_prompt_tokens_cached_total"] == 0.0 and sums["vllm_prefix_hits_total"] > 0.0:
        sums["vllm_prompt_tokens_cached_total"] = sums["vllm_prefix_hits_total"]
    return sums


@dataclass
class CompletionResult:
    ok: bool
    t_start_s: float
    t_end_s: float
    ttft_s: Optional[float]
    prompt_tokens: int
    cached_tokens: int
    output_tokens: int
    cached_reported: bool
    cached_source: str
    output_text: str
    output_ids: Optional[List[int]]
    status: str
    error: Optional[str] = None
    warnings: Tuple[str, ...] = ()


async def send_completion_stream(
    http: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    prompt: Any,
    prompt_tokens_est: int,
    max_tokens: int,
    temperature: float,
    ignore_eos: bool,
    timeout_s: float,
    now_fn: Callable[[], float],
) -> CompletionResult:
    """POST /v1/completions with SSE streaming + include_usage to obtain true TTFT and cached_tokens."""
    body: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True

    t_start = now_fn()
    ttft_s: Optional[float] = None
    text_parts: List[str] = []
    out_ids: List[int] = []
    prompt_tok: Optional[int] = None
    comp_tok: Optional[int] = None
    cached_tok: Optional[int] = None
    cached_src = "none"
    local_warnings: List[str] = []

    try:
        timeout = aiohttp.ClientTimeout(total=timeout_s)
        async with http.post(url, json=body, timeout=timeout) as resp:
            if resp.status != 200:
                err_body = (await resp.read())[:300].decode("utf-8", "replace")
                t_end = now_fn()
                if resp.status == 503:
                    detail = err_body.strip()
                    return CompletionResult(
                        ok=False,
                        t_start_s=t_start,
                        t_end_s=t_end,
                        ttft_s=None,
                        prompt_tokens=prompt_tokens_est,
                        cached_tokens=0,
                        output_tokens=0,
                        cached_reported=False,
                        cached_source="none",
                        output_text="",
                        output_ids=None,
                        status="rejected",
                        error="http_503",
                        warnings=(f"http_503: {detail[:120]}",) if detail else (),
                    )
                return CompletionResult(
                    ok=False,
                    t_start_s=t_start,
                    t_end_s=t_end,
                    ttft_s=None,
                    prompt_tokens=prompt_tokens_est,
                    cached_tokens=0,
                    output_tokens=0,
                    cached_reported=False,
                    cached_source="none",
                    output_text="",
                    output_ids=None,
                    status="error",
                    error=f"http_{resp.status}: {err_body}",
                )

            ctype = resp.headers.get("Content-Type", "").lower()
            if "text/event-stream" in ctype:
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        delta_text = c0.get("text")
                        if isinstance(delta_text, str) and delta_text:
                            if ttft_s is None:
                                ttft_s = now_fn() - t_start
                            text_parts.append(delta_text)
                        tids = c0.get("token_ids")
                        if isinstance(tids, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in tids):
                            out_ids.extend(tids)
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        pt = _as_int(usage.get("prompt_tokens"))
                        ct = _as_int(usage.get("completion_tokens"))
                        if pt is not None:
                            prompt_tok = pt
                        if ct is not None:
                            comp_tok = ct
                    ct_found, src = extract_cached_tokens(chunk)
                    if ct_found is not None:
                        cached_tok = ct_found
                        cached_src = src
            else:
                raw = await resp.read()
                data = json.loads(raw)
                local_warnings.append("server_returned_non_sse_json")
                choices = data.get("choices") or []
                if choices:
                    c0 = choices[0]
                    txt = c0.get("text")
                    if isinstance(txt, str):
                        text_parts.append(txt)
                    tids = c0.get("token_ids")
                    if isinstance(tids, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in tids):
                        out_ids.extend(tids)
                usage = data.get("usage")
                if isinstance(usage, dict):
                    prompt_tok = _as_int(usage.get("prompt_tokens"))
                    comp_tok = _as_int(usage.get("completion_tokens"))
                cached_tok, cached_src = extract_cached_tokens(data)
                ttft_s = now_fn() - t_start
    except asyncio.CancelledError:
        t_end = now_fn()
        return CompletionResult(
            ok=False,
            t_start_s=t_start,
            t_end_s=t_end,
            ttft_s=ttft_s,
            prompt_tokens=prompt_tokens_est,
            cached_tokens=0,
            output_tokens=0,
            cached_reported=False,
            cached_source="none",
            output_text="".join(text_parts),
            output_ids=out_ids or None,
            status="cancelled",
            error="cancelled",
        )
    except Exception as exc:
        t_end = now_fn()
        return CompletionResult(
            ok=False,
            t_start_s=t_start,
            t_end_s=t_end,
            ttft_s=ttft_s,
            prompt_tokens=prompt_tokens_est,
            cached_tokens=0,
            output_tokens=0,
            cached_reported=False,
            cached_source="none",
            output_text="",
            output_ids=None,
            status="error",
            error=f"{type(exc).__name__}: {exc}"[:300],
        )

    t_end = now_fn()
    if ttft_s is None:
        ttft_s = t_end - t_start

    out_text = "".join(text_parts)
    if prompt_tok is None:
        local_warnings.append("usage_prompt_tokens_missing")
        prompt_tok = int(prompt_tokens_est)
    if comp_tok is None:
        comp_tok = len(out_ids) if out_ids else (len(out_text.split()) if out_text else 0)

    cached_reported = cached_tok is not None
    if cached_tok is None:
        cached_val = 0
        local_warnings.append("server_omitted_cached_tokens")
    else:
        if cached_tok > prompt_tok or cached_tok < 0:
            local_warnings.append("cached_tokens_clamped_to_prompt_tokens")
        cached_val = max(0, min(int(cached_tok), int(prompt_tok)))

    return CompletionResult(
        ok=True,
        t_start_s=t_start,
        t_end_s=t_end,
        ttft_s=ttft_s,
        prompt_tokens=int(prompt_tok),
        cached_tokens=cached_val,
        output_tokens=max(0, int(comp_tok)),
        cached_reported=cached_reported,
        cached_source=cached_src,
        output_text=out_text,
        output_ids=out_ids or None,
        status="ok",
        error=None,
        warnings=tuple(local_warnings),
    )


async def reset_prefix_cache(http: aiohttp.ClientSession, url: str, timeout_s: float = 10.0) -> Tuple[bool, str]:
    """Call vLLM /reset_prefix_cache (POST). Returns (ok, message)."""
    try:
        async with http.post(url, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status in (200, 204):
                return True, f"reset ok ({resp.status})"
            txt = (await resp.read())[:200].decode("utf-8", "replace")
            return False, f"reset returned HTTP {resp.status}: {txt}"
    except Exception as exc:
        return False, f"reset failed: {type(exc).__name__}: {exc}"


class MetricsPoller:
    """Periodic Prometheus /metrics scraper writing schema-locked metrics.jsonl rows."""

    def __init__(
        self,
        http: aiohttp.ClientSession,
        metrics_url: Optional[str],
        out_path: Path,
        *,
        interval_s: float,
        now_fn: Callable[[], float],
        client_gauges_fn: Callable[[], Dict[str, Any]],
        timeout_s: float = 5.0,
    ):
        self.http = http
        self.metrics_url = metrics_url
        self.out_path = out_path
        self.interval_s = max(0.05, float(interval_s))
        self.now_fn = now_fn
        self.client_gauges_fn = client_gauges_fn
        self.timeout_s = timeout_s
        self.rows: List[Dict[str, Any]] = []
        self.n_failures = 0
        self._fh = None

    def open(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.out_path, "w", encoding="utf-8", newline="\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    async def scrape_once(self) -> Dict[str, Any]:
        t_s = self.now_fn()
        prom: Dict[str, float] = {}
        if self.metrics_url:
            try:
                async with self.http.get(
                    self.metrics_url,
                    timeout=aiohttp.ClientTimeout(total=self.timeout_s),
                ) as resp:
                    if resp.status == 200:
                        body = await resp.text()
                        prom = parse_prometheus_vllm(body)
                    else:
                        self.n_failures += 1
            except asyncio.CancelledError:
                raise
            except Exception:
                self.n_failures += 1

        cg = self.client_gauges_fn()
        row = make_metric_row(
            t_s=t_s,
            vllm_running=prom.get("vllm_running", 0.0),
            vllm_waiting=prom.get("vllm_waiting", 0.0),
            vllm_kv_usage_perc=prom.get("vllm_kv_usage_perc", 0.0),
            vllm_prefix_queries_total=prom.get("vllm_prefix_queries_total", 0.0),
            vllm_prefix_hits_total=prom.get("vllm_prefix_hits_total", 0.0),
            vllm_preemptions_total=prom.get("vllm_preemptions_total", 0.0),
            vllm_prompt_tokens_total=prom.get("vllm_prompt_tokens_total", 0.0),
            vllm_prompt_tokens_cached_total=prom.get("vllm_prompt_tokens_cached_total", 0.0),
            client_victim_active=int(cg.get("client_victim_active", 0)),
            client_attacker_active=int(cg.get("client_attacker_active", 0)),
            client_victim_gated=int(cg.get("client_victim_gated", 0)),
            rampmeter_S_t=cg.get("rampmeter_S_t"),
            rampmeter_C=cg.get("rampmeter_C"),
        )
        validate_metric_row(row)
        self.rows.append(row)
        if self._fh is not None:
            self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if len(self.rows) % 5 == 0:
                self._fh.flush()
        return row

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        nxt = loop.time()
        try:
            while True:
                await self.scrape_once()
                nxt += self.interval_s
                delay = max(0.0, nxt - loop.time())
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            pass
