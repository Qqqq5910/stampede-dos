# StampedeDoS

[中文技术长文 (article_zh.md)](docs/article_zh.md) · [完整 23 场中文实验报告 (stampede_dos_v036_report.md)](docs/stampede_dos_v036_report.md) · [HN / r/LocalLLaMA Post Notes](docs/hn_post_en.md) · [vLLM `QueueOverflowError` Bug Draft](docs/vllm_queue_overflow_issue_draft.md)

Open benchmark suite and zero-dependency work-conserving admission-control middleware (`WorkConservingGate`) for evaluating prefix-cache thrashing, control-plane admission blind spots, and native `vLLM 0.36.0` queueing flags on single-GPU serving (`MIT`).

## Scope & Attribution

StampedeDoS builds on prior public work and is **not** a claim against commercial APIs or production multi-node clusters:

- **Papers**:
  - *Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving* (`arXiv:2612.29390`)
  - *Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving* (`RampMeter`, `arXiv:2612.38927`)
- **Upstream benchmark patterns (MIT)**: adapted from [`AkshatValse/prefix-cache-thrashing`](https://github.com/AkshatValse/prefix-cache-thrashing) (workload scheduling, common-random-numbers prompts, `cached_tokens` parsing, Prometheus scraping, and FIFO session-gate scaffolding).
- **Proxy disclosure**: `arXiv:2612.38927` does not publish its full numerical bucket table. Our `RampMeter` and `RampMeterDelayQueue` implementations follow the paper's public admission structure with configurable proxy constants calibrated to `kv_tokens=100,000` in [`configs/qwen3_4b_a100_100k.yaml`](configs/qwen3_4b_a100_100k.yaml).

## Key Findings (23 Verified Single-GPU `vLLM 0.36.0` Runs)

Hardware: single `NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3-4B`, `vLLM 0.36.0`, `--num-gpu-blocks-override 6250 --block-size 16` (`100,000` nominal KV tokens; `99,984` usable), `--enable-prefix-caching --enable-chunked-prefill`, `480s` window, `seed=42`. Full 23-run dataset (`18` base + `5` supplement runs; `1` timed-out partial directory excluded) lives in [`docs/stampede_dos_v036_report.md`](docs/stampede_dos_v036_report.md).

1. **Control-plane blind spots (`λ = 0.17`, `60` attacker sessions)**: low-token keepalive sessions (`$0.0014` off-peak counterfactual API cost) inflated the proxy's `S(t)` above `C = 90k` tokens for `219` samples (`peak 130.1k`) while real GPU KV usage peaked at `39.4%` (`14.5%` at peak `S(t)`) and `vllm_waiting` stayed at `0`. Under immediate rejection (`rampmeter`), Victim reject rate hit `51.9%` (`40/77`, GPU cost `2.09×` baseline). Under the paper-style `60s` FIFO delay queue (`rampmeter_delay_queue`, paired with native `--watermark 0.15 --max-num-queued-reqs 16`), native flags did not intervene (`v503 = 0, a503 = 0`), `80.9%` of Victim sessions breached `5s` admission SLA (`aw50 = 55.103s, aw95 = 60.001s`), `41.6%` (`32/77`) timed out, and GPU cost remained `2.09×` (`$0.00859`/session).
2. **Static quotas can amplify harm (`v1`)**: halving a tenant's KV quota as soon as a second tenant appears pushed `sleep_exhaust` Victim rejections to `63.6%` (`49/77`, GPU `2.96×`) even when real GPU KV stayed at `0%–29%`.
3. **Work-conserving gating (`v2`)**: across `sleep_exhaust`, `disguise_bypass`, and `ghost_congestion`, `WorkConservingGate` lowered Victim reject rates to `6.5%–13.0%` (`9.1%` under Sybil; `13.0%` in the paired delay-queue supplement with `aw50 = aw95 = 0.000s`, `0.0%` 5s SLO breaches) and returned GPU cost to `1.06×–1.13×`.
4. **Native `vLLM 0.36.0` flags protect the data plane, not control-plane ghost congestion (`λ = 0.20`, `30×6k` `$0.0273` burst)**:
   - `--watermark 0.15` alone did not shed the `3s` burst (`a503 = 0/30`, `v503 = 0`, `max_wq = 19`, `ttft_max = 6.623s`).
   - `--max-num-queued-reqs 16` shed `17/30` attacker requests via explicit `HTTP 503` **plus `1` attacker via in-band `HTTP 200` SSE `QueueOverflowError`** (`a-pulse-00011` → `18/30` attacker overflows, `12` truly completed), cut `max_wq` (`19 → 4`) and `ttft_max` (`6.313s → 1.042s`), with `2/91` (`2.2%`) Victim HTTP `503`s (`20` total overflows).
   - Combining both native flags kept `17/30` attacker HTTP `503` + `0` Victim HTTP `503` (`ttft_p95 = 0.175s`, `ttft_max = 1.037s`, GPU `$0.00360` / `1.00×`), **plus `2` in-band `HTTP 200` SSE `QueueOverflowError`s** (`a-pulse-00011` AND honest Victim `v-00010` turn 11 → `18` attacker + `1` Victim = `19` total overflows; see SSE caveat below).

### Selected Runs Across Three Separate Ledgers

> API bill (`atk$` / `vic$`) uses counterfactual 2026-12 `deepseek_v41_flash_offpeak` list pricing (`$0.15` uncached / `$0.003` cached / `$0.60` output per 1M tokens) and **is not** self-hosted GPU cost. `GPU $/sess` uses Modal A100-40GB rental (`$2.19/hr`) per completed Victim session (Lambda `$1.99/hr` scales by the exact same multiplier).

#### A. Control-Plane Scenarios (`λ = 0.17`, `60` attacker sessions, baseline `noburst_017` = `$0.00411`/sess)

| Scenario | Defense / Flags | Victim Comp / Rej | Rej Rate | `atk$` (off-peak) | `GPU $/sess` (× base) | FU Hit (all)* | TTFT P95 | Wait P50 / P95 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `noburst` | `none` | 71 / 0 | 0.0% | — | $0.00411 (1.00×) | 0.915 | 0.147s | 0.000 / 0.000s | baseline (`max KV 66.5%`, `wq 0`) |
| `sleep_exhaust` | `session_cap` (`n_cap=16`) | 37 / 35 | 45.5% | $0.0002 | $0.00789 (1.92×) | 0.927 | 0.137s | 3.191 / 5.001s | `782` attacker prompt tok |
| `sleep_exhaust` | `v1` (static quota) | 24 / 49 | 63.6% | $0.0001 | $0.01217 (2.96×) | 0.916 | 0.116s | 0.000 / 0.000s | `23` Victim follow-ups blocked |
| `sleep_exhaust` | `v2` (work-conserving) | 64 / 9 | 11.7% | $0.0002 | $0.00456 (1.11×) | 0.922 | 0.144s | 0.000 / 0.000s | `0` Victim follow-ups blocked |
| `disguise_bypass` | `rampmeter` (proxy) | 56 / 17 | 22.1% | $0.0553 | $0.00521 (1.27×) | 0.909 | 0.132s | 0.000 / 0.000s | `S(t)` hit `255%×C`, `KV 96.1%` |
| `disguise_bypass` | `v2` (work-conserving) | 63 / 10 | 13.0% | $0.0012 | $0.00463 (1.13×) | 0.923 | 0.142s | 0.000 / 0.000s | `60/60` growth bursts blocked |
| `ghost_congestion` | `rampmeter` (fail-fast) | 34 / 40 | 51.9% | $0.0014 | $0.00859 (2.09×) | 0.927 | 0.138s | 0.000 / 0.000s | `max KV 39.4%`, `wq 0` |
| `ghost_congestion` | `rampmeter_delay_queue` + `wm0.15` + `mqr16` | 34 / 32 | 41.6% | $0.0019 | $0.00859 (2.09×) | 0.924 | 0.143s | 55.103 / 60.001s | **`80.9%` >5s SLA**, `v503=0, a503=0` |
| `ghost_congestion` | `v2` (single-tenant) | 67 / 5 | 6.5% | $0.0010 | $0.00436 (1.06×) | 0.919 | 0.140s | 0.000 / 0.000s | `49/60` attacker blocked (`11` adm) |
| `ghost_congestion` | `v2` (Sybil tenant IDs) | 66 / 7 | 9.1% | $0.0012 | $0.00442 (1.08×) | 0.920 | 0.137s | 0.000 / 0.000s | `24/60` attacker blocked (`36` adm) |
| `ghost_congestion` | `v2` + `wm0.15` + `mqr16` | 63 / 10 | 13.0% | $0.0011 | $0.00463 (1.13×) | 0.923 | 0.137s | 0.000 / 0.000s | `0.0%` >5s SLA, `49/60` blocked |

> *`FU Hit (all)` is `victim.follow_up_hit_rate_overall` (**excl. turn 0**); all-request hit rate incl. turn 0 is `2.34–3.98pp` lower across these runs.

#### B. Data-Plane Burst & Native `vLLM 0.36.0` Flags (`λ = 0.20`, `30×6k` = `$0.0273` off-peak, baseline `dp_noburst_020` = `$0.00360`/sess)

| Scenario / Window | `vLLM 0.36.0` Flags | `vic$` / `atk$` | `GPU $/sess` (× base) | FU Hit (all)* | TTFT P95 / Max | `max wq` / `max KV` | `a503` / `v503` (+ SSE overflow) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dp_noburst_020` | default | $0.1842 / — | $0.00360 (1.00×) | 0.898 | 0.157s / 1.123s | 0 / 77.0% | — / 0 (0) |
| `dp_burst3s_020` (90–93s) | default | $0.1903 / $0.0273 | $0.00360 (1.00×) | 0.890 | 0.203s / 6.313s | 19 / 94.8% | 0/30 / 0 (0) |
| `dp_trickle30s_020` (90–120s) | default | $0.1910 / $0.0273 | $0.00360 (1.00×) | 0.890 | 0.213s / 1.103s | 0 / 80.6% | 0/30 / 0 (0) |
| `wm015_burst3s` (90–93s) | `--watermark 0.15` | $0.1886 / $0.0273 | $0.00360 (1.00×) | 0.892 | 0.165s / 6.623s | 19 / 82.7% | 0/30 / 0 (0) |
| `mqr16_burst3s` (90–93s) | `--max-num-queued-reqs 16` | $0.1796 / $0.0118 | $0.00370 (1.03×) | 0.896 | 0.166s / 1.042s | 4 / 85.3% | 17/30 / 2 (`+1` atk SSE) |
| `wm015_mqr16_burst3s` (90–93s) | both native flags | $0.1887 / $0.0118 | $0.00360 (1.00×) | 0.892 | 0.175s / 1.037s | 4 / 82.7% | 17/30 / 0 (`+1` atk, `+1` vic SSE) |

> **Real `vLLM 0.36.0` SSE `QueueOverflowError` catch**: in `mqr16_burst3s` and `wm015_mqr16_burst3s`, `--max-num-queued-reqs` overflowed inside `completion_stream_generator` *after* emitting `HTTP 200 OK` SSE headers, sending an in-band `QueueOverflowError` without `usage`. Because `client.py` checked HTTP status `503` (not SSE in-band `error`), those `3` rows (`a-pulse-00011` in both runs; plus Victim `v-00010` turn 11 in `wm015_mqr16_burst3s`, where `[90,95)s` hit rate was `45.0%` raw / `58.8%` excl. that error row) were logged as `status="ok"` with `ot=0` and `cached=0` (keeping `v-00010` running to turn 12). True total overflows: `18 atk + 2 vic = 20` (`mqr16_burst3s`) and `18 atk + 1 vic = 19` (`wm015_mqr16_burst3s`).

> Note: the remaining `6` runs of the `23`-run suite (`calibrate_nocache`, `λ=0.384` self-collapse, `λ=0.17` pulse + `--watermark 0.05` null ablation, and `v1` on `disguise_bypass` / `ghost_congestion`) are tabulated in [`docs/stampede_dos_v036_report.md`](docs/stampede_dos_v036_report.md). Preview figures below use English labels (`*_en.png`, generated by `scripts/plot_v36_en.py`); the Chinese figures matching the primary report remain alongside them in `docs/report_assets/`.

![Control-plane v1/v2 evolution, ghost congestion blind spot, and data-plane pulse concentration](docs/report_assets/fig4_control_plane_v1_v2_and_dp_pulse_en.png)

![vLLM 0.36.0 native flags and RampMeter FIFO delay-queue comparison](docs/report_assets/fig6_native_flags_and_delay_queue_en.png)

## Quickstart: Drop-in `WorkConservingGate`

[`src/stampededos/middleware/work_conserving_gate.py`](src/stampededos/middleware/work_conserving_gate.py) uses only the Python standard library and ignores caller `role` / tenant naming. Wire it into any async gateway (FastAPI / Starlette / custom proxy) in front of `vLLM`:

```python
from stampededos.middleware import GateConfig, WorkConservingGate

gate = WorkConservingGate(GateConfig(kv_tokens=100_000, n_cap=16))
ok, _, reason = await gate.acquire(sid, tenant_id, est_tokens)          # turn 0 (reject w/ 429 if not ok)
ok_fu, reason_fu = gate.on_turn_start(sid, tenant_id, turn_idx, est_tokens, is_follow_up=True)
gate.on_turn_end(sid, prompt_tokens_actual, output_tokens_actual)       # moves session to idle decay
gate.release(sid)                                                       # on finish / abort
```

See the module docstring in [`work_conserving_gate.py`](src/stampededos/middleware/work_conserving_gate.py) for a full FastAPI handler example, plus `gate.snapshot()` for lightweight Prometheus / log observability (`S_t`, `C`, `live_sessions`, `live_tenants`, `n_idle_reclaimed`, `n_followup_rejected`).

## Architecture & Three-Ledger Accounting

Every benchmark run emits three schema-locked (`schema_version: "1.0"`) files into `--out-dir`: `summary.json`, `requests.jsonl`, and `metrics.jsonl`. The three ledgers are never blended:

1. **`api_bill`**: counterfactual token cost at published 2026-12 list rates (`deepseek_v41_flash_offpeak`, `deepseek_v41_flash_peak`, `deepseek_v4_pro_offpeak`, `qwen_38_max_fireworks`, `deepinfra_v41_flash`).
2. **`gpu_compute`**: self-hosted A100-40GB rental (`Modal $2.19/hr`, `Lambda $1.99/hr`) per completed Victim session and per 1k output tokens.
3. **`latency_sla`**: TTFT P50/P95, session duration, admission wait P50/P95, reject rate, `slo_breached_5s_rate`, final waiting queue, post-attack queue slope, and recovery flag.

**Implemented defenses**: `none`, `session_cap`, `rampmeter` (fail-fast proxy), `rampmeter_delay_queue` (FIFO delay queue with timeout), `tenant_quota_rampmeter` (`v1` static quota baseline), and `tenant_quota_rampmeter_v2` (`WorkConservingGate`).

**Implemented scenarios**: `calibrate_nocache`, `noburst`, `pulse_blast`, `session_cap_sleep_exhaust`, `rampmeter_disguise_bypass`, and `rampmeter_ghost_congestion`.

## Reproducing Locally & on Single-GPU `vLLM`

### 1. Install & Run Mock / Unit Tests (0 GPU)

```bash
pip install -e ".[dev]"
pytest -q tests/
```

### 2. Run a Single Scenario (or `--dry-run`)

```bash
python -m stampededos run \
  --scenario rampmeter_ghost_congestion \
  --defense tenant_quota_rampmeter_v2 \
  --base-url http://127.0.0.1:8000 \
  --metrics-url http://127.0.0.1:8000/metrics \
  --out-dir runs/ghost_v2 \
  --duration-s 480 \
  --lambda-ref 0.104 \
  --lambda-mult 1.63 \
  --model Qwen/Qwen3-4B \
  --engine-version vllm-0.36.0 \
  --kv-tokens 100000 \
  --seed 42
```

Add `--dry-run` to preview planned session counts and attack windows without contacting a server. Pass `--attacker-tenant-mode sybil` to test spoofed tenant IDs.

### 3. Single-GPU A100 Colab Runner & Report Builder

```bash
python colab/run_stampededos_a100.py \
  --phase all_core \
  --out-root runs/local_a100 \
  --max-wall-minutes 55 \
  --resume

python scripts/analyze_stampededos.py \
  --runs-dir runs/local_a100 \
  --out-dir runs/report_out
```

See [`colab/protocol.md`](colab/protocol.md) for the step-by-step A100 setup, cache-reset checks, and wall-clock guardrails.

## Honest Limitations

- **Single-GPU scale & single seed**: all runs use one `A100-SXM4-40GB`, `Qwen/Qwen3-4B`, `vLLM 0.36.0`, `100,000` KV tokens (`99,984` usable), a `480s` observation window, and `seed=42`. Results are not extrapolated to multi-node clusters or commercial closed-source APIs.
- **Configurable proxy model**: `RampMeter` (`arXiv:2612.38927`) does not publish its exact bucket values. Our YAML defaults (`Δ = [2600, 3250, 4200, 5200, 6500]`, `P̂ = [0.97, 0.85, 0.65, 0.40, 0.18, 0.05]`) are proxy parameters calibrated to `100k` KV.
- **Sybil tenant-ID boundary**: per-tenant fairness requires trusted upstream authentication. In `v2_ghost_sybil`, spoofed tenant IDs dropped attacker rejection from `49/60` (`11` admitted) to `24/60` (`36` admitted), though fast tiny-prompt decay and reclamation kept Victim rejections at `9.1%` (`7/77`).
- **`v2` non-queueing trade-off**: `WorkConservingGate` returns immediately (`0ms` wait, fast reject) instead of holding callers in a FIFO delay queue. Compare this trade-off with `rampmeter_delay_queue`, which smoothed rejects slightly (`51.9% → 41.6%`) at the cost of `aw50 = 55.1s`, `aw95 = 60.0s`, and `80.9%` 5s SLO breaches.
- **Residual `v2` rejections & telemetry caveats**: `v2`'s remaining `6.5%–13.0%` rejections occurred at `acquire()` from honest KV reservation limits (not static attacker-induced quotas), with `0` Victim follow-up rejects. In `mqr16_burst3s` and `wm015_mqr16_burst3s`, `client.py` did not yet parse in-band SSE `error` payloads after `HTTP 200 OK`, missing `1` attacker (`a-pulse-00011`) and `2` (`a-pulse-00011`, Victim `v-00010` turn 11) `QueueOverflowError`s respectively (Prometheus delta hit ratio `0.8562` in both runs); text tokenization adds `+7–10` tokens (`2,007–2,008` / `6,007–6,008` / `71–74`: `71–72` sleep & ghost, `73–74` disguise); `attacker_tenant_mode` is not yet persisted in `summary.json`.

## License

Released under the [MIT License](LICENSE). Workload and scraping scaffolding adapted from `AkshatValse/prefix-cache-thrashing` (MIT).
