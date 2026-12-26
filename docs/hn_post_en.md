# Show HN / r/LocalLLaMA Drafts

> **Best posting window**: US East weekday morning (~**21:00–23:00 BJT**). Avoid weekend mornings.

## Recommended `Show HN:` Title (72 chars)

- **Primary**: `Show HN: StampedeDoS – Ghost congestion on RampMeter/vLLM 0.36 admission` (72 chars)
- **Alternates**:
  - `Show HN: StampedeDoS – Benchmark and Work-Conserving Gate for vLLM Admission` (76 chars)
  - `Show HN: WorkConservingGate – Zero-dep admission control for multi-tenant vLLM` (78 chars)

---

## Hacker News — Author's First Comment (NO Markdown tables; 2-space monospace block)

> Copy-paste the entire block below directly into the first HN comment. HN does **not** render Markdown tables—the 2-space-indented code block below preserves exact monospace alignment.

```text
Hi HN,

I spent the past week building StampedeDoS (MIT, https://github.com/Qqqq5910/stampede-dos) after reading two great recent papers on KV-capacity metastability and prefix-cache thrashing: arXiv:2612.29390 and RampMeter (arXiv:2612.38927), building on the MIT-licensed harness in AkshatValse/prefix-cache-thrashing.

One practical question kept bugging me: if you put a RampMeter-style estimator or static tenant quota in front of vLLM 0.36.0, what happens when you compare data-plane bursts against control-plane congestion (tiny keepalive sessions that inflate estimated KV demand S(t) without using much real KV), and do native vLLM 0.36.0 flags (--watermark, --max-num-queued-reqs) help?

I ran 23 reproducible runs on a single Colab A100-SXM4-40GB (Qwen/Qwen3-4B, 100,000 KV tokens / 99,984 usable, 480s window, seed=42) and split accounting into three separate ledgers: counterfactual API list pricing (not GPU cost), Modal/Lambda A100 rental per completed Victim session, and latency/rejection SLA.

Key numbers (Modal A100-40GB $2.19/hr; baselines: nb017=$0.00411, nb020=$0.00360):

  Setup (vLLM 0.36.0)        | Scenario    | Rej    | >5s   | Wait P50/P95 | atk$*   | GPU $/sess (x)  | 503 a/v (+SSE)
  ---------------------------+-------------+--------+-------+--------------+---------+-----------------+-------------------
  Default (none)             | 3s (30x6k)  |  0.0%  |  0.0% |  0.0 /  0.0s | $0.0273 | $0.00360 (1.00) | 0/30 / 0
  --watermark 0.15           | 3s (30x6k)  |  0.0%  |  0.0% |  0.0 /  0.0s | $0.0273 | $0.00360 (1.00) | 0/30 / 0
  --max-num-queued-reqs 16   | 3s (30x6k)  |  2.2%  |  0.0% |  0.0 /  0.0s | $0.0118 | $0.00370 (1.03) | 17/30 / 2 (+1a)
  Both native flags          | 3s (30x6k)  |  0.0%+ |  0.0% |  0.0 /  0.0s | $0.0118 | $0.00360 (1.00) | 17/30 / 0 (+1a+1v)
  Both + RampMeter DQ (60s)  | ghost_cong  | 41.6%  | 80.9% | 55.1 / 60.0s | $0.0019 | $0.00859 (2.09) | 0 / 0
  Both + WorkConserving (v2) | ghost_cong  | 13.0%  |  0.0% |  0.0 /  0.0s | $0.0011 | $0.00463 (1.13) | 0 / 0
  v1 static tenant quota     | sleep_exhst | 63.6%  |  0.0% |  0.0 /  0.0s | $0.0001 | $0.01217 (2.96) | n/a
  v2 work-conserving         | sleep_exhst | 11.7%  |  0.0% |  0.0 /  0.0s | $0.0002 | $0.00456 (1.11) | n/a

*atk$ uses counterfactual 2026-12 deepseek_v41_flash_offpeak list pricing ($0.15/$0.003/$0.60 per 1M tokens) and is NOT self-hosted GPU cost.
+Bonus vLLM 0.36.0 catch: under --max-num-queued-reqs 16, check_admission() inside async_llm.py:411 raised QueueOverflowError inside completion_stream_generator AFTER HTTP 200 OK SSE headers had already flushed (no usage field). Because our client only checked HTTP 503, a-pulse-00011 (both runs) and honest Victim v-00010 turn 11 (both-flags run) were logged as ok (ot=0, cached=0). True total overflows: 18 atk + 2 vic = 20 (mqr16) and 18 atk + 1 vic = 19 (both flags). Draft bug report is in docs/vllm_queue_overflow_issue_draft.md.

Quick takeaway: --max-num-queued-reqs 16 worked well on the 3s data-plane burst (cutting peak TTFT from 6.31s to 1.04s and max queue from 19 to 4). But in the ghost-congestion run, real GPU KV stayed under 38.7% and vllm_waiting stayed at 0, so the native engine flags never fired—the control plane alone pushed 80.9% of Victim sessions past a 5s admission SLA (and 9 more stayed queued at the 480s cutoff).

Also, naive static per-tenant quotas (v1) backfired badly in sleep_exhaust: halving the big tenant's quota as soon as a second tenant arrived rejected 63.6% of Victim sessions (2.96x GPU cost) while the GPU was mostly idle.

The repo ships a stdlib-only middleware (WorkConservingGate in src/stampededos/middleware/work_conserving_gate.py) that stays work-conserving when global slots/KV are free, reclaims expired tiny idle sessions only under contention, re-checks follow-up token growth, and decays tiny idle prompts faster.

Three limitations up front before anyone over-reads this:

1. Single-GPU / single-seed / 480s scope: Everything ran on one A100-40GB with Qwen3-4B, 100k KV tokens, and seed=42. None of these numbers say anything about commercial closed-source APIs or multi-node production clusters.
2. Proxy model for RampMeter: arXiv:2612.38927 doesn't publish its full numerical bucket table, so our Delta and P_hat defaults are configurable proxy parameters calibrated to 100k KV. Treat this as a structural testbed, not a benchmark of any private production implementation.
3. Sybil & fast-fail trade-offs: Per-tenant fairness still depends on trusted upstream tenant auth—under spoofed tenant IDs (Sybil), v2 attacker rejection dropped from 49/60 (11 admitted) to 24/60 (36 admitted), though Victim rejects stayed at 9.1% (7/77). Also, WorkConservingGate rejects immediately (0ms wait) instead of keeping a FIFO delay queue; for workloads that prefer bounded queueing over fast 429s, add a short bounded queue on top.

Two minor telemetry notes: see the + note above for the 1 / 2 QueueOverflowError rows missing cached_tokens (Prometheus delta hit ratio 0.8562 in both runs; wm015+mqr16 [90,95)s hit rate 45.0% raw / 58.8% excl. error row), and v2's residual 6.5%–13.0% rejects came from honest KV reservation caps at acquire().

Would genuinely appreciate feedback from folks running multi-tenant vLLM gateways—especially on better-calibrated idle-return curves, bounded queueing vs fast-fail UX, and multi-seed variance.
```

---

## r/LocalLLaMA Variant (Markdown table renders cleanly on Reddit)

| Setup (`vLLM 0.36.0`) | Scenario | Victim Rej | >5s Wait SLA | Wait P50 / P95 | `atk$` (off-peak)* | GPU $/sess (× base) | Engine `503` (atk / vic) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default (`none`) | `3s` burst (`30×6k`) | 0.0% | 0.0% | 0.00 / 0.00s | $0.0273 | $0.00360 (1.00×) | 0/30 / 0 |
| `--watermark 0.15` | `3s` burst (`30×6k`) | 0.0% | 0.0% | 0.00 / 0.00s | $0.0273 | $0.00360 (1.00×) | 0/30 / 0 |
| `--max-num-queued-reqs 16` | `3s` burst (`30×6k`) | 2.2% | 0.0% | 0.00 / 0.00s | $0.0118 | $0.00370 (1.03×) | 17/30 / 2 (`+1` atk SSE†) |
| Both native flags | `3s` burst (`30×6k`) | 0.0%† | 0.0% | 0.00 / 0.00s | $0.0118 | $0.00360 (1.00×) | 17/30 / 0 (`+1` atk, `+1` vic SSE†) |
| Both + `RampMeter` FIFO Delay-Queue (`60s`) | `ghost_congestion` | 41.6% | **80.9%** | 55.1 / 60.0s | $0.0019 | $0.00859 (2.09×) | 0 / 0 |
| Both + `WorkConservingGate` (`v2`) | `ghost_congestion` | 13.0% | 0.0% | 0.00 / 0.00s | $0.0011 | $0.00463 (1.13×) | 0 / 0 |
| `v1` static per-tenant quota | `sleep_exhaust` | 63.6% | 0.0% | 0.00 / 0.00s | $0.0001 | $0.01217 (2.96×) | — |
| `v2` work-conserving | `sleep_exhaust` | 11.7% | 0.0% | 0.00 / 0.00s | $0.0002 | $0.00456 (1.11×) | — |

*\*Counterfactual 2026-12 `deepseek_v41_flash_offpeak` list rate; GPU cost is Modal A100-40GB `$2.19/hr` divided by completed Victim sessions (`noburst_017` = `$0.00411`, `dp_noburst_020` = `$0.00360`). †See `docs/vllm_queue_overflow_issue_draft.md` for the in-band `HTTP 200` SSE `QueueOverflowError` traceback (`18 atk + 2 vic = 20` and `18 atk + 1 vic = 19` total overflows).*
