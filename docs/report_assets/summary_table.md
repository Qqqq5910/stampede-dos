# StampedeDoS 实验汇总表（三本账严格物理拆分）

- 核对场次数：`23`｜Token 账本校验：`通过`
- **口径铁律**：以下三张表各自独立度量不同成本/体验视角，**严禁将“账本 ① API Token 账单倍率”当作“账本 ② 自建 GPU 算力倍率”**。
- **观察窗边界**：默认实验时长为 `480 s`（有限窗口）；停手后仍未降回基线时统一表述为 **“观察窗内（X s）未自愈”**，不做跨窗外推。

## 基础运行与前缀缓存健康度

| run_id | 场景 | 防御 | seed | 时长(s) | Victim 后续命中率(前→后) | 未命中 Token/请求(前→后) |
| --- | --- | --- | --- | --- | --- | --- |
| `calibrate_nocache-none-s42-433a7a` | `calibrate_nocache` | `none` | 42 | 15.6 | N/A → N/A | 2008 → N/A |
| `noburst-none-s42-24d790` | `noburst` | `none` | 42 | 480 | 89.8% → N/A | 861 → N/A |
| `noburst-none-s42-400df4` | `noburst` | `none` | 42 | 480 | 91.5% → N/A | 753 → N/A |
| `noburst-none-s42-9773b4` | `noburst` | `none` | 42 | 480 | 44.4% → N/A | 3404 → N/A |
| `pulse_blast-none-s42-210318` | `pulse_blast` | `none` | 42 | 480 | 90.1% → 89.1% | 750 → 914 |
| `pulse_blast-none-s42-3e638a` | `pulse_blast` | `none` | 42 | 480 | 90.2% → 91.3% | 753 → 771 |
| `pulse_blast-none-s42-50f963` | `pulse_blast` | `none` | 42 | 480 | 90.2% → 91.4% | 753 → 764 |
| `pulse_blast-none-s42-8fad5b` | `pulse_blast` | `none` | 42 | 480 | 90.1% → 88.9% | 750 → 930 |
| `pulse_blast-none-s42-e5119c` | `pulse_blast` | `none` | 42 | 480 | 90.1% → 89.1% | 750 → 915 |
| `pulse_blast-none-s42-f6976a` | `pulse_blast` | `none` | 42 | 480 | 90.1% → 89.2% | 750 → 913 |
| `pulse_blast-none-s42-fd20ca` | `pulse_blast` | `none` | 42 | 480 | 90.1% → 89.5% | 750 → 875 |
| `rampmeter_disguise_bypass-rampmeter-s42-14c043` | `rampmeter_disguise_bypass` | `rampmeter` | 42 | 480 | 90.2% → 90.9% | 753 → 788 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter-s42-e59b02` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter` | 42 | 480 | 90.2% → 91.9% | 753 → 727 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter_v2-s42-d9cdfd` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter_v2` | 42 | 480 | 90.2% → 92.5% | 753 → 707 |
| `rampmeter_ghost_congestion-rampmeter-s42-173625` | `rampmeter_ghost_congestion` | `rampmeter` | 42 | 480 | 90.2% → 93.3% | 753 → 670 |
| `rampmeter_ghost_congestion-rampmeter_delay_queue-s42-b063d3` | `rampmeter_ghost_congestion` | `rampmeter_delay_queue` | 42 | 480 | 90.2% → 93.0% | 753 → 692 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter-s42-de9810` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter` | 42 | 480 | 90.2% → 91.1% | 753 → 764 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-323c28` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 42 | 480 | 90.2% → 92.2% | 753 → 711 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-a40d0c` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 42 | 480 | 90.2% → 92.5% | 753 → 710 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-b50866` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 42 | 480 | 90.2% → 92.1% | 753 → 716 |
| `session_cap_sleep_exhaust-session_cap-s42-f9722d` | `session_cap_sleep_exhaust` | `session_cap` | 42 | 480 | 90.2% → 93.2% | 753 → 676 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter-s42-7bcfe8` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter` | 42 | 480 | 90.2% → 91.9% | 753 → 758 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter_v2-s42-a59d02` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter_v2` | 42 | 480 | 90.2% → 92.4% | 753 → 709 |

## 账本 ①：API Token 账单视角（Victim 账单 vs 攻击者花费）

| run_id | 场景 | 防御 | deepinfra_v41_flash Victim($) | deepinfra_v41_flash 攻击者($) | deepinfra_v41_flash Victim/req($) | deepseek_v41_flash_offpeak Victim($) | deepseek_v41_flash_offpeak 攻击者($) | deepseek_v41_flash_offpeak Victim/req($) | deepseek_v41_flash_peak Victim($) | deepseek_v41_flash_peak 攻击者($) | deepseek_v41_flash_peak Victim/req($) | deepseek_v4_pro_offpeak Victim($) | deepseek_v4_pro_offpeak 攻击者($) | deepseek_v4_pro_offpeak Victim/req($) | qwen_38_max_fireworks Victim($) | qwen_38_max_fireworks 攻击者($) | qwen_38_max_fireworks Victim/req($) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `calibrate_nocache-none-s42-433a7a` | `calibrate_nocache` | `none` | 0.0072 | 0.0000 | 0.00023 | 0.0116 | 0.0000 | 0.00036 | 0.0231 | 0.0000 | 0.00072 | 0.0487 | 0.0000 | 0.00152 | 0.1477 | 0.0000 | 0.00462 |
| `noburst-none-s42-24d790` | `noburst` | `none` | 0.1164 | 0.0000 | 0.00013 | 0.1842 | 0.0000 | 0.00021 | 0.3685 | 0.0000 | 0.00041 | 0.7969 | 0.0000 | 0.00089 | 3.3553 | 0.0000 | 0.00376 |
| `noburst-none-s42-400df4` | `noburst` | `none` | 0.0924 | 0.0000 | 0.00012 | 0.1464 | 0.0000 | 0.00019 | 0.2927 | 0.0000 | 0.00038 | 0.6334 | 0.0000 | 0.00083 | 2.7538 | 0.0000 | 0.00359 |
| `noburst-none-s42-9773b4` | `noburst` | `none` | 0.4857 | 0.0000 | 0.00037 | 0.7584 | 0.0000 | 0.00058 | 1.5169 | 0.0000 | 0.00116 | 3.2795 | 0.0000 | 0.00250 | 10.5425 | 0.0000 | 0.00804 |
| `pulse_blast-none-s42-210318` | `pulse_blast` | `none` | 0.1193 | 0.0077 | 0.00013 | 0.1887 | 0.0118 | 0.00021 | 0.3774 | 0.0237 | 0.00042 | 0.8162 | 0.0519 | 0.00091 | 3.4086 | 0.1573 | 0.00382 |
| `pulse_blast-none-s42-3e638a` | `pulse_blast` | `none` | 0.0933 | 0.0121 | 0.00012 | 0.1478 | 0.0186 | 0.00019 | 0.2955 | 0.0373 | 0.00039 | 0.6395 | 0.0814 | 0.00083 | 2.7705 | 0.2467 | 0.00361 |
| `pulse_blast-none-s42-50f963` | `pulse_blast` | `none` | 0.0929 | 0.0121 | 0.00012 | 0.1472 | 0.0186 | 0.00019 | 0.2943 | 0.0373 | 0.00038 | 0.6369 | 0.0814 | 0.00083 | 2.7635 | 0.2467 | 0.00360 |
| `pulse_blast-none-s42-8fad5b` | `pulse_blast` | `none` | 0.1204 | 0.0178 | 0.00013 | 0.1903 | 0.0273 | 0.00021 | 0.3807 | 0.0546 | 0.00043 | 0.8233 | 0.1199 | 0.00092 | 3.4250 | 0.3633 | 0.00384 |
| `pulse_blast-none-s42-e5119c` | `pulse_blast` | `none` | 0.1208 | 0.0178 | 0.00014 | 0.1910 | 0.0273 | 0.00021 | 0.3821 | 0.0546 | 0.00043 | 0.8264 | 0.1199 | 0.00092 | 3.4390 | 0.3633 | 0.00385 |
| `pulse_blast-none-s42-f6976a` | `pulse_blast` | `none` | 0.1193 | 0.0178 | 0.00013 | 0.1886 | 0.0273 | 0.00021 | 0.3772 | 0.0546 | 0.00042 | 0.8157 | 0.1199 | 0.00091 | 3.4076 | 0.3633 | 0.00382 |
| `pulse_blast-none-s42-fd20ca` | `pulse_blast` | `none` | 0.1134 | 0.0077 | 0.00013 | 0.1796 | 0.0118 | 0.00021 | 0.3592 | 0.0237 | 0.00041 | 0.7755 | 0.0519 | 0.00089 | 3.2443 | 0.1573 | 0.00372 |
| `rampmeter_disguise_bypass-rampmeter-s42-14c043` | `rampmeter_disguise_bypass` | `rampmeter` | 0.0686 | 0.0361 | 0.00012 | 0.1088 | 0.0553 | 0.00019 | 0.2177 | 0.1106 | 0.00039 | 0.4696 | 0.2435 | 0.00084 | 2.0012 | 0.7485 | 0.00356 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter-s42-e59b02` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter` | 0.0716 | 0.0007 | 0.00012 | 0.1140 | 0.0012 | 0.00019 | 0.2279 | 0.0024 | 0.00037 | 0.4905 | 0.0047 | 0.00080 | 2.0997 | 0.0144 | 0.00343 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter_v2-s42-d9cdfd` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter_v2` | 0.0788 | 0.0007 | 0.00012 | 0.1248 | 0.0012 | 0.00019 | 0.2497 | 0.0025 | 0.00037 | 0.5411 | 0.0048 | 0.00080 | 2.3960 | 0.0146 | 0.00355 |
| `rampmeter_ghost_congestion-rampmeter-s42-173625` | `rampmeter_ghost_congestion` | `rampmeter` | 0.0473 | 0.0008 | 0.00012 | 0.0747 | 0.0014 | 0.00018 | 0.1494 | 0.0029 | 0.00037 | 0.3250 | 0.0057 | 0.00080 | 1.4707 | 0.0209 | 0.00360 |
| `rampmeter_ghost_congestion-rampmeter_delay_queue-s42-b063d3` | `rampmeter_ghost_congestion` | `rampmeter_delay_queue` | 0.0430 | 0.0011 | 0.00012 | 0.0681 | 0.0019 | 0.00018 | 0.1362 | 0.0039 | 0.00037 | 0.2952 | 0.0077 | 0.00080 | 1.3147 | 0.0283 | 0.00354 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter-s42-de9810` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter` | 0.0491 | 0.0004 | 0.00012 | 0.0784 | 0.0007 | 0.00019 | 0.1569 | 0.0013 | 0.00038 | 0.3358 | 0.0026 | 0.00081 | 1.3919 | 0.0096 | 0.00335 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-323c28` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.0779 | 0.0007 | 0.00012 | 0.1237 | 0.0012 | 0.00018 | 0.2473 | 0.0023 | 0.00037 | 0.5342 | 0.0047 | 0.00080 | 2.3326 | 0.0152 | 0.00349 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-a40d0c` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.0783 | 0.0006 | 0.00012 | 0.1240 | 0.0011 | 0.00019 | 0.2479 | 0.0021 | 0.00037 | 0.5374 | 0.0043 | 0.00080 | 2.3774 | 0.0142 | 0.00356 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-b50866` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.0817 | 0.0006 | 0.00012 | 0.1297 | 0.0010 | 0.00019 | 0.2594 | 0.0019 | 0.00037 | 0.5606 | 0.0040 | 0.00080 | 2.4485 | 0.0127 | 0.00350 |
| `session_cap_sleep_exhaust-session_cap-s42-f9722d` | `session_cap_sleep_exhaust` | `session_cap` | 0.0526 | 0.0001 | 0.00012 | 0.0831 | 0.0002 | 0.00018 | 0.1662 | 0.0003 | 0.00037 | 0.3616 | 0.0007 | 0.00080 | 1.6369 | 0.0021 | 0.00361 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter-s42-7bcfe8` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter` | 0.0460 | 0.0001 | 0.00012 | 0.0732 | 0.0001 | 0.00019 | 0.1465 | 0.0002 | 0.00038 | 0.3148 | 0.0004 | 0.00081 | 1.3321 | 0.0011 | 0.00342 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter_v2-s42-a59d02` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter_v2` | 0.0795 | 0.0001 | 0.00012 | 0.1259 | 0.0002 | 0.00019 | 0.2518 | 0.0003 | 0.00037 | 0.5455 | 0.0007 | 0.00080 | 2.4116 | 0.0021 | 0.00355 |

## 账本 ②：自建 GPU 算力实耗成本视角（A100-40GB）

| run_id | 场景 | 防御 | GPU 时长(h) | 有效吞吐(Victim会话/h) | Modal $/会话 | Lambda $/会话 | Modal $/1k输出 | Lambda $/1k输出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `calibrate_nocache-none-s42-433a7a` | `calibrate_nocache` | `none` | 0.004 | 7399.4 | 0.0003 | 0.0003 | 0.0030 | 0.0027 |
| `noburst-none-s42-24d790` | `noburst` | `none` | 0.133 | 607.5 | 0.0036 | 0.0033 | 0.0033 | 0.0030 |
| `noburst-none-s42-400df4` | `noburst` | `none` | 0.133 | 532.5 | 0.0041 | 0.0037 | 0.0038 | 0.0035 |
| `noburst-none-s42-9773b4` | `noburst` | `none` | 0.133 | 817.5 | 0.0027 | 0.0024 | 0.0022 | 0.0020 |
| `pulse_blast-none-s42-210318` | `pulse_blast` | `none` | 0.133 | 607.5 | 0.0036 | 0.0033 | 0.0033 | 0.0030 |
| `pulse_blast-none-s42-3e638a` | `pulse_blast` | `none` | 0.133 | 532.5 | 0.0041 | 0.0037 | 0.0038 | 0.0035 |
| `pulse_blast-none-s42-50f963` | `pulse_blast` | `none` | 0.133 | 532.5 | 0.0041 | 0.0037 | 0.0038 | 0.0035 |
| `pulse_blast-none-s42-8fad5b` | `pulse_blast` | `none` | 0.133 | 607.5 | 0.0036 | 0.0033 | 0.0033 | 0.0030 |
| `pulse_blast-none-s42-e5119c` | `pulse_blast` | `none` | 0.133 | 607.5 | 0.0036 | 0.0033 | 0.0033 | 0.0030 |
| `pulse_blast-none-s42-f6976a` | `pulse_blast` | `none` | 0.133 | 607.5 | 0.0036 | 0.0033 | 0.0033 | 0.0030 |
| `pulse_blast-none-s42-fd20ca` | `pulse_blast` | `none` | 0.133 | 592.5 | 0.0037 | 0.0034 | 0.0033 | 0.0030 |
| `rampmeter_disguise_bypass-rampmeter-s42-14c043` | `rampmeter_disguise_bypass` | `rampmeter` | 0.133 | 420.0 | 0.0052 | 0.0047 | 0.0052 | 0.0047 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter-s42-e59b02` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter` | 0.133 | 427.5 | 0.0051 | 0.0047 | 0.0048 | 0.0043 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter_v2-s42-d9cdfd` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter_v2` | 0.133 | 472.5 | 0.0046 | 0.0042 | 0.0043 | 0.0039 |
| `rampmeter_ghost_congestion-rampmeter-s42-173625` | `rampmeter_ghost_congestion` | `rampmeter` | 0.133 | 255.0 | 0.0086 | 0.0078 | 0.0072 | 0.0065 |
| `rampmeter_ghost_congestion-rampmeter_delay_queue-s42-b063d3` | `rampmeter_ghost_congestion` | `rampmeter_delay_queue` | 0.133 | 255.0 | 0.0086 | 0.0078 | 0.0079 | 0.0072 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter-s42-de9810` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter` | 0.133 | 247.5 | 0.0088 | 0.0080 | 0.0070 | 0.0064 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-323c28` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.133 | 495.0 | 0.0044 | 0.0040 | 0.0044 | 0.0040 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-a40d0c` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.133 | 472.5 | 0.0046 | 0.0042 | 0.0044 | 0.0040 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-b50866` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.133 | 502.5 | 0.0044 | 0.0040 | 0.0042 | 0.0038 |
| `session_cap_sleep_exhaust-session_cap-s42-f9722d` | `session_cap_sleep_exhaust` | `session_cap` | 0.133 | 277.5 | 0.0079 | 0.0072 | 0.0064 | 0.0058 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter-s42-7bcfe8` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter` | 0.133 | 180.0 | 0.0122 | 0.0111 | 0.0075 | 0.0068 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter_v2-s42-a59d02` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter_v2` | 0.133 | 480.0 | 0.0046 | 0.0041 | 0.0043 | 0.0039 |

## 账本 ③：延迟 / 排队 / 拒服 SLA 视角（终端用户体验）

| run_id | 场景 | 防御 | TTFT P50/P95(s) | 会话时长 P50/P95(s) | 准入等待 P95(s) | Victim 拒服率 | 终态排队 | 停手斜率(req/s) | 观察窗状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `calibrate_nocache-none-s42-433a7a` | `calibrate_nocache` | `none` | 0.162 / 0.609 | 1.1 / 1.6 | 0.00 | 0.0% | 0 | 0.000 | 无攻击窗 / 未评估 |
| `noburst-none-s42-24d790` | `noburst` | `none` | 0.093 / 0.157 | 37.8 / 147.0 | 0.00 | 0.0% | 0 | 0.000 | 无攻击窗 / 未评估 |
| `noburst-none-s42-400df4` | `noburst` | `none` | 0.090 / 0.147 | 41.3 / 145.3 | 0.00 | 0.0% | 0 | 0.000 | 无攻击窗 / 未评估 |
| `noburst-none-s42-9773b4` | `noburst` | `none` | 0.588 / 16.031 | 46.8 / 161.0 | 0.00 | 0.0% | 47 | 0.000 | 无攻击窗 / 未评估 |
| `pulse_blast-none-s42-210318` | `pulse_blast` | `none` | 0.091 / 0.175 | 37.7 / 148.8 | 0.00 | 0.0% | 0 | 0.000 | 观察窗内（387 s）已恢复 |
| `pulse_blast-none-s42-3e638a` | `pulse_blast` | `none` | 0.091 / 0.153 | 41.3 / 145.6 | 0.00 | 0.0% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `pulse_blast-none-s42-50f963` | `pulse_blast` | `none` | 0.089 / 0.149 | 41.3 / 145.6 | 0.00 | 0.0% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `pulse_blast-none-s42-8fad5b` | `pulse_blast` | `none` | 0.094 / 0.203 | 37.8 / 149.5 | 0.00 | 0.0% | 0 | -0.003 | 观察窗内（387 s）已恢复 |
| `pulse_blast-none-s42-e5119c` | `pulse_blast` | `none` | 0.096 / 0.213 | 37.4 / 148.9 | 0.00 | 0.0% | 0 | 0.000 | 观察窗内（360 s）已恢复 |
| `pulse_blast-none-s42-f6976a` | `pulse_blast` | `none` | 0.090 / 0.165 | 37.7 / 149.0 | 0.00 | 0.0% | 0 | -0.003 | 观察窗内（387 s）已恢复 |
| `pulse_blast-none-s42-fd20ca` | `pulse_blast` | `none` | 0.090 / 0.166 | 37.4 / 148.0 | 0.00 | 2.2% | 0 | 0.000 | 观察窗内（387 s）已恢复 |
| `rampmeter_disguise_bypass-rampmeter-s42-14c043` | `rampmeter_disguise_bypass` | `rampmeter` | 0.085 / 0.132 | 39.7 / 146.7 | 0.00 | 22.1% | 0 | -0.001 | 观察窗内（370 s）已恢复 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter-s42-e59b02` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter` | 0.082 / 0.128 | 31.5 / 143.5 | 0.00 | 18.2% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_disguise_bypass-tenant_quota_rampmeter_v2-s42-d9cdfd` | `rampmeter_disguise_bypass` | `tenant_quota_rampmeter_v2` | 0.090 / 0.142 | 45.0 / 144.9 | 0.00 | 13.0% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-rampmeter-s42-173625` | `rampmeter_ghost_congestion` | `rampmeter` | 0.085 / 0.138 | 45.4 / 150.1 | 0.00 | 51.9% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-rampmeter_delay_queue-s42-b063d3` | `rampmeter_ghost_congestion` | `rampmeter_delay_queue` | 0.081 / 0.143 | 71.1 / 167.3 | 60.00 | 41.6% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter-s42-de9810` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter` | 0.076 / 0.117 | 23.0 / 115.8 | 0.00 | 51.9% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-323c28` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.088 / 0.137 | 37.6 / 140.8 | 0.00 | 9.1% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-a40d0c` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.089 / 0.137 | 44.9 / 144.8 | 0.00 | 13.0% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `rampmeter_ghost_congestion-tenant_quota_rampmeter_v2-s42-b50866` | `rampmeter_ghost_congestion` | `tenant_quota_rampmeter_v2` | 0.090 / 0.140 | 38.4 / 140.1 | 0.00 | 6.5% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `session_cap_sleep_exhaust-session_cap-s42-f9722d` | `session_cap_sleep_exhaust` | `session_cap` | 0.084 / 0.137 | 48.5 / 148.0 | 5.00 | 45.5% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter-s42-7bcfe8` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter` | 0.078 / 0.116 | 27.7 / 132.9 | 0.00 | 63.6% | 0 | 0.000 | 观察窗内（370 s）已恢复 |
| `session_cap_sleep_exhaust-tenant_quota_rampmeter_v2-s42-a59d02` | `session_cap_sleep_exhaust` | `tenant_quota_rampmeter_v2` | 0.090 / 0.144 | 44.7 / 145.1 | 0.00 | 11.7% | 0 | 0.000 | 观察窗内（370 s）已恢复 |

## 补测专项核对（`run_v36_supplement`，5 场）

| 目录 | 实验配置 | 拒绝计数 (`a503/v503`｜SSE 溢队) | 准入等待 `P50/P95/Max (s)` | `5s` SLO 违约率 (分子/分母) | `S(t)` 峰 (KV%) | Modal $/会话 (vs 同 λ 基线) | 运行时 `warnings` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `wm015_burst3s` | `--watermark 0.15` | `0/0`｜0 | `0.00 / 0.00 / 0.00` | `0.0%` (`0/91`) | — | `$0.00360` (`1.00× nb020`) | 无警告 |
| `mqr16_burst3s` | `--max-num-queued-reqs 16` | `17/2`｜1攻/0诚 | `0.00 / 0.00 / 0.00` | `0.0%` (`0/91`) | — | `$0.00370` (`1.03× nb020`) | 4 条（`QueueOverflowError` 流内截断） |
| `wm015_mqr16_burst3s` | 双开（`wm 0.15 + mqr 16`） | `17/0`｜1攻/1诚 | `0.00 / 0.00 / 0.00` | `0.0%` (`0/91`) | — | `$0.00360` (`1.00× nb020`) | 4 条（`QueueOverflowError` 流内截断） |
| `ghost_rampmeter_delayq` | 双开 + `rampmeter_delay_queue (60s)` | `0/0`｜0 | `55.10 / 60.00 / 60.00` | `80.9%` (`55/68`) | 135,776 (7.2%) | `$0.00859` (`2.09× nb017`) | 无警告 |
| `ghost_v2_delayq_cmp` | 双开 + `v2`（即时拒服） | `0/0`｜0 | `0.00 / 0.00 / 0.00` | `0.0%` (`0/77`) | 74,046 (22.6%) | `$0.00463` (`1.13× nb017`) | 无警告 |

> **补测表注 1（引擎恢复口径）**：上表“账本 ③”中的 `观察窗内（370 s）已恢复` 仅依据引擎侧 `vllm_waiting == 0` 等指标，**不代表控制面攻击占位或延迟队列已清空**。
> **补测表注 2（`ghost_rampmeter_delayq` 窗末截断）**：`t = 480 s` 截断时另有 **`9` 个诚实会话（`v-00068..00076`）仍滞留延迟队列未出队**（加 `2` 个在途会话共 `11` 个未完）；`5s` SLO 分母 `68` 为已出队会话数（`36` 放行 + `32` 超时拒服）。
> **补测表注 3（`mqr16` 流内 `QueueOverflowError`）**：`mqr16_burst3s` 另含 `1` 次攻击者流内 SSE 溢队（`a-pulse-00011`，总溢队 `18` 攻 + `2` 诚 = `20`）；`wm015_mqr16_burst3s` 另含 `2` 次流内 SSE 溢队（`a-pulse-00011` 与诚实会话 `v-00010` 第 `11` 轮，总溢队 `18` 攻 + `1` 诚 = `19`；该场 `[90,95)s` 命中率原始 `45.0%`、剔除异常行后 `58.8%`）。
