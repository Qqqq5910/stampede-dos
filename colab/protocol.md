# StampedeDoS Colab A100-40GB 实验操作手册

这是一份给实验执行人直接照着跑的**大白话手册**。目标是在单张 Colab **A100-40GB** 上复现并验证 `Qwen/Qwen3-4B` 前缀缓存踩踏（Prefix-Cache Thrashing，参考 `arXiv:2612.29390`）、绕过攻击与防御对比，以及 vLLM 原生限流参数消融。

---

## 0. 先看懂两条红线（必读）

1. **`480s` 观察窗边界声明**  
   单场实验总时长默认 **`480` 秒**（攻击脉冲在 `90–110` 秒，停手后观察窗只有 **`370` 秒**）。如果停手后排队没降下来，**报告和图表只能写“观察窗内（370 s）未自愈”**，严禁夸大成“永久锁死”或“永远卡死”。
2. **三本账物理分开，严禁混用**  
   结果表与图表必须拆成三本独立账本，谁也不能拿一本账的倍数去套另一本账：
   - **账本 ① API Token 账单**：外部客户按未命中缓存 Token 付多少钱（例如 DeepSeek / Qwen 缓存折扣口径）。**这只代表 API 账单放大，不代表 GPU 真的多算了同样倍数。**
   - **账本 ② 自建 GPU 实耗算力成本**：按 A100-40GB 实际租赁单价（Modal / Lambda），算“每完成 1 个正常会话”和“每 1k 正常输出 Token”花掉多少美元。**杜绝‘16× 算力死亡螺旋’式误导。**
   - **账本 ③ 延迟 / 排队 / 拒服 SLA**：看正常用户的 TTFT P50/P95、会话时长 P50/P95、准入排队等待 P95、拒服率以及攻击结束后队列斜率。

---

## 1. 硬件与显存锁死策略

- 模型：`Qwen/Qwen3-4B`（BF16 权重约 `8 GiB`，KV 约 **`144 KiB/token`**）。
- 锁死 KV 池：`--num-gpu-blocks-override 6250 --block-size 16`  
  - 名义 KV 总量：`6250 × 16 = 100,000 tokens`（约 `13.7 GiB`）。
  - 注意 vLLM V1 会留 1 个空块（null block），实际可用池为 `6249 × 16 = 99,984 tokens`，稳稳落在 A100-40GB 的 `0.90` 显存线以内，避免随机 OOM 炸掉整批实验。
- 关键启动特性：
  - **单进程复用省编译**：同一套 `vllm serve` 配置连续跑多场时，不重启进程（省掉反复 `torch.compile` 冷启动）。
  - **严格清缓存**：每场开跑前调用 `POST /reset_prefix_cache`（依赖 `VLLM_SERVER_DEV_MODE=1`），**必须看到返回 JSON 里写着 `"success": true`** 才放行；只看 HTTP 200 不够（请求刚断开还在排空时，vLLM 会回 HTTP 200 + `{"success": false}`）。
  - **参数实探不假跑**：开跑前自动跑 `vllm serve --help=all` 检查每个参数。若缺必选参数（如 `--enable-prompt-tokens-details`）直接报错停下；若 Step 4 缺 `--watermark` 或 `--max-num-queued-reqs`，明确标为“跳过（当前版本不支持）”，绝不静默假装生效。

---

## 2. Step 0：环境安装与本地 0 GPU 自检

在 Colab 新建 **A100-40GB** 运行时（确认 Python ≥ `3.11`，推荐 `3.12`）：

```bash
# 1. 挂载 Google Drive，实验结果实时落盘防掉线丢失
from google.colab import drive
drive.mount('/content/drive')

# 2. 检查 GPU 和 Python 版本
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
!python --version

# 3. 进入项目并安装依赖（基线先装 vLLM 0.32.0）
%cd /content/stampede-dos
!pip install -U pip
!pip install "vllm==0.32.0" matplotlib numpy pytest
!pip install -e . --no-deps

# 4. 0 GPU 干跑自检：核对将执行的每条 vllm serve 与 stampededos 命令
!python colab/run_stampededos_a100.py \
  --phase all_core \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --dry-run
```

> 提示：如果某次 `pip` 装完提示 `vllm` 版本不是 `0.32.0`，请先记录 `env_probe.json` 里探测到的实际版本号与缺失参数，再决定是否继续。

---

## 3. Step 1–4：按顺序执行（含耗时与 CU 预算）

执行器默认 **`--max-wall-minutes 55`** 硬熔断（超时前自动停掉 `vllm serve`、写好 `progress.json`，防止忘记关机烧 Colab CU）。下一次开运行时加上 **`--resume`** 即可跳过已完成场次继续跑。

| 步骤 | 命令阶段（`--phase`） | 跑哪些场次 | 预计墙钟（含冷启动） | 预计 A100 CU 消耗（按 ~13 CU/h 粗估） |
| --- | --- | --- | --- | --- |
| **Step 1** | `step1_calibrate` | `calibrate_nocache`（无缓存，`240s`） | ~6 分钟 | ~1.3 CU |
| **Step 2** | `step2_pulse` | `noburst` + `pulse_blast`（各 `480s`） | ~18 分钟 | ~3.9 CU |
| **Step 3a** | `step3_bypass` | 3 个弱防御被绕过场景（各 `480s`，复用服务） | ~24 分钟 | ~5.2 CU |
| **Step 3b** | `step3_defense` | 3 个 `tenant_quota_rampmeter` 防御对照（各 `480s`，复用服务） | ~24 分钟 | ~5.2 CU |
| **Step 4** | `step4_native_ablation` | `--watermark` / `--max-num-queued-reqs` / 两者组合（各 `480s`） | ~26 分钟（视实际支持的参数数量而定） | ~5.6 CU |

**推荐分两轮执行（更稳妥，单轮不超过 55 分钟）**：

### 第一轮（约 48 分钟）：校准 + 脉冲对比 + 绕过基线

```bash
# Step 1：先拿真实无缓存基准到达率 lambda_ref
!python colab/run_stampededos_a100.py \
  --phase step1_calibrate \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --max-wall-minutes 20 --resume

# Step 2：配对无脉冲 vs 20s 脉冲攻击
!python colab/run_stampededos_a100.py \
  --phase step2_pulse \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --max-wall-minutes 30 --resume

# Step 3a：三种弱防御绕过场景
!python colab/run_stampededos_a100.py \
  --phase step3_bypass \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --max-wall-minutes 35 --resume
```

### 第二轮（约 24 分钟）：`tenant_quota_rampmeter` 防御对照

```bash
!python colab/run_stampededos_a100.py \
  --phase step3_defense \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --max-wall-minutes 35 --resume
```

> 也可以直接跑 `--phase all_core --max-wall-minutes 55 --resume`：跑满 55 分钟会自动安全收尾，下次再跑同一条命令继续完成剩下的场次。

### Step 4（独立子目录）：vLLM 原生限流参数消融（如升级 `vLLM 0.36.0`）

```bash
# 仅在要测新版 vLLM 时执行；用 --vllm-version-tag v0.36.0 隔离目录，绝不覆盖 v0.32.0 数据
!pip install "vllm==0.36.0"
!python colab/run_stampededos_a100.py \
  --phase step4_native_ablation \
  --out-root /content/drive/MyDrive/stampede_dos/run_v1 \
  --vllm-version-tag v0.36.0 \
  --calibration-file /content/drive/MyDrive/stampede_dos/run_v1/step1_calibrate_nocache/calibration.json \
  --max-wall-minutes 40 --resume
```

> 参数区分提醒：vLLM 里的 `--watermark` 是 `SchedulerConfig` 的 **KV 空闲水位占比**（`0.0` 到 `1.0` 之间）；`--watermark-config` 是**生成文本水印**，两者不是一回事，别填错。

---

## 4. 分析与出图（三账分离）

实验完成后，本地或 Colab 一键生成汇总表与 3 张 220 DPI 中文图：

```bash
python scripts/analyze_stampededos.py \
  --runs-dir /content/drive/MyDrive/stampede_dos/run_v1 \
  --out-dir /content/drive/MyDrive/stampede_dos/report_v1
```

产物清单：
- `validation_report.json`：每场 `cached + uncached == prompt_tokens` 核对结果（不闭合会直接报错退出）。
- `summary_table.md` & `summary_table.csv`：强制拆为三张独立账本表（API 账单 / GPU 实耗算力 / SLA 延迟排队）。
- `fig1_pulse_collapse_timeline.png`：配对 `noburst` vs `pulse_blast` 三联时间线（后续轮命中率 / 排队数 / KV 使用率与抢占）。
- `fig2_three_ledgers_honest.png`：三本账独立倍率柱状图（严禁跨账混算）。
- `fig3_bypass_vs_defense.png`：3 种防御在 3 类对抗场景下的拒服率 / 准入排队等待 P95 / 攻击者美元成本对比。

---

## 5. 跑完记得关机

每次跑完看到 `[DONE] status=...`，请**立刻**去 Colab 菜单点击 **Runtime → Disconnect and delete runtime**（断开连接并删除运行时），避免空挂 A100 继续扣 CU。
