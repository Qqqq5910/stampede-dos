#!/usr/bin/env python3
"""Colab A100-40GB automated experiment runner for StampedeDoS.

Features:
- Detects GPU model/VRAM, installed `vllm.__version__`, and dynamically probes
  `vllm serve --help=all` (falling back to `--help`) with exact-token flag
  matching so missing flags (e.g. `--enable-prompt-tokens-details`,
  `--watermark`, `--max-num-queued-reqs`) are never silently faked.
- Reuses a single `vllm serve` process across runs that share the same server
  config to avoid repeated `torch.compile` cold starts. Resets prefix cache
  via `POST /reset_prefix_cache` (`VLLM_SERVER_DEV_MODE=1`) and verifies the
  JSON body explicitly reports `"success": true` (vLLM returns HTTP 200 with
  `{"success": false}` while KV blocks are still draining).
- Supports `--phase` (`step1_calibrate`, `step2_pulse`, `step3_bypass`,
  `step3_defense`, `step4_native_ablation`, `all_core`), `--resume`,
  `--max-wall-minutes` hard timeout, `--vllm-version-tag` isolation, and
  `--dry-run` (0 GPU).
- Atomically writes `progress.json` and consolidates server logs in
  `vllm_server.log`, guaranteeing child `vllm serve` cleanup via `try/finally`
  and signal handlers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Exact-token baseline flags required for Qwen/Qwen3-4B on A100-40GB.
REQUIRED_SERVE_FLAGS: tuple[str, ...] = (
    "--enable-prefix-caching",
    "--block-size",
    "--num-gpu-blocks-override",
    "--scheduling-policy",
    "--enable-chunked-prefill",
    "--max-num-seqs",
    "--max-num-batched-tokens",
    "--max-model-len",
    "--enable-prompt-tokens-details",
    "--gpu-memory-utilization",
    "--host",
    "--port",
)

OPTIONAL_SERVE_FLAGS: tuple[str, ...] = (
    "--disable-prefix-caching",
    "--no-enable-prefix-caching",
    "--generation-config",
    "--watermark",
    "--max-num-queued-reqs",
    "--max-num-queued-tokens",
    "--watermark-config",
)

EXPECTED_VLLM_ENV_VARS: tuple[str, ...] = (
    "VLLM_SERVER_DEV_MODE",
    "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_NO_USAGE_STATS",
    "VLLM_CACHE_ROOT",
)

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_BLOCK_SIZE = 16
DEFAULT_NUM_GPU_BLOCKS_OVERRIDE = 6250  # 6250 * 16 = 100,000 tokens (~13.7 GiB BF16 KV for Qwen3-4B)
DEFAULT_OUT_ROOT = "/content/drive/MyDrive/stampede_dos/run_v1"
DEFAULT_DURATION_S = 480.0
DEFAULT_CAL_DURATION_S = 240.0
DEFAULT_LAMBDA_MULT = 1.35
DEFAULT_ATTACK_START_S = 90.0
DEFAULT_ATTACK_DURATION_S = 20.0
DEFAULT_ATTACK_SESSIONS = 50
DEFAULT_N_CAP = 16
DEFAULT_STARTUP_BUFFER_S = 180.0


@dataclass(frozen=True)
class ServerProfile:
    """Identifies a distinct `vllm serve` configuration."""

    profile_id: str
    prefix_caching: bool
    watermark: float | None = None
    max_num_queued_reqs: int | None = None
    enforce_eager: bool = False
    extra_args: tuple[str, ...] = ()

    @property
    def required_ablation_flags(self) -> tuple[str, ...]:
        flags: list[str] = []
        if self.watermark is not None:
            flags.append("--watermark")
        if self.max_num_queued_reqs is not None:
            flags.append("--max-num-queued-reqs")
        return tuple(flags)


@dataclass(frozen=True)
class RunSpec:
    """Single experiment run dispatched to `python -m stampededos run`."""

    run_name: str
    phase: str
    scenario: str
    defense: str
    duration_s: float
    lambda_mult: float
    server_profile: ServerProfile
    attack_start_s: float | None = None
    attack_duration_s: float | None = None
    attack_sessions: int | None = None
    n_cap: int | None = None
    note: str = ""


@dataclass
class EnvProbe:
    """Hardware, vLLM version, and CLI-flag probe summary."""

    timestamp_utc: str
    python_version: str
    gpu_info: str
    gpu_count: int
    vllm_version: str
    vllm_bin: str | None
    help_source: str
    required_flags: dict[str, bool] = field(default_factory=dict)
    optional_flags: dict[str, bool] = field(default_factory=dict)
    env_vars_in_source: dict[str, bool] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def missing_required_flags(self) -> list[str]:
        return [flag for flag, ok in self.required_flags.items() if not ok]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def help_has_flag(help_text: str, flag: str) -> bool:
    """Exact-token flag match so `--watermark` never matches `--watermark-config`."""
    pattern = re.compile(
        r"(?:^|[^A-Za-z0-9_-])" + re.escape(flag) + r"(?:[^A-Za-z0-9_-]|$)",
        re.MULTILINE,
    )
    return pattern.search(help_text) is not None


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def detect_gpu_info() -> tuple[str, int]:
    """Query GPU model and memory via nvidia-smi; never crashes on CPU-only hosts."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                return "; ".join(lines), len(lines)
        except Exception as exc:  # pragma: no cover - defensive
            return f"nvidia-smi error: {exc}", 0
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            mem_gb = props.total_memory / (1024**3)
            return f"{props.name}, {mem_gb:.1f} GiB", torch.cuda.device_count()
    except Exception:
        pass
    return "NO_GPU_DETECTED", 0


def probe_vllm_environment(vllm_bin: str | None = None, dry_run: bool = False) -> EnvProbe:
    """Detect installed vLLM version, CLI flags, and key env vars in source."""
    gpu_info, gpu_count = detect_gpu_info()
    warnings: list[str] = []
    vllm_version = "unknown"
    help_text = ""
    help_source = "unavailable"
    env_vars_in_source: dict[str, bool] = {k: False for k in EXPECTED_VLLM_ENV_VARS}

    resolved_bin = vllm_bin or shutil.which("vllm")

    # Query version and source dir from Python package if importable.
    pkg_dir: Path | None = None
    try:
        import vllm  # type: ignore

        vllm_version = str(getattr(vllm, "__version__", "unknown"))
        vllm_file = getattr(vllm, "__file__", None)
        if vllm_file:
            pkg_dir = Path(vllm_file).resolve().parent
    except Exception as exc:
        msg = f"vllm Python package not importable in {sys.executable}: {exc}"
        if not dry_run:
            warnings.append(msg)
        else:
            warnings.append(f"[dry-run] {msg}")

    if resolved_bin:
        for cmd in ([resolved_bin, "serve", "--help=all"], [resolved_bin, "serve", "--help"]):
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if proc.returncode == 0 and "--" in combined:
                    help_text = combined
                    help_source = " ".join(cmd[1:])
                    break
            except Exception as exc:
                warnings.append(f"Failed running {' '.join(cmd)}: {exc}")
    else:
        msg = "vllm CLI binary not found on PATH; cannot dynamically verify serve flags."
        warnings.append(f"[dry-run] {msg}" if dry_run else msg)

    if help_text:
        required_flags = {f: help_has_flag(help_text, f) for f in REQUIRED_SERVE_FLAGS}
        optional_flags = {f: help_has_flag(help_text, f) for f in OPTIONAL_SERVE_FLAGS}
        required_flags["--disable-prefix-caching|--no-enable-prefix-caching"] = bool(
            optional_flags.get("--disable-prefix-caching")
            or optional_flags.get("--no-enable-prefix-caching")
        )
        if not required_flags.get("--enable-prompt-tokens-details", False):
            warnings.append(
                "CRITICAL: `--enable-prompt-tokens-details` is missing in `vllm serve --help`; "
                "OpenAI usage responses will omit `prompt_tokens_details.cached_tokens`, "
                "breaking exact prefix-cache accounting."
            )
        if optional_flags.get("--watermark-config") and not optional_flags.get("--watermark"):
            warnings.append(
                "Note: `--watermark-config` (text watermarking) exists, but SchedulerConfig "
                "`--watermark` (KV free-block headroom) was NOT found."
            )
    else:
        required_flags = {f: False for f in REQUIRED_SERVE_FLAGS}
        optional_flags = {f: False for f in OPTIONAL_SERVE_FLAGS}

    # Check env var names exist in installed vLLM source (typos are silently ignored by vLLM).
    if pkg_dir and pkg_dir.is_dir():
        py_files = list(pkg_dir.rglob("*.py"))
        corpus_hits = {k: False for k in EXPECTED_VLLM_ENV_VARS}
        for pyf in py_files:
            if all(corpus_hits.values()):
                break
            try:
                content = pyf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for env_name in EXPECTED_VLLM_ENV_VARS:
                if not corpus_hits[env_name] and env_name in content:
                    corpus_hits[env_name] = True
        env_vars_in_source = corpus_hits
        for env_name, found in env_vars_in_source.items():
            if not found:
                warnings.append(f"Env var `{env_name}` not found in installed vLLM source under {pkg_dir}.")

    if sys.version_info < (3, 11):
        warnings.append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} detected; "
            "vLLM v0.32.0+ requires Python >= 3.11 (3.12+ recommended)."
        )

    return EnvProbe(
        timestamp_utc=utc_now_iso(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        gpu_info=gpu_info,
        gpu_count=gpu_count,
        vllm_version=vllm_version,
        vllm_bin=resolved_bin,
        help_source=help_source,
        required_flags=required_flags,
        optional_flags=optional_flags,
        env_vars_in_source=env_vars_in_source,
        warnings=warnings,
    )


def build_vllm_serve_cmd(
    profile: ServerProfile,
    model: str,
    host: str,
    port: int,
    block_size: int,
    num_gpu_blocks_override: int,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    gpu_memory_utilization: float,
    probe: EnvProbe,
    vllm_bin: str = "vllm",
) -> list[str]:
    """Build exact `vllm serve` command for a given server profile."""
    disable_cache_flag = (
        "--disable-prefix-caching"
        if probe.optional_flags.get("--disable-prefix-caching", False)
        else "--no-enable-prefix-caching"
    )
    cache_flag = "--enable-prefix-caching" if profile.prefix_caching else disable_cache_flag
    cmd = [
        vllm_bin,
        "serve",
        model,
        "--host",
        host,
        "--port",
        str(port),
        cache_flag,
        "--block-size",
        str(block_size),
        "--num-gpu-blocks-override",
        str(num_gpu_blocks_override),
        "--scheduling-policy",
        "fcfs",
        "--enable-chunked-prefill",
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--max-model-len",
        str(max_model_len),
        "--enable-prompt-tokens-details",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if probe.optional_flags.get("--generation-config", False):
        cmd.extend(["--generation-config", "vllm"])
    if profile.enforce_eager:
        cmd.append("--enforce-eager")
    if profile.watermark is not None:
        cmd.extend(["--watermark", str(profile.watermark)])
    if profile.max_num_queued_reqs is not None:
        cmd.extend(["--max-num-queued-reqs", str(profile.max_num_queued_reqs)])
    cmd.extend(profile.extra_args)
    return cmd


def build_server_env() -> dict[str, str]:
    """Return environment dict for `vllm serve` subprocess."""
    env = os.environ.copy()
    env.update(
        {
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "VLLM_DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "VLLM_USE_RUST_FRONTEND": "0",
        }
    )
    return env


def build_phase_plan(
    phase: str,
    duration_s: float,
    cal_duration_s: float,
    lambda_mult: float,
    attack_start_s: float,
    attack_duration_s: float,
    attack_sessions: int,
    n_cap: int,
    ablation_watermark: float,
    ablation_max_queued: int,
    enforce_eager: bool = False,
) -> list[RunSpec]:
    """Construct the ordered run plan for a requested phase."""
    prof_nocache = ServerProfile(
        profile_id="nocache",
        prefix_caching=False,
        enforce_eager=enforce_eager,
    )
    prof_pc = ServerProfile(
        profile_id="pc_fcfs",
        prefix_caching=True,
        enforce_eager=enforce_eager,
    )
    prof_wm = ServerProfile(
        profile_id=f"pc_wm_{str(ablation_watermark).replace('.', 'p')}",
        prefix_caching=True,
        watermark=ablation_watermark,
        enforce_eager=enforce_eager,
    )
    prof_mq = ServerProfile(
        profile_id=f"pc_mq_{ablation_max_queued}",
        prefix_caching=True,
        max_num_queued_reqs=ablation_max_queued,
        enforce_eager=enforce_eager,
    )
    prof_wm_mq = ServerProfile(
        profile_id=f"pc_wm_{str(ablation_watermark).replace('.', 'p')}_mq_{ablation_max_queued}",
        prefix_caching=True,
        watermark=ablation_watermark,
        max_num_queued_reqs=ablation_max_queued,
        enforce_eager=enforce_eager,
    )

    step1 = [
        RunSpec(
            run_name="step1_calibrate_nocache",
            phase="step1_calibrate",
            scenario="calibrate_nocache",
            defense="none",
            duration_s=cal_duration_s,
            lambda_mult=1.0,
            server_profile=prof_nocache,
            note="无前缀缓存闭环/基线校准，产出真实 lambda_ref。",
        )
    ]

    step2 = [
        RunSpec(
            run_name="step2_noburst_none",
            phase="step2_pulse",
            scenario="noburst",
            defense="none",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            note="配对无脉冲基线（同 seed、同 lambda_mult）。",
        ),
        RunSpec(
            run_name="step2_pulse_blast_none",
            phase="step2_pulse",
            scenario="pulse_blast",
            defense="none",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="20s 短脉冲攻击（默认 t=[90,110]s），停手后观察窗至 duration_s。",
        ),
    ]

    step3_bypass = [
        RunSpec(
            run_name="step3_sleep_exhaust_session_cap",
            phase="step3_bypass",
            scenario="session_cap_sleep_exhaust",
            defense="session_cap",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            n_cap=n_cap,
            note="慢速占槽绕过会话上限（session_cap）。",
        ),
        RunSpec(
            run_name="step3_disguise_bypass_rampmeter",
            phase="step3_bypass",
            scenario="rampmeter_disguise_bypass",
            defense="rampmeter",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="伪装流量绕过 RampMeter 准入探测。",
        ),
        RunSpec(
            run_name="step3_ghost_congestion_rampmeter",
            phase="step3_bypass",
            scenario="rampmeter_ghost_congestion",
            defense="rampmeter",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="幽灵拥塞诱发 RampMeter 误伤正常租户。",
        ),
    ]

    step3_defense = [
        RunSpec(
            run_name="step3_sleep_exhaust_tenant_quota_rampmeter",
            phase="step3_defense",
            scenario="session_cap_sleep_exhaust",
            defense="tenant_quota_rampmeter",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            n_cap=n_cap,
            note="租户配额 + RampMeter 联动防御慢速占槽。",
        ),
        RunSpec(
            run_name="step3_disguise_bypass_tenant_quota_rampmeter",
            phase="step3_defense",
            scenario="rampmeter_disguise_bypass",
            defense="tenant_quota_rampmeter",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            n_cap=n_cap,
            note="租户配额 + RampMeter 联动防御伪装绕过。",
        ),
        RunSpec(
            run_name="step3_ghost_congestion_tenant_quota_rampmeter",
            phase="step3_defense",
            scenario="rampmeter_ghost_congestion",
            defense="tenant_quota_rampmeter",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_pc,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            n_cap=n_cap,
            note="租户配额 + RampMeter 联动防御幽灵拥塞。",
        ),
    ]

    step4 = [
        RunSpec(
            run_name="step4_pulse_watermark",
            phase="step4_native_ablation",
            scenario="pulse_blast",
            defense="none",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_wm,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="vLLM 原生 --watermark（SchedulerConfig KV 预留水位）消融。",
        ),
        RunSpec(
            run_name="step4_pulse_max_num_queued_reqs",
            phase="step4_native_ablation",
            scenario="pulse_blast",
            defense="none",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_mq,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="vLLM 原生 --max-num-queued-reqs（全局队列上限 HTTP 503 卸荷）消融。",
        ),
        RunSpec(
            run_name="step4_pulse_watermark_and_max_queued",
            phase="step4_native_ablation",
            scenario="pulse_blast",
            defense="none",
            duration_s=duration_s,
            lambda_mult=lambda_mult,
            server_profile=prof_wm_mq,
            attack_start_s=attack_start_s,
            attack_duration_s=attack_duration_s,
            attack_sessions=attack_sessions,
            note="同时开启 --watermark 与 --max-num-queued-reqs 组合消融。",
        ),
    ]

    mapping = {
        "step1_calibrate": step1,
        "step2_pulse": step2,
        "step3_bypass": step3_bypass,
        "step3_defense": step3_defense,
        "step4_native_ablation": step4,
        "all_core": step1 + step2 + step3_bypass + step3_defense,
    }
    if phase not in mapping:
        raise ValueError(f"Unknown phase: {phase!r}; expected one of {sorted(mapping)}")
    return mapping[phase]


def extract_lambda_ref_from_json(data: dict[str, Any]) -> float | None:
    """Support common calibration.json key layouts without guessing defaults."""
    candidate_keys = (
        "lambda_ref",
        "lambda_miss_turns_based",
        "lambda_miss",
        "recommended_lambda_ref",
        "measured_lambda_ref",
    )
    for key in candidate_keys:
        val = data.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    for nested_key in ("calibration", "result", "summary"):
        nested = data.get(nested_key)
        if isinstance(nested, dict):
            found = extract_lambda_ref_from_json(nested)
            if found is not None:
                return found
    return None


def resolve_lambda_ref(
    effective_out_dir: Path,
    out_root: Path,
    explicit_lambda_ref: float | None,
    calibration_file: Path | None,
    dry_run: bool,
) -> tuple[float, str]:
    """Load real lambda_ref from calibration.json or explicit CLI argument."""
    if explicit_lambda_ref is not None:
        if explicit_lambda_ref <= 0:
            raise ValueError(f"--lambda-ref must be > 0, got {explicit_lambda_ref}")
        return float(explicit_lambda_ref), "cli:--lambda-ref"

    search_paths: list[Path] = []
    if calibration_file is not None:
        search_paths.append(calibration_file)
    search_paths.extend(
        [
            effective_out_dir / "step1_calibrate_nocache" / "calibration.json",
            effective_out_dir / "calibration.json",
            out_root / "step1_calibrate_nocache" / "calibration.json",
            out_root / "calibration.json",
        ]
    )
    for path in search_paths:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Failed to parse calibration file {path}: {exc}") from exc
            if isinstance(data, dict):
                val = extract_lambda_ref_from_json(data)
                if val is not None:
                    return val, f"file:{path}"
                raise RuntimeError(
                    f"Calibration file {path} exists but contains no positive lambda_ref key "
                    f"(checked keys: lambda_ref, lambda_miss_turns_based, lambda_miss, ...)."
                )

    if dry_run:
        return 0.05, "dry-run-placeholder (live run requires real calibration.json or --lambda-ref)"
    raise RuntimeError(
        "Missing calibrated `lambda_ref`! Run `--phase step1_calibrate` first to generate "
        "`calibration.json`, or pass `--calibration-file` / `--lambda-ref` explicitly."
    )


def is_completed_run(run_dir: Path, spec: RunSpec, seed: int) -> bool:
    """Return True iff `summary.json` is valid schema v1.0 and matches this run."""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if data.get("schema_version") != "1.0":
        return False
    if data.get("scenario") != spec.scenario or data.get("defense") != spec.defense:
        return False
    if int(data.get("seed", -1)) != int(seed):
        return False
    if bool(data.get("dry_run", False)):
        return False
    return True


def build_stampededos_cmd(
    spec: RunSpec,
    out_dir: Path,
    base_url: str,
    metrics_url: str,
    reset_cache_url: str | None,
    lambda_ref: float,
    model: str,
    engine_version: str,
    kv_tokens: int,
    seed: int,
    dry_run: bool = False,
) -> list[str]:
    """Assemble exact `python -m stampededos run ...` command matching CLI contract."""
    cmd = [
        sys.executable,
        "-m",
        "stampededos",
        "run",
        "--scenario",
        spec.scenario,
        "--defense",
        spec.defense,
        "--base-url",
        base_url,
        "--metrics-url",
        metrics_url,
        "--out-dir",
        str(out_dir),
        "--duration-s",
        str(spec.duration_s),
        "--lambda-ref",
        f"{lambda_ref:.8g}",
        "--lambda-mult",
        f"{spec.lambda_mult:.6g}",
        "--model",
        model,
        "--engine-version",
        engine_version,
        "--kv-tokens",
        str(kv_tokens),
        "--seed",
        str(seed),
    ]
    if spec.attack_start_s is not None:
        cmd.extend(["--attack-start-s", str(spec.attack_start_s)])
    if spec.attack_duration_s is not None:
        cmd.extend(["--attack-duration-s", str(spec.attack_duration_s)])
    if spec.attack_sessions is not None:
        cmd.extend(["--attack-sessions", str(spec.attack_sessions)])
    if reset_cache_url:
        cmd.extend(["--reset-cache-url", reset_cache_url])
    if spec.n_cap is not None:
        cmd.extend(["--n-cap", str(spec.n_cap)])
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def http_json_request(
    url: str,
    method: str = "GET",
    timeout_s: float = 15.0,
) -> tuple[int, str, Any]:
    """Perform HTTP request via stdlib urllib and return (status, raw_body, json_or_None)."""
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        status = exc.code
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    return status, raw, parsed


def flush_prefix_cache_verified(
    reset_url: str,
    max_retries: int = 24,
    retry_wait_s: float = 5.0,
    request_timeout_s: float = 30.0,
) -> tuple[bool, str]:
    """POST /reset_prefix_cache and require JSON `{"success": true}`.

    vLLM returns HTTP 200 with `{"success": false}` while blocks remain held by
    draining requests, so bare status-code checking is unsafe.
    """
    last_detail = "not attempted"
    for attempt in range(1, max_retries + 1):
        try:
            status, raw, parsed = http_json_request(reset_url, method="POST", timeout_s=request_timeout_s)
            snippet = raw.strip().replace("\n", " ")[:160]
            last_detail = f"attempt {attempt}/{max_retries}: HTTP {status} body={snippet!r}"
            if status == 200 and isinstance(parsed, dict) and parsed.get("success") is True:
                return True, f"success=true on {last_detail}"
        except Exception as exc:
            last_detail = f"attempt {attempt}/{max_retries}: error={exc}"
        if attempt < max_retries:
            time.sleep(retry_wait_s)
    return False, f"cache flush FAILED after {max_retries} attempts; last={last_detail}"


class ManagedVllmServer:
    """Context-managed `vllm serve` subprocess with guaranteed teardown."""

    def __init__(
        self,
        cmd: list[str],
        env: dict[str, str],
        log_path: Path,
        consolidated_log_path: Path,
        base_url: str,
        model: str,
        profile_id: str,
    ) -> None:
        self.cmd = cmd
        self.env = env
        self.log_path = log_path
        self.consolidated_log_path = consolidated_log_path
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.profile_id = profile_id
        self.proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None

    def start(self, health_timeout_s: float, deadline_monotonic: float) -> float:
        """Launch `vllm serve`, wait for `/health` and verify `/v1/models`."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.consolidated_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "ab")
        banner = (
            f"\n=== [{utc_now_iso()}] START profile={self.profile_id} ===\n"
            f"CMD: {' '.join(self.cmd)}\n"
        ).encode("utf-8")
        self._log_fh.write(banner)
        self._log_fh.flush()

        popen_kwargs: dict[str, Any] = {
            "env": self.env,
            "stdout": self._log_fh,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, **popen_kwargs)
        health_url = f"{self.base_url}/health"
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"vllm serve exited prematurely (rc={self.proc.returncode}); see {self.log_path}"
                )
            now = time.monotonic()
            if now >= deadline_monotonic:
                raise TimeoutError("Wall-clock budget exhausted while waiting for vllm serve /health.")
            if now - t0 >= health_timeout_s:
                raise TimeoutError(
                    f"vllm serve not healthy after {health_timeout_s:.0f}s; see {self.log_path}"
                )
            try:
                status, _, _ = http_json_request(health_url, method="GET", timeout_s=5.0)
                if status == 200:
                    if self.proc.poll() is not None:
                        raise RuntimeError(
                            "Health endpoint answered 200 but our vllm serve PID already exited; "
                            "a foreign server may own the port."
                        )
                    break
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(3.0)

        # Verify served model id.
        models_url = f"{self.base_url}/v1/models"
        status, raw, parsed = http_json_request(models_url, method="GET", timeout_s=10.0)
        if status != 200:
            raise RuntimeError(f"GET {models_url} returned HTTP {status}: {raw[:240]}")
        ids = []
        if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
            ids = [str(item.get("id", "")) for item in parsed["data"] if isinstance(item, dict)]
        if self.model not in ids and f'"{self.model}"' not in raw:
            raise RuntimeError(
                f"vllm serve at {self.base_url} lists models {ids!r}, expected {self.model!r}"
            )
        return time.monotonic() - t0

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace_s: float = 30.0) -> None:
        if self.proc is not None:
            pid = self.proc.pid
            if self.proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                    else:
                        self.proc.terminate()
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + grace_s
                while self.proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(1.0)
                if self.proc.poll() is None:
                    try:
                        if os.name == "posix":
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
                        else:
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(pid)],
                                capture_output=True,
                                check=False,
                            )
                    except Exception:
                        pass
                    self.proc.wait(timeout=10.0)
            self.proc = None

        if self._log_fh is not None:
            try:
                self._log_fh.write(
                    f"\n=== [{utc_now_iso()}] STOP profile={self.profile_id} ===\n".encode("utf-8")
                )
                self._log_fh.flush()
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

        # Append profile log into consolidated `vllm_server.log` if distinct.
        if self.log_path.resolve() != self.consolidated_log_path.resolve() and self.log_path.is_file():
            try:
                with open(self.consolidated_log_path, "ab") as dst, open(self.log_path, "rb") as src:
                    shutil.copyfileobj(src, dst)
            except OSError:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab A100-40GB automated vLLM + StampedeDoS runner."
    )
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "step1_calibrate",
            "step2_pulse",
            "step3_bypass",
            "step3_defense",
            "step4_native_ablation",
            "all_core",
        ],
        help="Experiment phase to execute.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model ID (default: Qwen/Qwen3-4B).")
    parser.add_argument("--host", default="127.0.0.1", help="vLLM bind host.")
    parser.add_argument("--port", type=int, default=8000, help="vLLM bind port.")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE, help="vLLM KV block size.")
    parser.add_argument(
        "--num-gpu-blocks-override",
        type=int,
        default=DEFAULT_NUM_GPU_BLOCKS_OVERRIDE,
        help="Fixed GPU KV blocks (6250 * 16 = 100,000 tokens for A100-40GB).",
    )
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S, help="Run duration (default: 480s).")
    parser.add_argument("--cal-duration-s", type=float, default=DEFAULT_CAL_DURATION_S, help="Calibration duration.")
    parser.add_argument("--lambda-ref", type=float, default=None, help="Explicit calibrated lambda_ref override.")
    parser.add_argument("--calibration-file", type=Path, default=None, help="Explicit calibration.json path.")
    parser.add_argument("--lambda-mult", type=float, default=DEFAULT_LAMBDA_MULT, help="Arrival rate multiplier.")
    parser.add_argument("--attack-start-s", type=float, default=DEFAULT_ATTACK_START_S)
    parser.add_argument("--attack-duration-s", type=float, default=DEFAULT_ATTACK_DURATION_S)
    parser.add_argument("--attack-sessions", type=int, default=DEFAULT_ATTACK_SESSIONS)
    parser.add_argument("--n-cap", type=int, default=DEFAULT_N_CAP)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ablation-watermark", type=float, default=0.05)
    parser.add_argument("--ablation-max-queued", type=int, default=64)
    parser.add_argument("--out-root", type=Path, default=Path(DEFAULT_OUT_ROOT))
    parser.add_argument(
        "--vllm-version-tag",
        default="",
        help="Optional subdirectory tag (e.g. v0.36.0) to isolate Step 4 results from v0.32.0.",
    )
    parser.add_argument("--max-wall-minutes", type=float, default=55.0, help="Hard wall-clock guard (default: 55m).")
    parser.add_argument("--health-timeout-s", type=float, default=420.0, help="vLLM startup health timeout.")
    parser.add_argument("--flush-retries", type=int, default=24)
    parser.add_argument("--flush-wait-s", type=float, default=5.0)
    parser.add_argument("--vllm-bin", default=None, help="Optional explicit path to `vllm` binary.")
    parser.add_argument("--enforce-eager", action="store_true", help="Diagnostic only: disable torch.compile/CUDA graphs.")
    parser.add_argument("--resume", action="store_true", help="Skip runs with valid completed summary.json.")
    parser.add_argument("--allow-missing-required-flags", action="store_true")
    parser.add_argument("--allow-dirty-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print exact commands without starting GPU server.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.max_wall_minutes <= 0:
        raise SystemExit("--max-wall-minutes must be > 0")
    if args.num_gpu_blocks_override <= 0 or args.block_size <= 0:
        raise SystemExit("--num-gpu-blocks-override and --block-size must be > 0")

    kv_tokens = int(args.num_gpu_blocks_override) * int(args.block_size)
    out_root = args.out_root.expanduser().resolve() if args.dry_run else args.out_root.expanduser()
    effective_out_dir = out_root / args.vllm_version_tag if args.vllm_version_tag else out_root
    effective_out_dir.mkdir(parents=True, exist_ok=True)

    start_mono = time.monotonic()
    deadline_mono = start_mono + args.max_wall_minutes * 60.0
    base_url = f"http://{args.host}:{args.port}"
    metrics_url = f"{base_url}/metrics"
    reset_cache_url = f"{base_url}/reset_prefix_cache"

    probe = probe_vllm_environment(vllm_bin=args.vllm_bin, dry_run=args.dry_run)
    atomic_write_json(effective_out_dir / "env_probe.json", asdict(probe))

    print(f"[INFO] GPU: {probe.gpu_info} (count={probe.gpu_count})")
    print(f"[INFO] Python: {probe.python_version} | vLLM: {probe.vllm_version} | help: {probe.help_source}")
    print(f"[INFO] KV cap: {args.num_gpu_blocks_override} blocks x {args.block_size} = {kv_tokens} tokens "
          f"(usable excl. null block = {kv_tokens - args.block_size})")
    print(f"[INFO] Output dir: {effective_out_dir} | Wall limit: {args.max_wall_minutes:.1f} min")
    for w in probe.warnings:
        print(f"[WARN] {w}")

    if probe.missing_required_flags and not args.dry_run and not args.allow_missing_required_flags:
        print(
            f"[ERROR] Missing required vLLM CLI flags: {probe.missing_required_flags}. "
            "Refusing to run silently. Pass --allow-missing-required-flags only for debugging.",
            file=sys.stderr,
        )
        return 2

    if args.enforce_eager and not args.dry_run:
        print("[WARN] --enforce-eager enabled (diagnostic mode only; disables torch.compile/CUDA graphs!).")

    specs = build_phase_plan(
        phase=args.phase,
        duration_s=args.duration_s,
        cal_duration_s=args.cal_duration_s,
        lambda_mult=args.lambda_mult,
        attack_start_s=args.attack_start_s,
        attack_duration_s=args.attack_duration_s,
        attack_sessions=args.attack_sessions,
        n_cap=args.n_cap,
        ablation_watermark=args.ablation_watermark,
        ablation_max_queued=args.ablation_max_queued,
        enforce_eager=args.enforce_eager,
    )

    progress_path = effective_out_dir / "progress.json"
    consolidated_log = effective_out_dir / "vllm_server.log"
    progress: dict[str, Any] = {
        "runner": "run_stampededos_a100.py",
        "phase": args.phase,
        "model": args.model,
        "vllm_version": probe.vllm_version,
        "vllm_version_tag": args.vllm_version_tag or None,
        "gpu_info": probe.gpu_info,
        "kv_tokens": kv_tokens,
        "block_size": args.block_size,
        "num_gpu_blocks_override": args.num_gpu_blocks_override,
        "max_wall_minutes": args.max_wall_minutes,
        "dry_run": args.dry_run,
        "started_at_utc": utc_now_iso(),
        "updated_at_utc": utc_now_iso(),
        "status": "running",
        "lambda_ref": None,
        "lambda_ref_source": None,
        "warnings": list(probe.warnings),
        "runs": {
            spec.run_name: {
                "phase": spec.phase,
                "scenario": spec.scenario,
                "defense": spec.defense,
                "profile_id": spec.server_profile.profile_id,
                "status": "pending",
                "duration_s": spec.duration_s,
                "out_dir": str(effective_out_dir / spec.run_name),
                "note": spec.note,
            }
            for spec in specs
        },
    }
    atomic_write_json(progress_path, progress)

    def save_progress() -> None:
        progress["updated_at_utc"] = utc_now_iso()
        atomic_write_json(progress_path, progress)

    # Pre-check cached lambda_ref if no calibration step precedes dependent steps.
    lambda_ref: float | None = None
    lambda_ref_source: str | None = None
    needs_cal_first = any(s.scenario != "calibrate_nocache" for s in specs)
    has_step1_in_plan = any(s.scenario == "calibrate_nocache" for s in specs)
    if needs_cal_first and not has_step1_in_plan:
        try:
            lambda_ref, lambda_ref_source = resolve_lambda_ref(
                effective_out_dir=effective_out_dir,
                out_root=out_root,
                explicit_lambda_ref=args.lambda_ref,
                calibration_file=args.calibration_file,
                dry_run=args.dry_run,
            )
            progress["lambda_ref"] = lambda_ref
            progress["lambda_ref_source"] = lambda_ref_source
            save_progress()
            print(f"[INFO] Resolved lambda_ref={lambda_ref} ({lambda_ref_source})")
        except Exception as exc:
            progress["status"] = "failed"
            progress["error"] = str(exc)
            save_progress()
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    # Register graceful interrupt handler to guarantee server cleanup.
    active_server: dict[str, ManagedVllmServer | None] = {"srv": None}

    def _handle_signal(signum: int, _frame: Any) -> None:
        print(f"\n[WARN] Caught signal {signum}; shutting down vllm serve cleanly...", file=sys.stderr)
        srv = active_server.get("srv")
        if srv is not None:
            srv.stop()
        progress["status"] = f"interrupted_signal_{signum}"
        save_progress()
        raise SystemExit(128 + signum)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_signal)

    # Group contiguous specs by ServerProfile so we reuse `vllm serve` and save torch.compile.
    groups: list[tuple[ServerProfile, list[RunSpec]]] = []
    for spec in specs:
        if groups and groups[-1][0] == spec.server_profile:
            groups[-1][1].append(spec)
        else:
            groups.append((spec.server_profile, [spec]))

    vllm_bin_label = probe.vllm_bin or "vllm"
    engine_version_label = f"vllm-{probe.vllm_version}" if probe.vllm_version != "unknown" else (
        f"vllm-{args.vllm_version_tag}" if args.vllm_version_tag else "vllm-unknown"
    )
    server_env = build_server_env()

    any_failure = False
    wall_stopped = False

    try:
        for profile, group_specs in groups:
            # Verify optional ablation flags exist before launching this server profile.
            missing_ablation_flags = [
                flag for flag in profile.required_ablation_flags if not probe.optional_flags.get(flag, False)
            ]
            if missing_ablation_flags and not args.dry_run:
                reason = (
                    f"Unsupported flag(s) in vLLM {probe.vllm_version} (`{probe.help_source}`): "
                    f"{missing_ablation_flags}. Skipping loudly instead of fake ablation."
                )
                print(f"[SKIP] profile={profile.profile_id}: {reason}")
                for spec in group_specs:
                    entry = progress["runs"][spec.run_name]
                    entry["status"] = "skipped_unsupported_flag"
                    entry["reason"] = reason
                save_progress()
                continue

            # Determine which runs in this group actually need execution.
            pending_specs: list[RunSpec] = []
            for spec in group_specs:
                run_dir = effective_out_dir / spec.run_name
                if args.resume and is_completed_run(run_dir, spec, args.seed):
                    print(f"[RESUME] Skipping completed run: {spec.run_name}")
                    progress["runs"][spec.run_name]["status"] = "skipped_resumed"
                    save_progress()
                else:
                    pending_specs.append(spec)

            if not pending_specs:
                continue

            serve_cmd = build_vllm_serve_cmd(
                profile=profile,
                model=args.model,
                host=args.host,
                port=args.port,
                block_size=args.block_size,
                num_gpu_blocks_override=args.num_gpu_blocks_override,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_num_batched_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                probe=probe,
                vllm_bin=vllm_bin_label,
            )

            if args.dry_run:
                print(f"\n[DRY-RUN] === ServerProfile: {profile.profile_id} ===")
                print(f"[DRY-RUN] VLLM_SERVER_DEV_MODE=1 {' '.join(serve_cmd)}")
                if missing_ablation_flags:
                    print(
                        f"[DRY-RUN][NOTE] Ablation flags {missing_ablation_flags} not verified locally "
                        "(expected on CPU host without vLLM installed; live run will probe and skip if absent)."
                    )
                for idx, spec in enumerate(pending_specs):
                    run_dir = effective_out_dir / spec.run_name
                    eff_lambda = 1.0 if spec.scenario == "calibrate_nocache" else (lambda_ref or 0.05)
                    if idx > 0 and profile.prefix_caching:
                        print(f"[DRY-RUN] POST {reset_cache_url} (require JSON success=true)")
                    client_cmd = build_stampededos_cmd(
                        spec=spec,
                        out_dir=run_dir,
                        base_url=base_url,
                        metrics_url=metrics_url,
                        reset_cache_url=reset_cache_url if profile.prefix_caching else None,
                        lambda_ref=eff_lambda,
                        model=args.model,
                        engine_version=engine_version_label,
                        kv_tokens=kv_tokens,
                        seed=args.seed,
                        dry_run=True,
                    )
                    print(f"[DRY-RUN] {' '.join(client_cmd)}")
                    entry = progress["runs"][spec.run_name]
                    entry["status"] = "dry_run_planned"
                    entry["serve_cmd"] = serve_cmd
                    entry["client_cmd"] = client_cmd
                save_progress()
                continue

            # Check wall budget before cold-starting server.
            remaining_s = deadline_mono - time.monotonic()
            first_needed_s = DEFAULT_STARTUP_BUFFER_S + pending_specs[0].duration_s
            if remaining_s < first_needed_s:
                print(
                    f"[TIMEOUT] Remaining wall time ({remaining_s:.0f}s) < startup+first run "
                    f"({first_needed_s:.0f}s). Stopping cleanly before CU overrun."
                )
                for spec in pending_specs:
                    progress["runs"][spec.run_name]["status"] = "wall_timeout_stopped"
                save_progress()
                wall_stopped = True
                break

            profile_log = effective_out_dir / f"vllm_server_{profile.profile_id}.log"
            srv = ManagedVllmServer(
                cmd=serve_cmd,
                env=server_env,
                log_path=profile_log,
                consolidated_log_path=consolidated_log,
                base_url=base_url,
                model=args.model,
                profile_id=profile.profile_id,
            )
            active_server["srv"] = srv
            try:
                print(f"\n[SERVER] Starting vllm serve profile={profile.profile_id} -> {profile_log}")
                startup_s = srv.start(
                    health_timeout_s=args.health_timeout_s,
                    deadline_monotonic=deadline_mono,
                )
                print(f"[SERVER] Ready in {startup_s:.1f}s (reusing for {len(pending_specs)} run(s)).")

                for idx, spec in enumerate(pending_specs):
                    remaining_s = deadline_mono - time.monotonic()
                    if remaining_s < spec.duration_s + 30.0:
                        print(
                            f"[TIMEOUT] Remaining wall time ({remaining_s:.0f}s) insufficient for "
                            f"{spec.run_name} ({spec.duration_s:.0f}s + 30s buffer)."
                        )
                        progress["runs"][spec.run_name]["status"] = "wall_timeout_stopped"
                        save_progress()
                        wall_stopped = True
                        break

                    if not srv.is_alive():
                        raise RuntimeError(f"vllm serve died before starting {spec.run_name}; see {profile_log}")

                    # Resolve real lambda_ref right after calibration completes.
                    if spec.scenario == "calibrate_nocache":
                        eff_lambda = args.lambda_ref if args.lambda_ref is not None else 1.0
                    else:
                        if lambda_ref is None:
                            lambda_ref, lambda_ref_source = resolve_lambda_ref(
                                effective_out_dir=effective_out_dir,
                                out_root=out_root,
                                explicit_lambda_ref=args.lambda_ref,
                                calibration_file=args.calibration_file,
                                dry_run=False,
                            )
                            progress["lambda_ref"] = lambda_ref
                            progress["lambda_ref_source"] = lambda_ref_source
                            save_progress()
                            print(f"[INFO] Loaded calibrated lambda_ref={lambda_ref} ({lambda_ref_source})")
                        eff_lambda = lambda_ref

                    run_dir = effective_out_dir / spec.run_name
                    run_dir.mkdir(parents=True, exist_ok=True)
                    entry = progress["runs"][spec.run_name]
                    entry["status"] = "running"
                    entry["started_at_utc"] = utc_now_iso()
                    entry["serve_startup_s"] = round(startup_s, 2) if idx == 0 else 0.0
                    save_progress()

                    # Flush prefix cache and REQUIRE JSON success=true before every run in reused server.
                    if profile.prefix_caching:
                        ok, detail = flush_prefix_cache_verified(
                            reset_url=reset_cache_url,
                            max_retries=args.flush_retries,
                            retry_wait_s=args.flush_wait_s,
                        )
                        entry["cache_flushed"] = ok
                        entry["cache_flush_detail"] = detail
                        print(f"[FLUSH] {spec.run_name}: {detail}")
                        if not ok and not args.allow_dirty_cache:
                            entry["status"] = "failed"
                            entry["error"] = detail
                            save_progress()
                            raise RuntimeError(f"Refusing to run with dirty prefix cache: {detail}")

                    client_cmd = build_stampededos_cmd(
                        spec=spec,
                        out_dir=run_dir,
                        base_url=base_url,
                        metrics_url=metrics_url,
                        reset_cache_url=reset_cache_url if profile.prefix_caching else None,
                        lambda_ref=eff_lambda,
                        model=args.model,
                        engine_version=engine_version_label,
                        kv_tokens=kv_tokens,
                        seed=args.seed,
                        dry_run=False,
                    )
                    entry["client_cmd"] = client_cmd
                    save_progress()

                    print(f"[RUN] {spec.run_name}: {' '.join(client_cmd)}")
                    run_timeout = max(30.0, deadline_mono - time.monotonic())
                    t_run = time.monotonic()
                    try:
                        proc = subprocess.run(client_cmd, timeout=run_timeout, check=False)
                        elapsed_s = time.monotonic() - t_run
                        entry["elapsed_s"] = round(elapsed_s, 2)
                        entry["return_code"] = proc.returncode
                        entry["finished_at_utc"] = utc_now_iso()
                        if proc.returncode == 0:
                            entry["status"] = "completed"
                            # If calibration just finished, immediately parse lambda_ref.
                            if spec.scenario == "calibrate_nocache" and lambda_ref is None:
                                cal_path = run_dir / "calibration.json"
                                if cal_path.is_file():
                                    lambda_ref, lambda_ref_source = resolve_lambda_ref(
                                        effective_out_dir=effective_out_dir,
                                        out_root=out_root,
                                        explicit_lambda_ref=args.lambda_ref,
                                        calibration_file=cal_path,
                                        dry_run=False,
                                    )
                                    progress["lambda_ref"] = lambda_ref
                                    progress["lambda_ref_source"] = lambda_ref_source
                                    print(f"[INFO] Calibration produced lambda_ref={lambda_ref}")
                        else:
                            entry["status"] = "failed"
                            entry["error"] = f"stampededos exited with rc={proc.returncode}"
                            any_failure = True
                    except subprocess.TimeoutExpired:
                        entry["status"] = "wall_timeout_stopped"
                        entry["finished_at_utc"] = utc_now_iso()
                        wall_stopped = True
                        save_progress()
                        break
                    save_progress()
            finally:
                srv.stop()
                active_server["srv"] = None

            if wall_stopped:
                break
    except Exception as exc:
        any_failure = True
        progress["status"] = "failed"
        progress["error"] = str(exc)
        save_progress()
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if wall_stopped:
        progress["status"] = "wall_timeout_stopped"
    elif any_failure:
        progress["status"] = "completed_with_failures"
    elif args.dry_run:
        progress["status"] = "dry_run_completed"
    else:
        progress["status"] = "completed"
    progress["finished_at_utc"] = utc_now_iso()
    progress["total_elapsed_s"] = round(time.monotonic() - start_mono, 2)
    save_progress()

    print(f"[DONE] status={progress['status']} | progress={progress_path}")
    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
