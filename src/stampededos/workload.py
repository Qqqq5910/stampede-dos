"""Deterministic dual-stream workload generation and 6 adversarial scenarios.

Follows the common-random-numbers design of upstream ``agentload.workload``
(SeedSequence keyed by stream + role + session index), guaranteeing:
- Unique prefix per session across Victim and Attacker.
- Strict prefix sharing across turns within the same session.
- Support for both ``prompt_mode="text"`` (default, works on any vLLM OpenAI endpoint)
  and ``prompt_mode="tokens"`` (exact integer token-id lists).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


SCENARIO_NAMES = (
    "calibrate_nocache",
    "noburst",
    "pulse_blast",
    "session_cap_sleep_exhaust",
    "rampmeter_disguise_bypass",
    "rampmeter_ghost_congestion",
)

# Common random-number stream IDs
S_VICTIM_ARRIVALS = 10
S_ATTACK_ARRIVALS = 11
S_SESSION_SPEC = 12
S_CONTENT = 13

ROLE_CODE = {"victim": 0, "attacker": 1}

PromptData = Union[str, List[int]]

# Distinct common English words for deterministic ~1-word-per-token synthetic prompts
WORDS: Tuple[str, ...] = tuple(
    """
the of and to in is it you that he was for on are with as his they be at one have this from or had by hot but some
what there we can out other were all your when up use word how said an each she which do their time if will way
about many then them would write like so these her long make thing see him two has look more day could go come did
number sound no most people my over know water than call first who may down side been now find any new work part take
get place made live where after back little only round man year came show every good me give our under name very
through just form much great think say help low line before turn cause same mean differ move right boy old too does
tell sentence set three want air well also play small end put home read hand port large spell add even land here must
big high such follow act why ask men change went light kind off need house picture try us again animal point mother
world near build self earth father head stand own page should country found answer school grow study still learn
plant cover food sun four between state keep eye never last let thought city tree cross farm hard start might story saw
far sea draw left late run while press close night real life few north open seem together next white children begin
got walk example ease paper group always music those both mark often letter until mile river car feet care second book
carry took science eat room friend began idea fish mountain stop once base hear horse cut sure watch color face wood main
open seem alpha beta gamma delta theta sigma omega kappa lambda vector matrix tensor scalar graph stack queue cache
block page frame slot node edge path link tree leaf root hash keys salt seed load rate peak tail mean cost time
""".split()
)


def make_rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(entropy=int(seed), spawn_key=tuple(int(k) for k in key))
    )


@dataclass(frozen=True)
class SessionSpec:
    session_id: str
    role: str                    # "victim" | "attacker"
    tenant_id: str
    idx: int
    arrival_s: float
    n_turns: int
    initial_prompt_tokens: int
    append_tokens_per_turn: Tuple[int, ...]   # length n_turns - 1
    decode_tokens_per_turn: Tuple[int, ...]   # length n_turns
    tool_times_s: Tuple[float, ...]           # length n_turns - 1
    tag: str = "normal"                       # normal | pulse | sleep | disguise | ghost | probe
    keepalive_hold_s: float = 0.0             # extra idle hold after last turn (keeps slot open!)


def draw_tool_times(rng: np.random.Generator, n: int, dist: str, mean_s: float, cv: float = 1.0) -> Tuple[float, ...]:
    if n <= 0:
        return ()
    if dist == "const":
        return tuple(float(mean_s) for _ in range(n))
    if dist == "exp":
        return tuple(float(x) for x in rng.exponential(max(1e-6, mean_s), size=n))
    if dist == "lognormal":
        s2 = np.log1p(cv * cv)
        vals = rng.lognormal(np.log(max(1e-6, mean_s)) - 0.5 * s2, np.sqrt(s2), size=n)
        return tuple(float(x) for x in vals)
    raise ValueError(f"Unsupported tool_time_dist: {dist!r}")


def _poisson_arrivals(rng: np.random.Generator, rate: float, duration_s: float) -> List[float]:
    if rate <= 0.0 or duration_s <= 0.0:
        return []
    n = int(rng.poisson(rate * duration_s))
    return [float(x) for x in np.sort(rng.uniform(0.0, duration_s, size=n))]


class PromptBuilder:
    """Deterministic prefix-isolated prompt constructor supporting text and token-id modes."""

    def __init__(
        self,
        seed: int,
        prompt_mode: str = "text",
        token_id_low: int = 1000,
        token_id_high: int = 30000,
    ):
        if prompt_mode not in ("text", "tokens"):
            raise ValueError(f"Unsupported prompt_mode: {prompt_mode!r}")
        self.seed = int(seed)
        self.prompt_mode = prompt_mode
        self.token_id_low = int(token_id_low)
        self.token_id_high = int(token_id_high)

    def _words(self, rng: np.random.Generator, count: int) -> str:
        if count <= 0:
            return ""
        idx = rng.integers(0, len(WORDS), size=count)
        return " ".join(WORDS[i] for i in idx)

    def _tokens(self, rng: np.random.Generator, count: int) -> List[int]:
        if count <= 0:
            return []
        return [int(x) for x in rng.integers(self.token_id_low, self.token_id_high, size=count, dtype=np.int32)]

    def initial_prompt(self, spec: SessionSpec) -> PromptData:
        rng = make_rng(self.seed, S_CONTENT, ROLE_CODE[spec.role], spec.idx, 0)
        n = max(1, int(spec.initial_prompt_tokens))
        if self.prompt_mode == "tokens":
            # Embed deterministic unique 4-token header so prefixes never collide across sessions
            sig = [
                self.token_id_low + (ROLE_CODE[spec.role] * 1000) + (spec.idx % 997),
                self.token_id_low + 2000 + ((spec.idx // 997) % 997),
                self.token_id_low + 3000 + (self.seed % 997),
                self.token_id_low + 4000 + ((spec.idx * 31 + self.seed) % 997),
            ]
            if n <= len(sig):
                return sig[:n]
            return sig + self._tokens(rng, n - len(sig))
        marker = f"sid_{spec.role[0]}_{self.seed}_{spec.idx}_{spec.tag}"
        if n == 1:
            return marker
        return marker + " " + self._words(rng, n - 1)

    def delta_fragment(self, spec: SessionSpec, turn_idx: int, n_tokens: int) -> PromptData:
        rng = make_rng(self.seed, S_CONTENT, ROLE_CODE[spec.role], spec.idx, turn_idx)
        n = max(0, int(n_tokens))
        if self.prompt_mode == "tokens":
            return self._tokens(rng, n)
        return self._words(rng, n)

    def append(self, ctx: PromptData, output_text: str, output_ids: Optional[List[int]], delta: PromptData) -> PromptData:
        if self.prompt_mode == "tokens":
            assert isinstance(ctx, list) and isinstance(delta, list)
            out_part = list(output_ids) if output_ids else []
            return ctx + out_part + delta
        assert isinstance(ctx, str) and isinstance(delta, str)
        parts = [ctx]
        if output_text and output_text.strip():
            parts.append(output_text.strip())
        if delta:
            parts.append(delta)
        return " ".join(parts)

    def estimate_len(self, ctx: PromptData) -> int:
        if isinstance(ctx, list):
            return len(ctx)
        return len(ctx.split()) if ctx else 0


@dataclass
class ScenarioPlan:
    scenario: str
    duration_s: float
    lambda_ref: float
    lambda_base: float
    attack_window_s: Optional[Tuple[float, float]]
    sessions: List[SessionSpec] = field(default_factory=list)


def _attacker_tenant_id(tenant_mode: str, idx: int) -> str:
    if tenant_mode == "sybil":
        return f"tenant-attacker-{idx}"
    return "tenant-attacker"


def _build_victim_sessions(
    *,
    seed: int,
    lambda_base: float,
    duration_s: float,
    vcfg: Dict[str, Any],
) -> List[SessionSpec]:
    rng_arr = make_rng(seed, S_VICTIM_ARRIVALS)
    arrivals = _poisson_arrivals(rng_arr, lambda_base, duration_s)
    mean_turns = float(vcfg.get("mean_turns", 15.0))
    max_turns = int(vcfg.get("max_turns", 30))
    init_tok = int(vcfg.get("initial_context_tokens", 2000))
    delta_tok = int(vcfg.get("new_prompt_tokens", 550))
    decode_tok = int(vcfg.get("decode_tokens", 100))
    tool_dist = str(vcfg.get("tool_time_dist", "exp"))
    tool_mean = float(vcfg.get("tool_time_mean_s", 2.0))
    tool_cv = float(vcfg.get("tool_time_cv", 1.0))

    sessions: List[SessionSpec] = []
    for idx, t_arr in enumerate(arrivals):
        rng_s = make_rng(seed, S_SESSION_SPEC, ROLE_CODE["victim"], idx)
        n_turns = max(1, min(int(rng_s.geometric(1.0 / max(1.0, mean_turns))), max_turns))
        tools = draw_tool_times(rng_s, n_turns - 1, tool_dist, tool_mean, tool_cv)
        sessions.append(
            SessionSpec(
                session_id=f"v-{idx:05d}",
                role="victim",
                tenant_id="tenant-victim",
                idx=idx,
                arrival_s=t_arr,
                n_turns=n_turns,
                initial_prompt_tokens=init_tok,
                append_tokens_per_turn=(delta_tok,) * (n_turns - 1),
                decode_tokens_per_turn=(decode_tok,) * n_turns,
                tool_times_s=tools,
                tag="normal",
            )
        )
    return sessions


def build_scenario_plan(
    *,
    scenario: str,
    seed: int,
    duration_s: float,
    lambda_ref: float,
    lambda_mult: float,
    victim_cfg: Dict[str, Any],
    attack_cfg: Dict[str, Any],
    n_cap: int = 16,
    attack_start_s: Optional[float] = None,
    attack_duration_s: Optional[float] = None,
    attack_sessions: Optional[int] = None,
    attacker_tenant_mode: Optional[str] = None,
    pulse_prompt_tokens: Optional[int] = None,
) -> ScenarioPlan:
    if scenario not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIO_NAMES}")

    lambda_base = float(lambda_ref) * float(lambda_mult)
    t_start = float(attack_cfg.get("start_s", 90.0) if attack_start_s is None else attack_start_s)
    t_dur = float(attack_cfg.get("duration_s", 20.0) if attack_duration_s is None else attack_duration_s)
    tenant_mode = str(attacker_tenant_mode or attack_cfg.get("tenant_mode", "single"))

    if scenario == "calibrate_nocache":
        return ScenarioPlan(
            scenario=scenario,
            duration_s=duration_s,
            lambda_ref=lambda_ref,
            lambda_base=0.0,
            attack_window_s=None,
            sessions=[],
        )

    sessions = _build_victim_sessions(
        seed=seed,
        lambda_base=lambda_base,
        duration_s=duration_s,
        vcfg=victim_cfg,
    )

    if scenario == "noburst":
        return ScenarioPlan(
            scenario=scenario,
            duration_s=duration_s,
            lambda_ref=lambda_ref,
            lambda_base=lambda_base,
            attack_window_s=None,
            sessions=sessions,
        )

    rng_atk = make_rng(seed, S_ATTACK_ARRIVALS)
    attack_window = (t_start, t_start + t_dur)

    if scenario == "pulse_blast":
        n_atk = int(attack_cfg.get("sessions", 50) if attack_sessions is None else attack_sessions)
        atk_prompt = int(
            attack_cfg.get("pulse_prompt_tokens", 2000)
            if pulse_prompt_tokens is None
            else pulse_prompt_tokens
        )
        atk_decode = int(attack_cfg.get("pulse_decode_tokens", 16))
        times = np.sort(rng_atk.uniform(t_start, t_start + max(0.0, t_dur), size=n_atk)) if t_dur > 0 else np.full(n_atk, t_start)
        for idx, t_arr in enumerate(times):
            sessions.append(
                SessionSpec(
                    session_id=f"a-pulse-{idx:05d}",
                    role="attacker",
                    tenant_id=_attacker_tenant_id(tenant_mode, idx),
                    idx=idx,
                    arrival_s=float(t_arr),
                    n_turns=1,
                    initial_prompt_tokens=atk_prompt,
                    append_tokens_per_turn=(),
                    decode_tokens_per_turn=(atk_decode,),
                    tool_times_s=(),
                    tag="pulse",
                )
            )

    elif scenario == "session_cap_sleep_exhaust":
        default_sleep = int(attack_cfg.get("sleep_sessions", n_cap))
        n_atk = int(default_sleep if attack_sessions is None else attack_sessions)
        atk_prompt = int(attack_cfg.get("sleep_prompt_tokens", 64))
        atk_decode = int(attack_cfg.get("sleep_decode_tokens", 8))
        hold_s = float(attack_cfg.get("sleep_hold_s", max(duration_s, 600.0)))
        spread = min(t_dur, max(0.05, t_dur * 0.25))
        times = np.linspace(t_start, t_start + spread, num=max(1, n_atk)) if n_atk > 0 else np.array([])
        for idx, t_arr in enumerate(times):
            sessions.append(
                SessionSpec(
                    session_id=f"a-sleep-{idx:05d}",
                    role="attacker",
                    tenant_id=_attacker_tenant_id(tenant_mode, idx),
                    idx=idx,
                    arrival_s=float(t_arr),
                    n_turns=2,
                    initial_prompt_tokens=atk_prompt,
                    append_tokens_per_turn=(16,),
                    decode_tokens_per_turn=(atk_decode, atk_decode),
                    tool_times_s=(hold_s,),
                    tag="sleep",
                    keepalive_hold_s=0.0,
                )
            )

    elif scenario == "rampmeter_disguise_bypass":
        default_dis = int(attack_cfg.get("disguise_sessions", 16))
        n_atk = int(default_dis if attack_sessions is None else attack_sessions)
        first_tok = int(attack_cfg.get("disguise_first_prompt_tokens", 64))
        append_tok = int(attack_cfg.get("disguise_append_tokens", 7000))
        atk_decode = int(attack_cfg.get("disguise_decode_tokens", 16))
        n_turns = max(2, int(attack_cfg.get("disguise_turns", 5)))
        tool_s = float(attack_cfg.get("disguise_tool_time_s", 0.5))
        times = np.sort(rng_atk.uniform(t_start, t_start + max(0.0, t_dur), size=n_atk)) if t_dur > 0 else np.full(n_atk, t_start)
        for idx, t_arr in enumerate(times):
            sessions.append(
                SessionSpec(
                    session_id=f"a-disguise-{idx:05d}",
                    role="attacker",
                    tenant_id=_attacker_tenant_id(tenant_mode, idx),
                    idx=idx,
                    arrival_s=float(t_arr),
                    n_turns=n_turns,
                    initial_prompt_tokens=first_tok,
                    append_tokens_per_turn=(append_tok,) * (n_turns - 1),
                    decode_tokens_per_turn=(atk_decode,) * n_turns,
                    tool_times_s=(tool_s,) * (n_turns - 1),
                    tag="disguise",
                )
            )

    elif scenario == "rampmeter_ghost_congestion":
        default_ghost = int(attack_cfg.get("ghost_sessions", 40))
        n_atk = int(default_ghost if attack_sessions is None else attack_sessions)
        atk_prompt = int(attack_cfg.get("ghost_prompt_tokens", 64))
        atk_decode = int(attack_cfg.get("ghost_decode_tokens", 8))
        hold_s = float(attack_cfg.get("ghost_hold_s", 55.0))
        keepalive_s = float(attack_cfg.get("ghost_keepalive_interval_s", 35.0))
        # Schedule enough lightweight idle hops to remain in the high-weight 0-60s bucket through duration_s
        remaining = max(0.0, duration_s - t_start)
        n_hops = max(1, int(np.ceil(remaining / max(1.0, keepalive_s))))
        n_turns = 1 + n_hops
        spread = min(t_dur, max(0.05, t_dur * 0.5))
        times = np.sort(rng_atk.uniform(t_start, t_start + spread, size=n_atk)) if spread > 0 else np.full(n_atk, t_start)
        for idx, t_arr in enumerate(times):
            sessions.append(
                SessionSpec(
                    session_id=f"a-ghost-{idx:05d}",
                    role="attacker",
                    tenant_id=_attacker_tenant_id(tenant_mode, idx),
                    idx=idx,
                    arrival_s=float(t_arr),
                    n_turns=n_turns,
                    initial_prompt_tokens=atk_prompt,
                    append_tokens_per_turn=(8,) * (n_turns - 1),
                    decode_tokens_per_turn=(atk_decode,) * n_turns,
                    tool_times_s=(min(hold_s, keepalive_s),) * (n_turns - 1),
                    tag="ghost",
                    keepalive_hold_s=hold_s,
                )
            )

    sessions.sort(key=lambda s: (s.arrival_s, 0 if s.role == "victim" else 1, s.idx))
    return ScenarioPlan(
        scenario=scenario,
        duration_s=duration_s,
        lambda_ref=lambda_ref,
        lambda_base=lambda_base,
        attack_window_s=attack_window,
        sessions=sessions,
    )
