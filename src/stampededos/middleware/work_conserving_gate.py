"""Role-blind, work-conserving admission-control gate for vLLM frontends.

零重依赖（仅标准库）的独立参考实现，可直接挂在 vLLM / OpenAI 兼容网关前端：
1. Work-conserving：全局 ``total_slots < n_cap`` 且钳位 ``S(t) + delta <= C`` 时不因静态配额误拒。
2. 竞争态空闲回收：仅在槽位/KV 吃紧时优先回收过期微小空闲会话，其次允许低份额租户回收超份额过期空闲会话。
3. 续轮增量重检与指数衰减：拦截超过 ``max_step_growth_tokens`` 的突增；完全忽略 ``role`` 与租户命名。

FastAPI / Starlette integration snippet::

    from fastapi import FastAPI, HTTPException, Request
    from stampededos.middleware import GateConfig, WorkConservingGate

    app, gate = FastAPI(), WorkConservingGate(GateConfig(kv_tokens=100_000, n_cap=16))

    @app.post("/v1/completions")
    async def proxy(req: Request):
        body = await req.json()
        sid, tid = req.headers["x-session-id"], req.headers["x-tenant-id"]
        turn_idx = int(req.headers.get("x-turn-idx", "0"))
        est = int(body.get("estimated_prompt_tokens", 512))
        ok, _, reason = (
            await gate.acquire(sid, tid, est)
            if turn_idx == 0
            else (gate.on_turn_start(sid, tid, turn_idx, est, is_follow_up=True)[0], 0.0, "")
        )
        if not ok:
            raise HTTPException(status_code=429, detail=reason or "admission_rejected")
        try:
            prompt_tok, out_tok, resp = await forward_to_vllm(body)
            gate.on_turn_end(sid, prompt_tok, out_tok)
            return resp
        finally:
            if body.get("session_done"):
                gate.release(sid)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


def _bucket_lookup(val: float, edges: Tuple[float, ...] | Tuple[int, ...], values: Tuple[Any, ...]) -> Any:
    for edge, out in zip(edges, values):
        if val < edge:
            return out
    return values[-1]


@dataclass(frozen=True)
class GateConfig:
    """Configuration for :class:`WorkConservingGate`."""

    kv_tokens: int = 100_000
    safety_factor: float = 0.90
    n_cap: int = 16
    tenant_kv_share: float = 0.45
    solo_kv_share: float = 0.92
    tenant_session_share: float = 0.40
    max_step_growth_tokens: int = 1500
    idle_decay_tau_s: float = 6.0
    tiny_prompt_ratio_threshold: float = 0.25
    tiny_prompt_decay_tau_s: float = 1.5
    sleep_reclaim_idle_s: float = 8.0
    delta_bins_turns: Tuple[int, ...] = (2, 5, 10, 15)
    delta_bins_tokens: Tuple[int, ...] = (2600, 3250, 4200, 5200, 6500)
    idle_bins_s: Tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 300.0)
    idle_return_probs: Tuple[float, ...] = (0.97, 0.85, 0.65, 0.40, 0.18, 0.05)


@dataclass
class SessionState:
    """Per-session accounting state tracked by :class:`WorkConservingGate`."""

    session_id: str
    tenant_id: str
    admitted_at_s: float
    last_turn_end_s: float
    active_request: bool = True
    turns_completed: int = 0
    last_tokens: int = 0
    reserved_tokens: int = 0
    first_prompt_tokens: int = 0
    total_tokens_served: int = 0
    reclaimed: bool = False
    reclaim_reason: Optional[str] = None
    on_reclaim: Optional[Callable[[str], None]] = None


class WorkConservingGate:
    """Standalone, tenant-equality-only work-conserving admission controller."""

    def __init__(
        self,
        cfg: Optional[GateConfig] = None,
        *,
        now_fn: Optional[Callable[[], float]] = None,
        on_evict: Optional[Callable[[SessionState], None]] = None,
    ) -> None:
        self.cfg = cfg or GateConfig()
        self._now = now_fn or time.monotonic
        self._on_evict = on_evict
        self._cap = float(self.cfg.kv_tokens) * float(self.cfg.safety_factor)
        self._sessions: Dict[str, SessionState] = {}
        self.events: List[Dict[str, Any]] = []
        self.n_followup_rejected = 0
        self.n_idle_reclaimed = 0

    def delta_for_turns(self, completed_turns: int) -> float:
        return float(_bucket_lookup(completed_turns, self.cfg.delta_bins_turns, self.cfg.delta_bins_tokens))

    def base_return_prob(self, idle_s: float) -> float:
        return float(_bucket_lookup(max(0.0, idle_s), self.cfg.idle_bins_s, self.cfg.idle_return_probs))

    def _is_tiny(self, sess: SessionState) -> bool:
        d0 = max(1.0, float(self.cfg.delta_bins_tokens[0]))
        return (float(max(sess.last_tokens, sess.first_prompt_tokens)) / d0) < self.cfg.tiny_prompt_ratio_threshold

    def _tiny_delta(self, tokens: int, base_delta: float) -> float:
        return min(base_delta, max(256.0, 2.0 * float(max(tokens, 64))))

    def _effective_demand(self, sess: SessionState, now: float) -> float:
        base_delta = self.delta_for_turns(sess.turns_completed)
        is_tiny = self._is_tiny(sess)
        delta = self._tiny_delta(sess.last_tokens, base_delta) if is_tiny else base_delta
        if sess.active_request:
            p_eff = 1.0
        else:
            idle_s = max(0.0, now - sess.last_turn_end_s)
            tau = self.cfg.tiny_prompt_decay_tau_s if is_tiny else self.cfg.idle_decay_tau_s
            p_eff = self.base_return_prob(idle_s) * math.exp(-idle_s / max(0.1, tau))
        return p_eff * (float(sess.last_tokens) + delta)

    def _new_demand(self, prompt_tokens_est: int) -> float:
        d0 = float(self.cfg.delta_bins_tokens[0])
        is_tiny = float(prompt_tokens_est) / max(1.0, d0) < self.cfg.tiny_prompt_ratio_threshold
        delta = self._tiny_delta(prompt_tokens_est, d0) if is_tiny else d0
        return float(prompt_tokens_est) + delta

    def _live(self) -> List[SessionState]:
        return [s for s in self._sessions.values() if not s.reclaimed]

    def _counts_and_demands(self, now: float) -> Tuple[Dict[str, int], Dict[str, float]]:
        counts: Dict[str, int] = {}
        demands: Dict[str, float] = {}
        for s in self._live():
            counts[s.tenant_id] = counts.get(s.tenant_id, 0) + 1
            demands[s.tenant_id] = demands.get(s.tenant_id, 0.0) + self._effective_demand(s, now)
        return counts, demands

    def _fair_kv_cap(self, tid: str, tenants: set[str]) -> float:
        return self._cap * (self.cfg.solo_kv_share if not (tenants - {tid}) else self.cfg.tenant_kv_share)

    def _fair_slot_cap(self, tid: str, tenants: set[str]) -> int:
        return self.cfg.n_cap if not (tenants - {tid}) else max(1, int(math.floor(self.cfg.n_cap * self.cfg.tenant_session_share)))

    def _clamped_global(self, demands: Dict[str, float], req_tid: str) -> float:
        other_cap = self._cap * self.cfg.tenant_kv_share
        return sum(min(v, other_cap) if tid != req_tid else v for tid, v in demands.items())

    @property
    def C(self) -> float:
        return self._cap

    @property
    def S_t(self) -> float:
        _, demands = self._counts_and_demands(self._now())
        per_cap = self._cap * (self.cfg.solo_kv_share if len(demands) <= 1 else self.cfg.tenant_kv_share)
        return sum(min(v, per_cap) for v in demands.values())

    def snapshot(self) -> Dict[str, Any]:
        """Return lightweight observability counters for Prometheus or structured logs."""
        live = self._live()
        return {"S_t": self.S_t, "C": self.C, "live_sessions": len(live), "live_tenants": len({s.tenant_id for s in live}),
                "n_idle_reclaimed": self.n_idle_reclaimed, "n_followup_rejected": self.n_followup_rejected}

    def _candidates(
        self, req_tid: str, now: float, counts: Dict[str, int], demands: Dict[str, float],
        tenants: set[str], *, for_kv: bool, exclude_sid: Optional[str] = None,
    ) -> List[SessionState]:
        fair_slots, fair_kv = self._fair_slot_cap(req_tid, tenants), self._fair_kv_cap(req_tid, tenants)
        req_over = demands.get(req_tid, 0.0) >= fair_kv if for_kv else counts.get(req_tid, 0) >= fair_slots
        multi, ranked = len(tenants) > 1, []
        for s in self._live():
            if s.session_id == exclude_sid or s.active_request or s.tenant_id == req_tid:
                continue
            idle_s, is_tiny = max(0.0, now - s.last_turn_end_s), self._is_tiny(s)
            min_idle = min(self.cfg.sleep_reclaim_idle_s, self.cfg.tiny_prompt_decay_tau_s) if is_tiny else self.cfg.sleep_reclaim_idle_s
            if idle_s < min_idle:
                continue
            cand_slot_over = multi and counts.get(s.tenant_id, 0) > fair_slots
            cand_kv_over = multi and demands.get(s.tenant_id, 0.0) > fair_kv
            if not is_tiny and (req_over or not (cand_kv_over if for_kv else cand_slot_over)):
                continue
            tps = float(max(s.total_tokens_served, s.last_tokens)) / max(1.0, now - s.admitted_at_s)
            ranked.append(((0 if is_tiny else 1, 0 if cand_slot_over else 1, 0 if cand_kv_over else 1, tps, -idle_s, s.last_turn_end_s), s))
        return [s for _, s in sorted(ranked, key=lambda x: x[0])]

    def _evict(self, sess: SessionState, now: float, reason: str) -> None:
        sess.reclaimed, sess.reclaim_reason = True, reason
        self.n_idle_reclaimed += 1
        self.events.append({"t_s": now, "event": "reclaim_idle_slot", "session_id": sess.session_id, "tenant_id": sess.tenant_id, "reason": reason})
        if self._on_evict is not None:
            self._on_evict(sess)
        if sess.on_reclaim is not None:
            sess.on_reclaim(reason)

    def _try_reclaim_kv(
        self, req_tid: str, needed: float, now: float, counts: Dict[str, int],
        demands: Dict[str, float], tenants: set[str], exclude_sid: Optional[str] = None,
    ) -> bool:
        if self._clamped_global(demands, req_tid) + needed <= self._cap:
            return True
        sim, chosen = dict(demands), []
        for cand in self._candidates(req_tid, now, counts, demands, tenants, for_kv=True, exclude_sid=exclude_sid):
            d_cand = self._effective_demand(cand, now)
            if d_cand <= 0.0:
                continue
            sim[cand.tenant_id] = max(0.0, sim.get(cand.tenant_id, 0.0) - d_cand)
            chosen.append(cand)
            if self._clamped_global(sim, req_tid) + needed <= self._cap:
                for victim in chosen:
                    self._evict(victim, now, "reclaimed_idle_kv")
                return True
        return False

    async def acquire(
        self, session_id: str, tenant_id: str, prompt_tokens_est: int,
        *, on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        """Admit a new session whenever global headroom or reclaimable idle slots allow."""
        now = self._now()
        counts, demands = self._counts_and_demands(now)
        tenants = set(counts.keys()) | {tenant_id}
        if sum(counts.values()) >= self.cfg.n_cap:
            cands = self._candidates(tenant_id, now, counts, demands, tenants, for_kv=False)
            if not cands:
                over = len(tenants) > 1 and counts.get(tenant_id, 0) >= self._fair_slot_cap(tenant_id, tenants)
                return False, 0.0, ("rejected_tenant_slot_quota" if over else "rejected_global_cap")
            self._evict(cands[0], now, "reclaimed_idle_quota")
            counts, demands = self._counts_and_demands(now)
            tenants = set(counts.keys()) | {tenant_id}
        v_new = self._new_demand(prompt_tokens_est)
        if not self._try_reclaim_kv(tenant_id, v_new, now, counts, demands, tenants):
            over = len(tenants) > 1 and demands.get(tenant_id, 0.0) + v_new > self._fair_kv_cap(tenant_id, tenants)
            return False, 0.0, ("rejected_tenant_kv_quota" if over else "rejected_global_kv_cap")
        tok = int(prompt_tokens_est)
        self._sessions[session_id] = SessionState(
            session_id, tenant_id, now, now, True, 0, tok, tok, tok, 0, False, None, on_reclaim
        )
        return True, 0.0, "ok"

    def on_turn_start(
        self, session_id: str, tenant_id: str, turn_idx: int, prompt_tokens_est: int,
        *, is_follow_up: bool = True,
    ) -> Tuple[bool, str]:
        """Re-check per-step token growth and uncovered KV expansion before each turn."""
        del turn_idx
        sess = self._sessions.get(session_id)
        if sess is None:
            return False, "rejected_missing_session"
        if sess.reclaimed:
            return False, sess.reclaim_reason or "reclaimed_idle_quota"
        now = self._now()
        if is_follow_up:
            growth = int(prompt_tokens_est) - sess.reserved_tokens
            if growth > self.cfg.max_step_growth_tokens:
                self.n_followup_rejected += 1
                return False, "rejected_step_growth_budget"
            if growth > 0:
                d0, base = max(1.0, float(self.cfg.delta_bins_tokens[0])), self.delta_for_turns(sess.turns_completed)
                old_tiny = self._is_tiny(sess)
                old_delta = self._tiny_delta(sess.last_tokens, base) if old_tiny else base
                new_tok = max(sess.last_tokens, int(prompt_tokens_est))
                new_tiny = (float(max(new_tok, sess.first_prompt_tokens)) / d0) < self.cfg.tiny_prompt_ratio_threshold
                new_delta = self._tiny_delta(new_tok, base) if new_tiny else base
                uncovered = float(growth) + (new_delta - old_delta) if (old_tiny and not new_tiny and new_delta > old_delta) else max(0.0, float(growth) - old_delta)
                counts, demands = self._counts_and_demands(now)
                tenants = set(demands.keys()) | {tenant_id}
                multi, kv_cap = len(tenants) > 1, self._fair_kv_cap(tenant_id, tenants)
                over_phys = multi and (sum(float(s.last_tokens) for s in self._live()) + float(growth) > self._cap) and (demands.get(tenant_id, 0.0) + float(growth) > kv_cap)
                if uncovered > 0.0 or over_phys:
                    need = max(uncovered, float(growth) if over_phys else 0.0)
                    if not self._try_reclaim_kv(tenant_id, need, now, counts, demands, tenants, exclude_sid=session_id):
                        self.n_followup_rejected += 1
                        return False, ("rejected_tenant_kv_growth_quota" if multi and demands.get(tenant_id, 0.0) + float(growth) > kv_cap else "rejected_global_kv_growth_cap")
        sess.active_request = True
        sess.last_tokens = max(sess.last_tokens, int(prompt_tokens_est))
        sess.reserved_tokens = max(sess.reserved_tokens, int(prompt_tokens_est))
        return True, "ok"

    def on_turn_end(self, session_id: str, prompt_tokens_actual: int, output_tokens_actual: int) -> None:
        """Record served token count and transition the session to idle decay state."""
        sess = self._sessions.get(session_id)
        if sess is not None:
            served = max(0, int(prompt_tokens_actual)) + max(0, int(output_tokens_actual))
            sess.active_request, sess.turns_completed = False, sess.turns_completed + 1
            sess.last_tokens, sess.total_tokens_served, sess.last_turn_end_s = served, sess.total_tokens_served + served, self._now()

    def release(self, session_id: str) -> None:
        """Remove a finished or aborted session from gate tracking."""
        self._sessions.pop(session_id, None)
