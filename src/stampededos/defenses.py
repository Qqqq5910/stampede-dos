"""Admission-control defenses for StampedeDoS.

Defenses implemented:
1. ``none`` (NoControlGate): greedy work-conserving admission with no limit.
2. ``session_cap`` (SessionCapGate): static session concurrency cap (default n_cap=16),
   supporting FIFO wait-with-timeout or immediate reject policies.
3. ``rampmeter`` (RampMeterProxy): faithful proxy of RampMeter (arXiv:2612.38927):
   - First-turn-only admission check: reject if ``S(t) + v_new > C``.
   - Subsequent follow-up turns bypass admission completely.
   - 5-bucket expected context growth ``Delta(m_s)`` and 6-bucket idle return
     probability ``P_hat_k`` (including high weight 0.97 on 0-10s idle).
   - No tenant isolation.
4. ``rampmeter_delay_queue`` (RampMeterDelayQueue): RampMeter paper delay-queue semantics
   where first-turn admission enters a FIFO wait queue (polling every ``0.2s`` or event
   wakeup) until ``S(t) + v_new <= C`` at head-of-line or ``admission_timeout_s`` expires.
   Follow-up turns still bypass admission completely.
5. ``tenant_quota_rampmeter`` (TenantQuotaRampMeter, v1): historical baseline kept intact.
6. ``tenant_quota_rampmeter_v2`` (TenantQuotaRampMeterV2, v2): role-blind, work-conserving
   admission control backed by :class:`stampededos.middleware.WorkConservingGate`.
"""
from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .middleware import GateConfig, SessionState, WorkConservingGate


DEFENSE_NAMES = (
    "none",
    "session_cap",
    "rampmeter",
    "rampmeter_delay_queue",
    "tenant_quota_rampmeter",
    "tenant_quota_rampmeter_v2",
)


@dataclass
class TrackedSession:
    session_id: str
    tenant_id: str
    role: str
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


class BaseDefense:
    """Common interface for all StampedeDoS admission controllers."""

    name: str = "base"

    def __init__(self, now_fn: Optional[Callable[[], float]] = None):
        self._now = now_fn or time.monotonic
        self._active_by_role: Dict[str, int] = {"victim": 0, "attacker": 0}
        self._victim_gated: int = 0
        self._sessions: Dict[str, TrackedSession] = {}
        self.events: List[Dict[str, Any]] = []

    @property
    def S_t(self) -> Optional[float]:
        return None

    @property
    def C(self) -> Optional[float]:
        return None

    def _inc_active(self, role: str) -> None:
        self._active_by_role[role] = self._active_by_role.get(role, 0) + 1

    def _dec_active(self, role: str) -> None:
        self._active_by_role[role] = max(0, self._active_by_role.get(role, 0) - 1)

    def client_gauges(self) -> Dict[str, Any]:
        return {
            "client_victim_active": int(self._active_by_role.get("victim", 0)),
            "client_attacker_active": int(self._active_by_role.get("attacker", 0)),
            "client_victim_gated": int(self._victim_gated),
            "rampmeter_S_t": self.S_t,
            "rampmeter_C": self.C,
        }

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        raise NotImplementedError

    def on_turn_start(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        turn_idx: int,
        prompt_tokens_est: int,
        *,
        is_follow_up: bool,
    ) -> Tuple[bool, str]:
        sess = self._sessions.get(session_id)
        if sess is not None:
            if sess.reclaimed:
                return False, sess.reclaim_reason or "reclaimed_idle_slot"
            sess.active_request = True
        return True, "ok"

    def on_turn_end(
        self,
        session_id: str,
        prompt_tokens_actual: int,
        output_tokens_actual: int,
    ) -> None:
        sess = self._sessions.get(session_id)
        if sess is not None:
            sess.active_request = False
            sess.turns_completed += 1
            sess.last_tokens = max(0, int(prompt_tokens_actual) + int(output_tokens_actual))
            sess.last_turn_end_s = self._now()

    def release(self, session_id: str) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is not None and not sess.reclaimed:
            self._dec_active(sess.role)


class NoControlGate(BaseDefense):
    """Unbounded greedy admission baseline."""

    name = "none"

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        now = self._now()
        self._sessions[session_id] = TrackedSession(
            session_id=session_id,
            tenant_id=tenant_id,
            role=role,
            admitted_at_s=now,
            last_turn_end_s=now,
            active_request=True,
            last_tokens=int(prompt_tokens_est),
            reserved_tokens=int(prompt_tokens_est),
            first_prompt_tokens=int(prompt_tokens_est),
            on_reclaim=on_reclaim,
        )
        self._inc_active(role)
        return True, 0.0, "ok"


class SessionCapGate(BaseDefense):
    """Static concurrency cap across all sessions (no tenant isolation)."""

    name = "session_cap"

    def __init__(
        self,
        *,
        n_cap: int = 16,
        cap_policy: str = "wait",
        admission_timeout_s: float = 5.0,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(now_fn=now_fn)
        if n_cap < 1:
            raise ValueError("n_cap must be >= 1")
        if cap_policy not in ("wait", "reject"):
            raise ValueError(f"Unsupported cap_policy: {cap_policy!r}")
        self.n_cap = int(n_cap)
        self.cap_policy = cap_policy
        self.admission_timeout_s = max(0.0, float(admission_timeout_s))
        self._waiters: Deque[Tuple[asyncio.Future[None], str]] = deque()
        self._held: int = 0

    def _pop_live_waiter(self) -> Optional[Tuple[asyncio.Future[None], str]]:
        while self._waiters:
            fut, role = self._waiters.popleft()
            if not fut.done():
                return fut, role
        return None

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        t0 = self._now()
        if self._held < self.n_cap and not self._waiters:
            self._held += 1
            self._register(session_id, tenant_id, role, prompt_tokens_est, t0, on_reclaim)
            return True, 0.0, "ok"

        if self.cap_policy == "reject":
            return False, 0.0, "rejected_session_cap"

        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (fut, role)
        self._waiters.append(entry)
        if role == "victim":
            self._victim_gated += 1
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=self.admission_timeout_s)
        except asyncio.TimeoutError:
            if fut.done() and not fut.cancelled():
                # Race: slot was just handed over right as timeout fired; pass it forward.
                self._handoff_or_decrement()
            else:
                fut.cancel()
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
            return False, self._now() - t0, "rejected_cap_timeout"
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self._handoff_or_decrement()
            else:
                fut.cancel()
                try:
                    self._waiters.remove(entry)
                except ValueError:
                    pass
            raise
        finally:
            if role == "victim":
                self._victim_gated = max(0, self._victim_gated - 1)

        now = self._now()
        self._register(session_id, tenant_id, role, prompt_tokens_est, now, on_reclaim)
        return True, now - t0, "ok"

    def _register(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        now: float,
        on_reclaim: Optional[Callable[[str], None]],
    ) -> None:
        self._sessions[session_id] = TrackedSession(
            session_id=session_id,
            tenant_id=tenant_id,
            role=role,
            admitted_at_s=now,
            last_turn_end_s=now,
            active_request=True,
            last_tokens=int(prompt_tokens_est),
            reserved_tokens=int(prompt_tokens_est),
            first_prompt_tokens=int(prompt_tokens_est),
            on_reclaim=on_reclaim,
        )
        self._inc_active(role)

    def _handoff_or_decrement(self) -> None:
        nxt = self._pop_live_waiter()
        if nxt is not None:
            fut, _ = nxt
            fut.set_result(None)
        else:
            self._held = max(0, self._held - 1)

    def release(self, session_id: str) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is not None and not sess.reclaimed:
            self._dec_active(sess.role)
            self._handoff_or_decrement()


@dataclass(frozen=True)
class RampMeterConfig:
    kv_tokens: int = 100_000
    safety_factor: float = 0.90
    # 5-bucket expected future context growth Delta(m_s) keyed by completed turn count m_s
    delta_bins_turns: Tuple[int, ...] = (2, 5, 10, 15)
    delta_bins_tokens: Tuple[int, ...] = (2600, 3250, 4200, 5200, 6500)
    # 6-bucket idle return probabilities P_hat_k keyed by idle duration in seconds
    idle_bins_s: Tuple[float, ...] = (10.0, 30.0, 60.0, 120.0, 300.0)
    idle_return_probs: Tuple[float, ...] = (0.97, 0.85, 0.65, 0.40, 0.18, 0.05)


def _bucket_lookup(val: float, edges: Tuple[float, ...] | Tuple[int, ...], values: Tuple[Any, ...]) -> Any:
    for edge, out in zip(edges, values):
        if val < edge:
            return out
    return values[-1]


class RampMeterProxy(BaseDefense):
    """Faithful proxy of RampMeter (arXiv:2612.38927).

    Key faithful properties:
    - Capacity ``C = safety_factor * kv_tokens``.
    - First-turn-only admission check: reject if ``S(t) + v_new > C``.
    - Follow-up turns bypass admission completely (no re-check on growth).
    - 5-bucket ``Delta(m_s)`` and 6-bucket idle return probability ``P_hat_k``
      (0-10s bucket carries 0.97 weight).
    - No tenant isolation.
    """

    name = "rampmeter"

    def __init__(
        self,
        cfg: Optional[RampMeterConfig] = None,
        *,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(now_fn=now_fn)
        self.cfg = cfg or RampMeterConfig()
        self._cap = float(self.cfg.kv_tokens) * float(self.cfg.safety_factor)
        self.n_bypassed_followups = 0

    def delta_for_turns(self, completed_turns: int) -> float:
        return float(_bucket_lookup(completed_turns, self.cfg.delta_bins_turns, self.cfg.delta_bins_tokens))

    def return_prob_for_idle(self, idle_s: float) -> float:
        return float(_bucket_lookup(max(0.0, idle_s), self.cfg.idle_bins_s, self.cfg.idle_return_probs))

    def _session_demand(self, sess: TrackedSession, now: float) -> float:
        delta = self.delta_for_turns(sess.turns_completed)
        if sess.active_request:
            p_ret = 1.0
        else:
            p_ret = self.return_prob_for_idle(now - sess.last_turn_end_s)
        return p_ret * (float(sess.last_tokens) + delta)

    @property
    def C(self) -> float:
        return self._cap

    @property
    def S_t(self) -> float:
        now = self._now()
        return sum(self._session_demand(s, now) for s in self._sessions.values() if not s.reclaimed)

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        now = self._now()
        v_new = float(prompt_tokens_est) + self.delta_for_turns(0)
        s_now = sum(self._session_demand(s, now) for s in self._sessions.values() if not s.reclaimed)
        if s_now + v_new > self._cap:
            return False, 0.0, "rejected_rampmeter"
        self._sessions[session_id] = TrackedSession(
            session_id=session_id,
            tenant_id=tenant_id,
            role=role,
            admitted_at_s=now,
            last_turn_end_s=now,
            active_request=True,
            last_tokens=int(prompt_tokens_est),
            reserved_tokens=int(prompt_tokens_est),
            first_prompt_tokens=int(prompt_tokens_est),
            on_reclaim=on_reclaim,
        )
        self._inc_active(role)
        return True, 0.0, "ok"

    def on_turn_start(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        turn_idx: int,
        prompt_tokens_est: int,
        *,
        is_follow_up: bool,
    ) -> Tuple[bool, str]:
        # Faithful arXiv:2612.38927 behavior: follow-up turns bypass admission checks completely.
        sess = self._sessions.get(session_id)
        if sess is not None:
            sess.active_request = True
            sess.last_tokens = max(sess.last_tokens, int(prompt_tokens_est))
        if is_follow_up:
            self.n_bypassed_followups += 1
            return True, "bypass"
        return True, "ok"


class RampMeterDelayQueue(RampMeterProxy):
    """RampMeter with FIFO delay-queue admission semantics (arXiv:2612.38927).

    Unlike ``RampMeterProxy`` (which immediately rejects when ``S(t) + v_new > C``),
    new first-turn sessions wait in a FIFO queue until ``S(t) + v_new <= C`` at the
    head of the queue, or until ``admission_timeout_s`` elapses. Wakes immediately on
    ``release()`` / ``on_turn_end()`` / head removal, and polls every ``poll_interval_s``
    so idle decay is observed promptly. Follow-up turns still bypass admission.
    """

    name = "rampmeter_delay_queue"

    def __init__(
        self,
        cfg: Optional[RampMeterConfig] = None,
        *,
        admission_timeout_s: float = 60.0,
        poll_interval_s: float = 0.2,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(cfg, now_fn=now_fn)
        self.admission_timeout_s = max(0.0, float(admission_timeout_s))
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self._waiters: Deque[Tuple[object, asyncio.Event]] = deque()

    def _can_admit(self, v_new: float, now: float) -> bool:
        s_now = sum(self._session_demand(s, now) for s in self._sessions.values() if not s.reclaimed)
        return s_now + v_new <= self._cap

    def _register(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        now: float,
        on_reclaim: Optional[Callable[[str], None]],
    ) -> None:
        self._sessions[session_id] = TrackedSession(
            session_id=session_id,
            tenant_id=tenant_id,
            role=role,
            admitted_at_s=now,
            last_turn_end_s=now,
            active_request=True,
            last_tokens=int(prompt_tokens_est),
            reserved_tokens=int(prompt_tokens_est),
            first_prompt_tokens=int(prompt_tokens_est),
            on_reclaim=on_reclaim,
        )
        self._inc_active(role)

    def _wake_head(self) -> None:
        if self._waiters:
            self._waiters[0][1].set()

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        t0 = self._now()
        v_new = float(prompt_tokens_est) + self.delta_for_turns(0)
        if not self._waiters and self._can_admit(v_new, t0):
            self._register(session_id, tenant_id, role, prompt_tokens_est, t0, on_reclaim)
            return True, 0.0, "ok"
        if self.admission_timeout_s <= 0.0:
            return False, 0.0, "rejected_rampmeter_timeout"

        entry: Tuple[object, asyncio.Event] = (object(), asyncio.Event())
        self._waiters.append(entry)
        if role == "victim":
            self._victim_gated += 1
        try:
            while True:
                now = self._now()
                if self._waiters and self._waiters[0] is entry and self._can_admit(v_new, now):
                    self._waiters.popleft()
                    self._register(session_id, tenant_id, role, prompt_tokens_est, now, on_reclaim)
                    self._wake_head()
                    return True, max(0.0, now - t0), "ok"
                remaining = self.admission_timeout_s - (now - t0)
                if remaining <= 0.0:
                    return False, max(0.0, now - t0), "rejected_rampmeter_timeout"
                ev = entry[1]
                ev.clear()
                wait_for_s = min(self.poll_interval_s, remaining)
                try:
                    await asyncio.wait_for(ev.wait(), timeout=wait_for_s)
                except asyncio.TimeoutError:
                    pass
        finally:
            try:
                was_head = bool(self._waiters) and self._waiters[0] is entry
                self._waiters.remove(entry)
                if was_head:
                    self._wake_head()
            except ValueError:
                pass
            if role == "victim":
                self._victim_gated = max(0, self._victim_gated - 1)

    def on_turn_end(
        self,
        session_id: str,
        prompt_tokens_actual: int,
        output_tokens_actual: int,
    ) -> None:
        super().on_turn_end(session_id, prompt_tokens_actual, output_tokens_actual)
        self._wake_head()

    def release(self, session_id: str) -> None:
        super().release(session_id)
        self._wake_head()


@dataclass(frozen=True)
class TenantQuotaConfig:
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


class TenantQuotaRampMeter(BaseDefense):
    """Tenant-blind minimal defense fixing RampMeter's three structural gaps.

    1. Per-tenant KV share & concurrency cap when multiple tenants compete,
       plus work-conserving reclamation of excess idle reservation slots.
    2. Follow-up turn re-admission check against per-turn growth budget and tenant quota.
    3. Fast exponential idle-weight decay scaled by observed prompt footprint so
       tiny idle ghost pings cannot inflate global ``S(t)``.
    """

    name = "tenant_quota_rampmeter"

    def __init__(
        self,
        cfg: Optional[TenantQuotaConfig] = None,
        *,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        super().__init__(now_fn=now_fn)
        self.cfg = cfg or TenantQuotaConfig()
        self._cap = float(self.cfg.kv_tokens) * float(self.cfg.safety_factor)
        self.n_followup_rejected = 0
        self.n_idle_reclaimed = 0

    def delta_for_turns(self, completed_turns: int) -> float:
        return float(_bucket_lookup(completed_turns, self.cfg.delta_bins_turns, self.cfg.delta_bins_tokens))

    def base_return_prob(self, idle_s: float) -> float:
        return float(_bucket_lookup(max(0.0, idle_s), self.cfg.idle_bins_s, self.cfg.idle_return_probs))

    def _effective_session_demand(self, sess: TrackedSession, now: float) -> float:
        base_delta = self.delta_for_turns(sess.turns_completed)
        d0 = max(1.0, float(self.cfg.delta_bins_tokens[0]))
        # Scale predicted delta down for tiny-prompt sessions after first turn (stops ghost inflation).
        prompt_ratio = float(max(sess.last_tokens, sess.first_prompt_tokens)) / d0
        is_tiny = prompt_ratio < self.cfg.tiny_prompt_ratio_threshold
        if is_tiny:
            delta = min(base_delta, max(256.0, 2.0 * float(max(sess.last_tokens, 64))))
        else:
            delta = base_delta

        if sess.active_request:
            p_eff = 1.0
        else:
            idle_s = max(0.0, now - sess.last_turn_end_s)
            p_base = self.base_return_prob(idle_s)
            tau = self.cfg.tiny_prompt_decay_tau_s if is_tiny else self.cfg.idle_decay_tau_s
            decay = math.exp(-idle_s / max(0.1, tau))
            p_eff = p_base * decay

        return p_eff * (float(sess.last_tokens) + delta)

    def _live_sessions(self) -> List[TrackedSession]:
        return [s for s in self._sessions.values() if not s.reclaimed]

    def _tenant_demands(self, now: float) -> Dict[str, float]:
        totals: Dict[str, float] = {}
        for s in self._live_sessions():
            totals[s.tenant_id] = totals.get(s.tenant_id, 0.0) + self._effective_session_demand(s, now)
        return totals

    def _tenant_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in self._live_sessions():
            counts[s.tenant_id] = counts.get(s.tenant_id, 0) + 1
        return counts

    def _fair_kv_cap(self, tenant_id: str, live_tenants: set[str]) -> float:
        other_tenants = live_tenants - {tenant_id}
        if not other_tenants:
            return self._cap * self.cfg.solo_kv_share
        return self._cap * self.cfg.tenant_kv_share

    def _fair_slot_cap(self, tenant_id: str, live_tenants: set[str]) -> int:
        other_tenants = live_tenants - {tenant_id}
        if not other_tenants:
            return self.cfg.n_cap
        return max(1, int(math.floor(self.cfg.n_cap * self.cfg.tenant_session_share)))

    def _global_capped_demand(self, now: float, cap_per_tenant: float) -> float:
        # Each tenant's contribution to global S(t) is capped so ghost/idle spikes stay isolated.
        totals = self._tenant_demands(now)
        return sum(min(v, cap_per_tenant) for v in totals.values())

    @property
    def C(self) -> float:
        return self._cap

    @property
    def S_t(self) -> float:
        now = self._now()
        live = self._live_sessions()
        tenants = {s.tenant_id for s in live}
        per_tenant_cap = self._cap * (self.cfg.solo_kv_share if len(tenants) <= 1 else self.cfg.tenant_kv_share)
        return self._global_capped_demand(now, per_tenant_cap)

    def _try_reclaim_idle_slot(self, requester_tenant: str, now: float) -> bool:
        """Reclaim one oldest idle session reservation from a tenant holding above fair share."""
        counts = self._tenant_counts()
        fair = max(1, int(math.floor(self.cfg.n_cap * self.cfg.tenant_session_share)))
        candidates = [
            s
            for s in self._live_sessions()
            if s.tenant_id != requester_tenant
            and not s.active_request
            and counts.get(s.tenant_id, 0) > fair
        ]
        if not candidates:
            return False
        # Pick the candidate from the largest over-quota tenant with the longest idle duration.
        candidates.sort(key=lambda s: (-counts[s.tenant_id], s.last_turn_end_s))
        victim_slot = candidates[0]
        victim_slot.reclaimed = True
        victim_slot.reclaim_reason = "reclaimed_idle_quota"
        self._dec_active(victim_slot.role)
        self.n_idle_reclaimed += 1
        self.events.append({
            "t_s": now,
            "event": "reclaim_idle_slot",
            "session_id": victim_slot.session_id,
            "tenant_id": victim_slot.tenant_id,
        })
        if victim_slot.on_reclaim is not None:
            victim_slot.on_reclaim(victim_slot.reclaim_reason)
        return True

    def _new_session_demand(self, prompt_tokens_est: int) -> float:
        d0 = float(self.cfg.delta_bins_tokens[0])
        if float(prompt_tokens_est) / max(1.0, d0) < self.cfg.tiny_prompt_ratio_threshold:
            delta = min(d0, max(256.0, 2.0 * float(max(prompt_tokens_est, 64))))
        else:
            delta = d0
        return float(prompt_tokens_est) + delta

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        now = self._now()
        live = self._live_sessions()
        counts = self._tenant_counts()
        demands = self._tenant_demands(now)
        live_tenants = set(counts.keys()) | {tenant_id}

        # Always reclaim idle reservations older than sleep_reclaim_idle_s when at cap.
        total_slots = len(live)
        slot_cap = self._fair_slot_cap(tenant_id, live_tenants)
        if total_slots >= self.cfg.n_cap:
            reclaimed = self._try_reclaim_idle_slot(tenant_id, now)
            if reclaimed:
                live = self._live_sessions()
                counts = self._tenant_counts()
                demands = self._tenant_demands(now)
                total_slots = len(live)
            else:
                return False, 0.0, "rejected_global_cap"

        if counts.get(tenant_id, 0) >= slot_cap:
            # If the requester is a multi-tenant contender hitting its fair slot cap, reject.
            return False, 0.0, "rejected_tenant_slot_quota"

        kv_cap = self._fair_kv_cap(tenant_id, live_tenants)
        v_new = self._new_session_demand(prompt_tokens_est)
        t_demand = demands.get(tenant_id, 0.0)
        if t_demand + v_new > kv_cap:
            return False, 0.0, "rejected_tenant_kv_quota"

        # Compute global effective demand with other tenants clamped to their fair share
        other_cap = self._cap * self.cfg.tenant_kv_share
        global_s = sum(
            min(val, other_cap) if tid != tenant_id else val
            for tid, val in demands.items()
        )
        if global_s + v_new > self._cap:
            return False, 0.0, "rejected_global_kv_cap"

        self._sessions[session_id] = TrackedSession(
            session_id=session_id,
            tenant_id=tenant_id,
            role=role,
            admitted_at_s=now,
            last_turn_end_s=now,
            active_request=True,
            last_tokens=int(prompt_tokens_est),
            reserved_tokens=int(prompt_tokens_est),
            first_prompt_tokens=int(prompt_tokens_est),
            on_reclaim=on_reclaim,
        )
        self._inc_active(role)
        return True, 0.0, "ok"

    def on_turn_start(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        turn_idx: int,
        prompt_tokens_est: int,
        *,
        is_follow_up: bool,
    ) -> Tuple[bool, str]:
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

            # Re-verify tenant & global KV budget for incremental growth.
            if growth > 0:
                demands = self._tenant_demands(now)
                live_tenants = set(demands.keys()) | {tenant_id}
                kv_cap = self._fair_kv_cap(tenant_id, live_tenants)
                if demands.get(tenant_id, 0.0) + float(growth) > kv_cap:
                    self.n_followup_rejected += 1
                    return False, "rejected_tenant_kv_growth_quota"
                other_cap = self._cap * self.cfg.tenant_kv_share
                global_s = sum(
                    min(val, other_cap) if tid != tenant_id else val
                    for tid, val in demands.items()
                )
                if global_s + float(growth) > self._cap:
                    self.n_followup_rejected += 1
                    return False, "rejected_global_kv_growth_cap"

        sess.active_request = True
        sess.last_tokens = max(sess.last_tokens, int(prompt_tokens_est))
        sess.reserved_tokens = max(sess.reserved_tokens, int(prompt_tokens_est))
        return True, "ok"


class TenantQuotaRampMeterV2(TenantQuotaRampMeter):
    """Role-blind, work-conserving defense backed by standalone ``WorkConservingGate``.

    Reuses :class:`stampededos.middleware.work_conserving_gate.WorkConservingGate`
    so the benchmarked controller and the standalone open-source middleware are
    guaranteed to be identical in behavior. Only tracks ``role`` externally for
    telemetry gauges (``_active_by_role``); admission and eviction never inspect it.
    """

    name = "tenant_quota_rampmeter_v2"

    def __init__(
        self,
        cfg: Optional[TenantQuotaConfig] = None,
        *,
        now_fn: Optional[Callable[[], float]] = None,
    ):
        BaseDefense.__init__(self, now_fn=now_fn)
        self.cfg = cfg or TenantQuotaConfig()
        self._cap = float(self.cfg.kv_tokens) * float(self.cfg.safety_factor)
        self._session_roles: Dict[str, str] = {}
        gate_cfg = GateConfig(
            kv_tokens=self.cfg.kv_tokens,
            safety_factor=self.cfg.safety_factor,
            n_cap=self.cfg.n_cap,
            tenant_kv_share=self.cfg.tenant_kv_share,
            solo_kv_share=self.cfg.solo_kv_share,
            tenant_session_share=self.cfg.tenant_session_share,
            max_step_growth_tokens=self.cfg.max_step_growth_tokens,
            idle_decay_tau_s=self.cfg.idle_decay_tau_s,
            tiny_prompt_ratio_threshold=self.cfg.tiny_prompt_ratio_threshold,
            tiny_prompt_decay_tau_s=self.cfg.tiny_prompt_decay_tau_s,
            sleep_reclaim_idle_s=self.cfg.sleep_reclaim_idle_s,
            delta_bins_turns=self.cfg.delta_bins_turns,
            delta_bins_tokens=self.cfg.delta_bins_tokens,
            idle_bins_s=self.cfg.idle_bins_s,
            idle_return_probs=self.cfg.idle_return_probs,
        )
        self._gate = WorkConservingGate(
            gate_cfg,
            now_fn=self._now,
            on_evict=self._handle_evict,
        )
        # Share live state and event log directly so callers inspecting `_sessions` / `events` stay synced.
        self._sessions = self._gate._sessions  # type: ignore[assignment]
        self.events = self._gate.events

    def _handle_evict(self, sess: SessionState) -> None:
        role = self._session_roles.pop(sess.session_id, None)
        if role is not None:
            self._dec_active(role)

    @property
    def n_followup_rejected(self) -> int:
        return self._gate.n_followup_rejected

    @property
    def n_idle_reclaimed(self) -> int:
        return self._gate.n_idle_reclaimed

    @property
    def C(self) -> float:
        return self._gate.C

    @property
    def S_t(self) -> float:
        return self._gate.S_t

    async def acquire(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        prompt_tokens_est: int,
        *,
        on_reclaim: Optional[Callable[[str], None]] = None,
    ) -> Tuple[bool, float, str]:
        ok, wait_s, reason = await self._gate.acquire(
            session_id,
            tenant_id,
            prompt_tokens_est,
            on_reclaim=on_reclaim,
        )
        if ok:
            self._session_roles[session_id] = role
            self._inc_active(role)
        return ok, wait_s, reason

    def on_turn_start(
        self,
        session_id: str,
        tenant_id: str,
        role: str,
        turn_idx: int,
        prompt_tokens_est: int,
        *,
        is_follow_up: bool,
    ) -> Tuple[bool, str]:
        del role
        return self._gate.on_turn_start(
            session_id,
            tenant_id,
            turn_idx,
            prompt_tokens_est,
            is_follow_up=is_follow_up,
        )

    def on_turn_end(
        self,
        session_id: str,
        prompt_tokens_actual: int,
        output_tokens_actual: int,
    ) -> None:
        self._gate.on_turn_end(session_id, prompt_tokens_actual, output_tokens_actual)

    def release(self, session_id: str) -> None:
        sess = self._gate._sessions.get(session_id)
        was_live = sess is not None and not sess.reclaimed
        self._gate.release(session_id)
        role = self._session_roles.pop(session_id, None)
        if was_live and role is not None:
            self._dec_active(role)


def _build_rampmeter_config(kv_tokens: int, dcfg: Dict[str, Any]) -> RampMeterConfig:
    rc = dcfg.get("rampmeter", {})
    return RampMeterConfig(
        kv_tokens=kv_tokens,
        safety_factor=float(rc.get("safety_factor", 0.90)),
        delta_bins_turns=tuple(int(x) for x in rc.get("delta_bins_turns", (2, 5, 10, 15))),
        delta_bins_tokens=tuple(int(x) for x in rc.get("delta_bins_tokens", (2600, 3250, 4200, 5200, 6500))),
        idle_bins_s=tuple(float(x) for x in rc.get("idle_bins_s", (10.0, 30.0, 60.0, 120.0, 300.0))),
        idle_return_probs=tuple(float(x) for x in rc.get("idle_return_probs", (0.97, 0.85, 0.65, 0.40, 0.18, 0.05))),
    )


def _build_tenant_quota_config(kv_tokens: int, n_cap: int, dcfg: Dict[str, Any]) -> TenantQuotaConfig:
    rc = dcfg.get("rampmeter", {})
    tc = dcfg.get("tenant_quota", {})
    return TenantQuotaConfig(
        kv_tokens=kv_tokens,
        safety_factor=float(rc.get("safety_factor", 0.90)),
        n_cap=n_cap,
        tenant_kv_share=float(tc.get("tenant_kv_share", 0.45)),
        solo_kv_share=float(tc.get("solo_kv_share", 0.92)),
        tenant_session_share=float(tc.get("tenant_session_share", 0.40)),
        max_step_growth_tokens=int(tc.get("max_step_growth_tokens", 1500)),
        idle_decay_tau_s=float(tc.get("idle_decay_tau_s", 6.0)),
        tiny_prompt_ratio_threshold=float(tc.get("tiny_prompt_ratio_threshold", 0.25)),
        tiny_prompt_decay_tau_s=float(tc.get("tiny_prompt_decay_tau_s", 1.5)),
        sleep_reclaim_idle_s=float(tc.get("sleep_reclaim_idle_s", 8.0)),
        delta_bins_turns=tuple(int(x) for x in rc.get("delta_bins_turns", (2, 5, 10, 15))),
        delta_bins_tokens=tuple(int(x) for x in rc.get("delta_bins_tokens", (2600, 3250, 4200, 5200, 6500))),
        idle_bins_s=tuple(float(x) for x in rc.get("idle_bins_s", (10.0, 30.0, 60.0, 120.0, 300.0))),
        idle_return_probs=tuple(float(x) for x in rc.get("idle_return_probs", (0.97, 0.85, 0.65, 0.40, 0.18, 0.05))),
    )


def build_defense(
    name: str,
    *,
    kv_tokens: int,
    n_cap: int = 16,
    cap_policy: str = "wait",
    admission_timeout_s: Optional[float] = None,
    defense_cfg: Optional[Dict[str, Any]] = None,
    now_fn: Optional[Callable[[], float]] = None,
) -> BaseDefense:
    """Factory creating one of the supported admission controllers."""
    dcfg = defense_cfg or {}
    if name == "none":
        return NoControlGate(now_fn=now_fn)
    if name == "session_cap":
        timeout_s = 5.0 if admission_timeout_s is None else admission_timeout_s
        return SessionCapGate(
            n_cap=n_cap,
            cap_policy=cap_policy,
            admission_timeout_s=timeout_s,
            now_fn=now_fn,
        )
    if name == "rampmeter":
        return RampMeterProxy(_build_rampmeter_config(kv_tokens, dcfg), now_fn=now_fn)
    if name == "rampmeter_delay_queue":
        rc = dcfg.get("rampmeter", {})
        timeout_s = 60.0 if admission_timeout_s is None else admission_timeout_s
        poll_s = float(rc.get("delay_queue_poll_interval_s", 0.2))
        return RampMeterDelayQueue(
            _build_rampmeter_config(kv_tokens, dcfg),
            admission_timeout_s=timeout_s,
            poll_interval_s=poll_s,
            now_fn=now_fn,
        )
    if name == "tenant_quota_rampmeter":
        return TenantQuotaRampMeter(_build_tenant_quota_config(kv_tokens, n_cap, dcfg), now_fn=now_fn)
    if name == "tenant_quota_rampmeter_v2":
        return TenantQuotaRampMeterV2(_build_tenant_quota_config(kv_tokens, n_cap, dcfg), now_fn=now_fn)
    raise ValueError(f"Unknown defense {name!r}; expected one of {DEFENSE_NAMES}")
