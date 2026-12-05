import dataclasses
import logging
import math
from typing import Any

from mm.agents.estimators import FlowImbalance, VolatilityEstimator
from mm.agents.risk import PULLED, KillSwitch, flatten, limit, sane
from mm.config import AgentConfig
from mm.types import Quote, State

log = logging.getLogger(__name__)


class MarketMaker:
    """Avellaneda-Stoikov quoting with an order-flow lean, a jump guard and a separate risk layer.

    reservation = mid - q * gamma * sigma^2 * tau + flow_skew * imbalance * sigma
    half_spread = max(1, gamma * sigma^2 * tau / 2 + ln(1 + gamma / kappa) / gamma)
    """

    def __init__(self, config: AgentConfig | None = None, **overrides: Any) -> None:
        self.config = dataclasses.replace(config or AgentConfig(), **overrides).validate()
        self.vol = VolatilityEstimator(self.config.alpha, self.config.jump_k)
        self.flow = FlowImbalance(self.config.alpha)
        self.kill = KillSwitch(self.config.max_drawdown)
        self.paused = 0

    @property
    def killed_at(self) -> int | None:
        return self.kill.tripped_at

    @property
    def max_inv(self) -> int:
        return self.config.max_inv

    def on_fill(self, t: int, side: int, price: int, qty: int) -> None:
        """Fills already show up in the next state's inventory and cash."""

    def quote(self, s: State) -> Quote:
        if not sane(s):
            return PULLED
        c = self.config
        jumped = self.vol.update(s.mid)
        self.flow.update(s.flow)

        was_tripped = self.kill.tripped_at is not None
        if self.kill.update(s.t, s.cash + s.inventory * s.mid):
            if not was_tripped:
                log.warning("drawdown limit hit at t=%d, flattening", s.t)
            return flatten(s)

        if jumped:
            self.paused = c.cooldown
        if self.paused:
            self.paused -= 1
            return PULLED

        sigma2 = self.vol.sigma2
        # informed traders show up as one-sided flow; leaning with it is what protects us from them
        risk = c.gamma * sigma2 * c.tau
        reservation = s.mid - s.inventory * risk + c.flow_skew * self.flow.imbalance * math.sqrt(sigma2)
        half = max(1.0, 0.5 * risk + math.log(1 + c.gamma / c.kappa) / c.gamma)

        q = Quote(round(reservation - half), round(reservation + half), c.size, c.size)
        return limit(q, s.inventory, c.max_inv)
