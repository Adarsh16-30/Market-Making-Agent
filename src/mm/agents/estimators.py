class VolatilityEstimator:
    """EWMA of squared mid changes, with a jump flag."""

    def __init__(self, alpha: float, jump_k: float) -> None:
        self.alpha = alpha
        self.jump_k = jump_k
        self.var = 1.0
        self.last: float | None = None

    @property
    def sigma2(self) -> float:
        return max(self.var, 0.01)

    def update(self, mid: float) -> bool:
        jumped = False
        if self.last is not None:
            move = mid - self.last
            cap = self.jump_k**2 * self.var
            jumped = move * move > cap and abs(move) > 2
            # clip so one jump doesn't blow up the vol estimate for hundreds of ticks
            self.var += self.alpha * (min(move * move, cap) - self.var)
        self.last = mid
        return jumped


class FlowImbalance:
    """Net aggressor flow as a share of total flow, in [-1, 1]. Informed traders show up as one-sided flow."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.flow = 0.0
        self.volume = 1.0

    @property
    def imbalance(self) -> float:
        return self.flow / max(self.volume, 1e-9)

    def update(self, flow: float) -> None:
        self.flow += self.alpha * (flow - self.flow)
        self.volume += self.alpha * (abs(flow) - self.volume)
