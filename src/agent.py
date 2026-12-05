import math

from src.sim import Quote


PULLED = Quote(1, 2, 0, 0)


def sane(s):
    return math.isfinite(s.mid) and s.mid > 0 and math.isfinite(s.flow)


def limit(q, inventory, max_inv):
    """Last line of defence: no fill can push |inventory| past max_inv, quotes never cross."""
    bid = max(1, q.bid)
    return Quote(
        bid,
        max(bid + 1, q.ask),
        max(0, min(q.bid_size, max_inv - inventory)),
        max(0, min(q.ask_size, max_inv + inventory)),
    )


class Baseline:
    def __init__(self, half=2, size=5, max_inv=50):
        self.half, self.size, self.max_inv = half, size, max_inv

    def quote(self, s):
        if not sane(s):
            return PULLED
        q = Quote(math.floor(s.mid - self.half), math.ceil(s.mid + self.half), self.size, self.size)
        return limit(q, s.inventory, self.max_inv)

    def on_fill(self, t, side, price, qty):
        pass


class MarketMaker:
    def __init__(
        self,
        gamma=0.01,         # risk aversion
        kappa=0.5,          # order arrival decay in the A-S spread
        tau=20,             # rolling risk horizon, ticks
        size=5,
        max_inv=50,
        max_drawdown=5_000,
        alpha=0.02,         # EWMA weight
        flow_skew=1.0,
        jump_k=4.0,
        cooldown=5,
    ):
        self.gamma, self.kappa, self.tau = gamma, kappa, tau
        self.size, self.max_inv, self.max_drawdown = size, max_inv, max_drawdown
        self.a, self.flow_skew = alpha, flow_skew
        self.jump_k, self.cooldown = jump_k, cooldown

        self.var = 1.0
        self.flow = 0.0
        self.volume = 1.0
        self.mid = None
        self.paused = 0
        self.peak = 0.0
        self.killed_at = None

    def on_fill(self, t, side, price, qty):
        pass

    def _observe(self, s):
        jumped = False
        if self.mid is not None:
            move = s.mid - self.mid
            cap = self.jump_k ** 2 * self.var
            jumped = move * move > cap and abs(move) > 2
            # clip so one jump doesn't blow up the vol estimate for hundreds of ticks
            self.var += self.a * (min(move * move, cap) - self.var)
        self.mid = s.mid

        self.flow += self.a * (s.flow - self.flow)
        self.volume += self.a * (abs(s.flow) - self.volume)
        return jumped

    def quote(self, s):
        # a bad tick from the feed must not crash us or poison the estimators
        if not sane(s):
            return PULLED
        jumped = self._observe(s)

        equity = s.cash + s.inventory * s.mid
        self.peak = max(self.peak, equity)
        if self.killed_at is None and self.peak - equity > self.max_drawdown:
            self.killed_at = s.t
        if self.killed_at is not None:
            return self._flatten(s)

        if jumped:
            self.paused = self.cooldown
        if self.paused:
            self.paused -= 1
            return PULLED

        sigma2 = max(self.var, 0.01)
        imbalance = self.flow / max(self.volume, 1e-9)

        # informed traders show up as one-sided flow; leaning with it is what protects us from them
        risk = self.gamma * sigma2 * self.tau
        reservation = s.mid - s.inventory * risk + self.flow_skew * imbalance * math.sqrt(sigma2)
        half = max(1.0, 0.5 * risk + math.log(1 + self.gamma / self.kappa) / self.gamma)

        q = Quote(round(reservation - half), round(reservation + half), self.size, self.size)
        return limit(q, s.inventory, self.max_inv)

    def _flatten(self, s):
        """After the drawdown limit trips: only ever trade towards zero inventory."""
        bid, ask = math.ceil(s.mid), math.floor(s.mid)
        if s.inventory > 0:
            return Quote(ask - 1, ask, 0, s.inventory)
        if s.inventory < 0:
            return Quote(bid, bid + 1, -s.inventory, 0)
        return Quote(bid - 1, bid + 1, 0, 0)
