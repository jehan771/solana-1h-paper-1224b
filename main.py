#!/usr/bin/env python3
"""Momentum/trend rotation bot for the bars-replay/v1 protocol.

Reads NDJSON on stdin: one hello, then batch messages, then done.
Writes one reply per batch (hello/done get no reply), echoing seq,
with orders that fill at the next bar's open.

Strategy: start with a diversified basket on the first batch (no
history yet), then rotate every few bars into the top-k symbols by a
risk-adjusted reversal score (multi-horizon returns and deviation
from the SMA, sign-flipped: buy the oversold names, trim the
overheated ones). Gross exposure follows how oversold the selected
names are: buy dips harder when the picks are deeply oversold, hold
more cash when everything is overheated. A hysteresis band keeps
turnover (and the fee+slippage+impact paid per order) low, and a
hard exit cuts a position that rolls over from its peak while its
score says overheated. Lookbacks adapt to however much history
exists, so the bot is active from the first bar of a short 72-bar
window. Deterministic, stdlib only.
"""
import json
import math
import sys

PARAMS = {
    "k": 5,                    # max symbols held after rotation
    # selection: reversal across horizons (negative weights buy the
    # oversold names, trim the overheated ones)
    "select_horizons": ((3, -0.30), (6, -0.30), (12, -0.25), (24, -0.15)),
    "select_dev_weight": -0.30,  # oversold-vs-SMA tilt
    # market trend score, kept for the exit/gross source options
    "trend_horizons": ((24, 0.60), (48, 0.40)),
    "trend_dev_weight": 0.30,
    "sma_len": 24,
    "vol_len": 24,
    "score_ema": 0.45,         # per-bar smoothing of scores
    "incumbent_bonus": 0.15,   # stickiness for held symbols
    "shrink_bars": 8.0,        # early-score shrinkage n/(n+this)
    "initial_gross": 0.80,     # first-batch basket exposure
    "gross_source": "select",  # gross from top-k selection strength
    "gross_floor": 0.15,
    "gross_cap": 0.95,
    "gross_mid": -0.30,        # strength where gross is half of cap
    "gross_steep": 0.50,
    "min_score": -1.50,        # drop overheated names from top-k
    "softmax_temp": 1.00,
    "inv_vol_power": 0.5,
    "max_weight": 0.24,        # buffer under the 25% cap
    "hysteresis": 0.04,        # min |target-current| as equity frac
    "rebalance_every": 8,      # bars between scheduled rotations
    "exit_dd": 0.05,           # hard exit: fall from position peak
    "exit_source": "select",
    "exit_score": -0.50,       # ... and score below this (overheated)
    "exit_cooldown": 8,        # bars barred from re-entry after exit
    "max_slippage_bps": 120,
}


def _stdev(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


class Bot:
    def __init__(self, params=None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.symbols = []          # symbol names, hello order
        self.price_scale = {}
        self.qty_scale = {}
        self.quote_scale = 6
        self.warmup_bars = 0
        self.closes = {}           # symbol -> [close prices, float]
        self.smooth = {}           # symbol -> EMA selection score
        self.trend_smooth = {}     # symbol -> EMA trend score
        self.peaks = {}            # symbol -> peak close while held
        self.cooldown = {}         # symbol -> bars remaining barred
        self.held = set()          # symbols with a material position
        self.prev_had_buys = False
        self.bar_count = 0

    # ---- protocol -------------------------------------------------
    def on_hello(self, msg):
        for s in msg.get("symbols", []):
            name = s["symbol"]
            self.symbols.append(name)
            self.price_scale[name] = int(s["price_scale"])
            self.qty_scale[name] = int(s["qty_scale"])
            self.closes[name] = []
        cap = msg.get("capital") or {}
        self.quote_scale = int(cap.get("quote_scale", 6))
        self.warmup_bars = int(msg.get("warmup_bars") or 0)

    def on_batch(self, msg):
        seq = msg.get("seq", 0)
        for bar in msg.get("bars", []):
            sym = bar["symbol"]
            if sym not in self.closes:
                self.symbols.append(sym)
                self.price_scale[sym] = 0
                self.qty_scale[sym] = 0
                self.closes[sym] = []
            scale = 10 ** self.price_scale[sym]
            self.closes[sym].append(int(bar["c"]) / scale)
        self.bar_count += 1
        # Smooth scores once per batch so hourly noise does not flip
        # the ranking (and churn orders) bar to bar. Early scores
        # from a handful of bars are shrunk toward zero.
        for sym in self.symbols:
            n = len(self.closes[sym])
            if n < 2:
                continue
            shrink = n / (n + self.p["shrink_bars"])
            a = self.p["score_ema"]
            for store, horizons, dev_w in (
                (self.smooth, self.p["select_horizons"], self.p["select_dev_weight"]),
                (self.trend_smooth, self.p["trend_horizons"], self.p["trend_dev_weight"]),
            ):
                raw, _ = self._score(sym, horizons, dev_w)
                raw *= shrink
                if sym in store:
                    store[sym] = (1.0 - a) * store[sym] + a * raw
                else:
                    store[sym] = raw
        orders = []
        if self.bar_count > self.warmup_bars:
            orders = self._decide(msg)
        return {"type": "reply", "seq": seq, "orders": orders}

    # ---- scoring --------------------------------------------------
    def _score(self, sym, horizons, dev_weight):
        """Risk-adjusted horizon blend; lookbacks shrink to fit history.

        Horizon weights may be negative (reversal legs); the blend is
        normalised by the sum of absolute weights.
        """
        c = self.closes[sym]
        n = len(c)
        if n < 2 or c[-1] <= 0:
            return 0.0, 0.01
        mom = 0.0
        wsum = 0.0
        for horizon, w in horizons:
            lb = min(horizon, n - 1)
            if lb < 1 or c[-1 - lb] <= 0:
                continue
            mom += w * (c[-1] / c[-1 - lb] - 1.0) / math.sqrt(lb)
            wsum += abs(w)
        if wsum > 0:
            mom /= wsum
        sma_n = min(self.p["sma_len"], n)
        sma = sum(c[-sma_n:]) / sma_n
        dev = c[-1] / sma - 1.0 if sma > 0 else 0.0
        raw = mom + dev_weight * dev
        rets = [math.log(c[i] / c[i - 1]) for i in range(max(1, n - self.p["vol_len"]), n)
                if c[i] > 0 and c[i - 1] > 0]
        vol = max(_stdev(rets), 0.003)
        return raw / vol, vol

    def _targets(self):
        """symbol -> target weight (fraction of equity)."""
        p = self.p
        n_hist = max((len(v) for v in self.closes.values()), default=0)
        if n_hist <= 2:
            # No usable history: diversified starter basket.
            w = p["initial_gross"] / max(len(self.symbols), 1)
            return {s: w for s in self.symbols}
        scored = []
        for sym in self.symbols:
            if self.cooldown.get(sym, 0) > 0:
                continue
            _, vol = self._score(sym, p["select_horizons"], p["select_dev_weight"])
            score = self.smooth.get(sym, 0.0)
            if sym in self.held:
                score += p["incumbent_bonus"]
            scored.append((score, vol, sym))
        scored.sort(key=lambda x: (-x[0], x[2]))
        top = [x for x in scored[: p["k"]] if x[0] > p["min_score"]]
        if not top:
            top = scored[:1]  # keep a toe in the least-bad name
        # Gross strength: by default how oversold the selected names
        # are (buy dips harder, hold cash when all is overheated);
        # optionally the broad market trend instead.
        if p["gross_source"] == "trend":
            trend_vals = [self.trend_smooth[s] for s in self.symbols if s in self.trend_smooth]
            strength = sum(trend_vals) / len(trend_vals) if trend_vals else 0.0
        else:
            strength = sum(x[0] for x in top) / len(top)
        gross = p["gross_cap"] / (1.0 + math.exp(-(strength - p["gross_mid"]) / p["gross_steep"]))
        gross = max(p["gross_floor"], min(p["gross_cap"], gross))
        raw = {}
        for score, vol, sym in top:
            raw[sym] = math.exp(score / p["softmax_temp"]) / (vol ** p["inv_vol_power"])
        return self._cap_weights(raw, gross)

    def _cap_weights(self, raw, gross):
        """Scale raw weights to gross, capping each at max_weight."""
        cap = self.p["max_weight"]
        weights = {s: 0.0 for s in raw}
        remaining = gross
        pool = dict(raw)
        while pool and remaining > 1e-12:
            total = sum(pool.values())
            if total <= 0:
                break
            capped = [s for s in pool if remaining * pool[s] / total > cap]
            if not capped:
                for s in pool:
                    weights[s] = remaining * pool[s] / total
                break
            for s in capped:
                weights[s] = cap
                remaining -= cap
                del pool[s]
        return weights

    # ---- orders ---------------------------------------------------
    def _decide(self, msg):
        p = self.p
        account = msg.get("account") or {}
        qscale = 10 ** self.quote_scale
        cash = int(account.get("cash_quote_units", "0")) / qscale
        equity = int(account.get("equity_quote_units", "0")) / qscale
        if equity <= 0:
            return []
        pos_qty = {}    # symbol -> qty units (int)
        pos_value = {}  # symbol -> USDC value at last close
        for pos in account.get("positions", []):
            sym = pos["symbol"]
            qty_units = int(pos["qty"])
            pos_qty[sym] = qty_units
            last = self.closes[sym][-1] if self.closes.get(sym) else 0.0
            pos_value[sym] = qty_units / (10 ** self.qty_scale.get(sym, 0)) * last
            if qty_units > 0 and last > 0:
                self.peaks[sym] = max(self.peaks.get(sym, last), last)
        for sym in list(self.peaks):
            if pos_qty.get(sym, 0) <= 0:
                del self.peaks[sym]
        for sym in list(self.cooldown):
            self.cooldown[sym] -= 1
            if self.cooldown[sym] <= 0:
                del self.cooldown[sym]

        # Hard exits: breakdown from the peak seen while holding.
        self.held = {s for s, v in pos_value.items() if v > 0.005 * equity}
        forced_exit = set()
        for sym, peak in self.peaks.items():
            last = self.closes[sym][-1] if self.closes.get(sym) else 0.0
            if peak > 0 and last < peak * (1.0 - p["exit_dd"]):
                store = self.trend_smooth if p["exit_source"] == "trend" else self.smooth
                if store.get(sym, 0.0) < p["exit_score"]:
                    forced_exit.add(sym)

        scheduled = (self.bar_count - 1) % p["rebalance_every"] == 0
        targets = self._targets()
        for sym in forced_exit:
            targets[sym] = 0.0
            self.cooldown[sym] = p["exit_cooldown"]

        # Off-schedule, only act on forced exits, or (buy-only) chase
        # a buy from the previous reply that may have been rejected
        # for cash while its funding sell filled. Never let idle
        # cash alone trigger a full off-schedule rebalance: targets
        # drift every bar and that churns orders.
        deploy = self.prev_had_buys and cash > 0.10 * equity and any(
            targets.get(s, 0.0) * equity - pos_value.get(s, 0.0) > p["hysteresis"] * equity
            for s in targets
        )
        if not scheduled and not forced_exit and not deploy:
            self.prev_had_buys = False
            return []
        buy_only = deploy and not scheduled and not forced_exit

        seq = msg.get("seq", 0)
        sells, buys = [], []
        sell_proceeds = 0.0
        for sym in sorted(set(list(targets) + list(pos_value))):
            if buy_only:
                break
            cur = pos_value.get(sym, 0.0)
            tgt = targets.get(sym, 0.0) * equity
            diff = tgt - cur
            if diff < 0 and cur > 0:
                if sym not in forced_exit and -diff < p["hysteresis"] * equity and tgt > 0:
                    continue
                sell_value = min(cur, -diff) if tgt > 0 else cur
                frac = sell_value / cur
                qty_units = pos_qty[sym] if frac >= 0.999 else int(pos_qty[sym] * frac)
                if qty_units <= 0:
                    continue
                sells.append({
                    "side": "sell",
                    "client_id": "o%s-s-%s" % (seq, sym),
                    "symbol": sym,
                    "qty": str(qty_units),
                    "max_slippage_bps": p["max_slippage_bps"],
                })
                sell_proceeds += sell_value * 0.98
        budget = cash + sell_proceeds
        for sym in sorted(targets, key=lambda s: -targets[s]):
            cur = pos_value.get(sym, 0.0)
            tgt = min(targets[sym], p["max_weight"]) * equity
            diff = tgt - cur
            if diff < p["hysteresis"] * equity and cur > 0:
                continue
            if diff < 25.0:  # dust: not worth fee+impact
                continue
            notional = min(diff, budget * 0.995)
            if notional < 25.0:
                continue
            budget -= notional
            buys.append({
                "side": "buy",
                "client_id": "o%s-b-%s" % (seq, sym),
                "symbol": sym,
                "notional_quote_units": str(int(notional * qscale)),
                "max_slippage_bps": p["max_slippage_bps"],
            })
        orders = (sells + buys)[:16]
        self.prev_had_buys = any(o["side"] == "buy" for o in orders)
        return orders


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot.on_hello(msg)
        elif kind == "batch":
            reply = bot.on_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
