"""
environment.py
--------------
Smart-grid prosumer environment for GridTradeRL.

Each time-step is one hour. At every step every prosumer observes:
    [ hour-of-day (sin,cos), pv_generation, base_load, soc,
      grid_buy_price, grid_sell_price, mean_neighbor_imbalance ]

and chooses a 2-D continuous action:
    a[0] in [-1,1]  -> battery charge (+) / discharge (-) fraction
    a[1] in [-1,1]  -> trading bid; <0 means willing to BUY,
                      >0 means willing to SELL.
                      |a[1]| sets the energy quantity offered/requested.

The double-auction market clearing engine matches buyers and sellers
each hour. Unmatched energy is settled with the utility at the (worse)
grid prices, so trading with neighbors is always preferred when feasible.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


# --------------------------------------------------------------------------- #
#                          prosumer configuration                             #
# --------------------------------------------------------------------------- #
@dataclass
class ProsumerConfig:
    pid: int
    pv_capacity: float          # kWp installed solar
    load_scale: float           # baseline daily load multiplier
    battery_capacity: float     # kWh
    battery_power: float        # max charge/discharge power in kW
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    initial_soc: float = 0.5    # fraction of capacity


# --------------------------------------------------------------------------- #
#                          generation / load profile                          #
# --------------------------------------------------------------------------- #
def solar_profile(hour: float, day_of_year: int, capacity: float, rng):
    """Smooth bell-shaped PV output with cloud noise. Returns kWh for the hour."""
    # daylight model: peak at noon, zero outside 6:00–18:00
    if hour < 6 or hour > 18:
        return 0.0
    x = (hour - 12.0) / 6.0
    bell = max(0.0, 1.0 - x * x)
    # seasonal modulation (peak around day 172, summer solstice)
    seasonal = 0.7 + 0.3 * np.cos(2 * np.pi * (day_of_year - 172) / 365.0)
    cloud = 1.0 - 0.35 * rng.random()           # random cloud attenuation
    return capacity * bell * seasonal * cloud


def load_profile(hour: float, scale: float, rng):
    """Two-peak residential load (morning + evening) with stochastic jitter."""
    morning = np.exp(-((hour - 7.5) ** 2) / 2.5)
    evening = np.exp(-((hour - 19.0) ** 2) / 4.0)
    base = 0.25 + 0.9 * morning + 1.3 * evening
    jitter = rng.normal(0.0, 0.08)
    return max(0.05, scale * (base + jitter))


def grid_prices(hour: float):
    """Time-of-use tariff (USD/kWh).  Buy from grid is always > sell to grid."""
    if 17 <= hour <= 21:        # peak
        buy = 0.34
    elif 9 <= hour <= 16:       # mid
        buy = 0.22
    else:                       # off-peak
        buy = 0.14
    sell = max(0.05, buy - 0.18)   # feed-in tariff
    return buy, sell


# --------------------------------------------------------------------------- #
#                          double-auction clearing                            #
# --------------------------------------------------------------------------- #
def clear_market(buyers, sellers, grid_buy, grid_sell):
    """
    buyers/sellers: list of dicts {pid, qty, price}
        - buyer  price = max price they'd pay (we assume reservation = grid_buy)
        - seller price = min price they'd accept (reservation = grid_sell)
    The mid-market mechanism: sort buyers desc, sellers asc, match while
    buyer_price >= seller_price.  Trade at the average of the two bids.
    Returns trades and unmatched residuals.
    """
    buyers = sorted(buyers, key=lambda b: -b["price"])
    sellers = sorted(sellers, key=lambda s: s["price"])
    trades = []
    bi, si = 0, 0
    while bi < len(buyers) and si < len(sellers):
        b, s = buyers[bi], sellers[si]
        if b["price"] < s["price"] or b["qty"] <= 1e-6 or s["qty"] <= 1e-6:
            # advance whichever side has nothing left
            if b["qty"] <= 1e-6:
                bi += 1
                continue
            if s["qty"] <= 1e-6:
                si += 1
                continue
            break
        q = min(b["qty"], s["qty"])
        price = 0.5 * (b["price"] + s["price"])
        trades.append({"buyer": b["pid"], "seller": s["pid"], "qty": q, "price": price})
        b["qty"] -= q
        s["qty"] -= q
        if b["qty"] <= 1e-6:
            bi += 1
        if s["qty"] <= 1e-6:
            si += 1
    # residuals settled with utility
    residuals = {"buy": [], "sell": []}
    for b in buyers:
        if b["qty"] > 1e-6:
            residuals["buy"].append({"pid": b["pid"], "qty": b["qty"], "price": grid_buy})
    for s in sellers:
        if s["qty"] > 1e-6:
            residuals["sell"].append({"pid": s["pid"], "qty": s["qty"], "price": grid_sell})
    return trades, residuals


# --------------------------------------------------------------------------- #
#                              environment                                    #
# --------------------------------------------------------------------------- #
class GridEnv:
    OBS_DIM = 8
    ACT_DIM = 2

    def __init__(self, configs: List[ProsumerConfig], episode_hours=24, seed=0):
        self.configs = configs
        self.N = len(configs)
        self.episode_hours = episode_hours
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self, day_of_year: int | None = None):
        self.t = 0
        self.day = day_of_year if day_of_year is not None else int(self.rng.integers(0, 365))
        self.soc = np.array([c.initial_soc * c.battery_capacity for c in self.configs])
        self.last_imbalance = np.zeros(self.N)
        return self._observe()

    # ------------------------------------------------------------------ #
    def _observe(self):
        hour = self.t % 24
        h_sin = np.sin(2 * np.pi * hour / 24.0)
        h_cos = np.cos(2 * np.pi * hour / 24.0)
        buy_p, sell_p = grid_prices(hour)

        obs = np.zeros((self.N, self.OBS_DIM))
        # we precompute pv & load so the policy can observe them
        pv = np.array([solar_profile(hour, self.day, c.pv_capacity, self.rng)
                       for c in self.configs])
        load = np.array([load_profile(hour, c.load_scale, self.rng)
                         for c in self.configs])
        self._cur_pv = pv
        self._cur_load = load

        mean_imb = self.last_imbalance.mean()
        for i, c in enumerate(self.configs):
            soc_frac = self.soc[i] / c.battery_capacity if c.battery_capacity > 0 else 0.0
            obs[i] = [h_sin, h_cos, pv[i], load[i],
                      soc_frac, buy_p, sell_p, mean_imb]
        return obs

    # ------------------------------------------------------------------ #
    def step(self, actions: np.ndarray):
        """
        actions: shape (N, 2) in [-1,1]
        Returns: next_obs, rewards, done, info
        """
        hour = self.t % 24
        buy_p, sell_p = grid_prices(hour)
        pv, load = self._cur_pv, self._cur_load

        # ----- 1. battery dispatch ---------------------------------- #
        # action[0] in [-1,1]  -- positive=charge, negative=discharge
        a_batt = np.clip(actions[:, 0], -1.0, 1.0)
        a_trade = np.clip(actions[:, 1], -1.0, 1.0)

        battery_flow = np.zeros(self.N)        # +ve = drawn from prosumer node into battery
        for i, c in enumerate(self.configs):
            if c.battery_capacity <= 0:
                continue
            req = a_batt[i] * c.battery_power
            if req >= 0:
                # charge: cannot exceed remaining capacity / power
                room = (c.battery_capacity - self.soc[i]) / c.eta_charge
                req = min(req, room, c.battery_power)
                self.soc[i] += req * c.eta_charge
                battery_flow[i] = req
            else:
                # discharge: cannot exceed available SOC
                avail = self.soc[i] * c.eta_discharge
                req = max(req, -avail, -c.battery_power)
                self.soc[i] += req / c.eta_discharge
                battery_flow[i] = req
            self.soc[i] = np.clip(self.soc[i], 0.0, c.battery_capacity)

        # ----- 2. compute net energy after own consumption + battery -- #
        # net_energy > 0  --> surplus, can sell
        # net_energy < 0  --> deficit, must buy
        net = pv - load - battery_flow
        self.last_imbalance = net.copy()

        # ----- 3. build market-side bids from a_trade & net ---------- #
        # Every imbalance is fully exposed to the auction; a_trade controls
        # price flexibility:
        #   - sellers: ask = sell_p + (1+a_trade)/2 * (buy_p - sell_p)
        #     a_trade=-1  -> ask=sell_p (very willing to trade, undercuts grid floor)
        #     a_trade=+1  -> ask=buy_p (greedy: only trades if buyer matches grid ceiling)
        #   - buyers: bid = buy_p - (1+a_trade)/2 * (buy_p - sell_p)
        #     a_trade=-1  -> bid=buy_p (very willing to pay grid price)
        #     a_trade=+1  -> bid=sell_p (only trades if seller accepts grid floor)
        buyers, sellers = [], []
        for i in range(self.N):
            spread = buy_p - sell_p
            if net[i] > 1e-4:              # has surplus -> seller
                ask = sell_p + 0.5 * (1 + a_trade[i]) * spread
                ask = float(np.clip(ask, sell_p, buy_p))
                sellers.append({"pid": i, "qty": float(net[i]), "price": ask})
            elif net[i] < -1e-4:           # deficit -> buyer
                bid = buy_p - 0.5 * (1 + a_trade[i]) * spread
                bid = float(np.clip(bid, sell_p, buy_p))
                buyers.append({"pid": i, "qty": float(-net[i]), "price": bid})

        trades, residuals = clear_market(buyers, sellers, buy_p, sell_p)

        # ----- 4. cash-flow accounting ------------------------------- #
        cash = np.zeros(self.N)             # +ve = revenue
        p2p_qty = np.zeros(self.N)
        grid_qty = np.zeros(self.N)
        for tr in trades:
            cash[tr["seller"]] += tr["qty"] * tr["price"]
            cash[tr["buyer"]]  -= tr["qty"] * tr["price"]
            p2p_qty[tr["seller"]] += tr["qty"]
            p2p_qty[tr["buyer"]]  += tr["qty"]
        # residuals (unmatched portions) settle with the utility.
        for r in residuals["buy"]:
            cash[r["pid"]] -= r["qty"] * r["price"]
            grid_qty[r["pid"]] += r["qty"]
        for r in residuals["sell"]:
            cash[r["pid"]] += r["qty"] * r["price"]
            grid_qty[r["pid"]] += r["qty"]

        # ----- 5. reward shaping ------------------------------------- #
        # base reward = profit
        rewards = cash.copy()
        # community welfare: incentivize p2p activity
        rewards += 0.06 * p2p_qty
        # battery health: mild penalty for SOC at extremes
        for i, c in enumerate(self.configs):
            if c.battery_capacity > 0:
                soc_frac = self.soc[i] / c.battery_capacity
                if soc_frac < 0.05 or soc_frac > 0.98:
                    rewards[i] -= 0.02

        # ----- 6. advance time --------------------------------------- #
        self.t += 1
        done = self.t >= self.episode_hours

        info = {
            "trades": trades,
            "residuals": residuals,
            "p2p_qty": p2p_qty,
            "grid_qty": grid_qty,
            "net": net,
            "pv": pv.copy(),
            "load": load.copy(),
            "soc": self.soc.copy(),
            "battery_flow": battery_flow,
            "buy_price": buy_p,
            "sell_price": sell_p,
            "hour": hour,
            "cash": cash,
        }
        return self._observe(), rewards, done, info
