"""
baselines.py
------------
Two non-learning baselines used for comparison.

NoTradeBaseline   : every prosumer settles only with the utility (no P2P).
GreedyBaseline    : simple rule-based heuristic that charges battery when
                    cheap, discharges when expensive, and always offers
                    surplus to the P2P market at the mid-price.
"""

import numpy as np
from environment import grid_prices


class NoTradeBaseline:
    """
    True grid-only baseline.
    Sellers ask at the grid ceiling (a_trade=+1 -> ask=buy_p),
    buyers bid at the grid floor (a_trade=+1 -> bid=sell_p).
    These never overlap, so 100% of energy is settled with the utility.
    """
    name = "No-Trade (utility only)"

    def __init__(self, n_agents, act_dim=2):
        self.n = n_agents
        self.act_dim = act_dim

    def select_actions(self, obs, noise_std=0.0):
        out = np.zeros((self.n, self.act_dim))
        out[:, 1] = 1.0   # most extreme price -> never matches
        return out


class GreedyBaseline:
    name = "Greedy heuristic"

    def __init__(self, n_agents, act_dim=2):
        self.n = n_agents
        self.act_dim = act_dim

    def select_actions(self, obs, noise_std=0.0):
        out = np.zeros((self.n, self.act_dim))
        for i in range(self.n):
            o = obs[i]
            # obs layout: h_sin, h_cos, pv, load, soc_frac, buy, sell, mean_imb
            pv, load, soc, buy, sell = o[2], o[3], o[4], o[5], o[6]
            # battery: charge if cheap & has room; discharge if expensive & has charge
            if buy < 0.18 and soc < 0.9:
                out[i, 0] = 0.6
            elif buy > 0.30 and soc > 0.2:
                out[i, 0] = -0.6
            else:
                out[i, 0] = 0.0
            # trade aggressiveness:
            #   - if surplus: low a_trade => willing to sell cheap (gets matched)
            #   - if deficit: low a_trade => willing to pay grid_buy (gets matched)
            net = pv - load
            if net > 0:
                out[i, 1] = -0.4      # somewhat willing seller
            elif net < 0:
                out[i, 1] = -0.4      # somewhat willing buyer
            else:
                out[i, 1] = 0.0
        return out
