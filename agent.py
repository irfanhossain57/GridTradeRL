"""
agent.py
--------
Multi-Agent Twin-Delayed Deep Deterministic Policy Gradient (MA-TD3)
implementation for GridTradeRL.

Each prosumer owns its own actor (decentralized execution), but training
uses a centralized critic that takes the joint observation/action of all
agents as input.  This is the CTDE (Centralized Training, Decentralized
Execution) paradigm popularized by MADDPG and extended here with the
TD3 stabilizers (twin critics, delayed policy updates, target smoothing).

Implemented entirely in NumPy through networks.py.
"""

from __future__ import annotations
import numpy as np
from networks import MLP, Adam, soft_update


# --------------------------------------------------------------------------- #
#                          shared replay buffer                               #
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    def __init__(self, n_agents, obs_dim, act_dim, capacity=200_000, seed=0):
        self.n = n_agents
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, n_agents, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, n_agents), dtype=np.float32)
        self.nxt = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.size = 0
        self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, no, d):
        i = self.ptr
        self.obs[i] = o
        self.act[i] = a
        self.rew[i] = r
        self.nxt[i] = no
        self.done[i] = float(d)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch):
        idx = self.rng.integers(0, self.size, size=batch)
        return (self.obs[idx], self.act[idx], self.rew[idx],
                self.nxt[idx], self.done[idx])


# --------------------------------------------------------------------------- #
#                            single agent (TD3)                               #
# --------------------------------------------------------------------------- #
class TD3Agent:
    """
    Each agent has:
      - actor (decentralized): obs_local -> action_local
      - twin centralized critics: (joint_obs, joint_act) -> Q
      - target nets for all of the above
    """

    def __init__(self, agent_id, obs_dim, act_dim, n_agents,
                 hidden=(64, 64), actor_lr=3e-4, critic_lr=3e-4, seed=0):
        self.id = agent_id
        self.n = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        joint_in = n_agents * (obs_dim + act_dim)

        rng_seed = seed + agent_id * 100
        self.actor        = MLP([obs_dim, *hidden, act_dim], "tanh", seed=rng_seed)
        self.actor_target = MLP([obs_dim, *hidden, act_dim], "tanh", seed=rng_seed)
        self.actor_target.copy_from(self.actor)

        self.critic1        = MLP([joint_in, *hidden, 1], "linear", seed=rng_seed + 1)
        self.critic1_target = MLP([joint_in, *hidden, 1], "linear", seed=rng_seed + 1)
        self.critic1_target.copy_from(self.critic1)

        self.critic2        = MLP([joint_in, *hidden, 1], "linear", seed=rng_seed + 2)
        self.critic2_target = MLP([joint_in, *hidden, 1], "linear", seed=rng_seed + 2)
        self.critic2_target.copy_from(self.critic2)

        self.opt_actor   = Adam(*self.actor.params(),   lr=actor_lr)
        self.opt_critic1 = Adam(*self.critic1.params(), lr=critic_lr)
        self.opt_critic2 = Adam(*self.critic2.params(), lr=critic_lr)

    # ------------------------------------------------------------------ #
    def select_action(self, obs_local, noise_std=0.0):
        a = self.actor.forward(obs_local[None, :]).squeeze(0)
        if noise_std > 0:
            a = a + np.random.normal(0.0, noise_std, size=a.shape)
        return np.clip(a, -1.0, 1.0)


# --------------------------------------------------------------------------- #
#                       multi-agent training driver                           #
# --------------------------------------------------------------------------- #
class MATD3Trainer:
    def __init__(self, n_agents, obs_dim, act_dim,
                 gamma=0.95, tau=0.01, batch_size=128,
                 policy_delay=2, target_noise=0.2, target_clip=0.5,
                 hidden=(64, 64), seed=0):
        self.n = n_agents
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.bs = batch_size
        self.policy_delay = policy_delay
        self.target_noise = target_noise
        self.target_clip = target_clip
        self.update_step = 0

        self.agents = [TD3Agent(i, obs_dim, act_dim, n_agents,
                                hidden=hidden, seed=seed)
                       for i in range(n_agents)]
        self.buffer = ReplayBuffer(n_agents, obs_dim, act_dim, seed=seed)

    # ------------------------------------------------------------------ #
    def select_actions(self, obs, noise_std=0.0):
        return np.stack([self.agents[i].select_action(obs[i], noise_std)
                         for i in range(self.n)], axis=0)

    # ------------------------------------------------------------------ #
    def _joint(self, obs, act):
        # obs: (B,N,od), act: (B,N,ad) -> (B, N*(od+ad))
        B = obs.shape[0]
        return np.concatenate([obs.reshape(B, -1), act.reshape(B, -1)], axis=1)

    # ------------------------------------------------------------------ #
    def update(self):
        if self.buffer.size < self.bs * 5:
            return None
        self.update_step += 1
        obs, act, rew, nxt, done = self.buffer.sample(self.bs)
        B = obs.shape[0]

        # ---------- target actions with smoothing -------------------- #
        next_act = np.zeros_like(act)
        for j, ag in enumerate(self.agents):
            na = ag.actor_target.forward(nxt[:, j, :])
            noise = np.clip(np.random.normal(0, self.target_noise, na.shape),
                            -self.target_clip, self.target_clip)
            next_act[:, j, :] = np.clip(na + noise, -1.0, 1.0)
        joint_next = self._joint(nxt, next_act)
        joint_now  = self._joint(obs, act)

        losses = {"critic": 0.0, "actor": 0.0}

        # ---------- per-agent updates -------------------------------- #
        for i, ag in enumerate(self.agents):
            # Twin target Q
            q1_t = ag.critic1_target.forward(joint_next).squeeze(-1)
            q2_t = ag.critic2_target.forward(joint_next).squeeze(-1)
            q_t  = np.minimum(q1_t, q2_t)
            target = rew[:, i] + self.gamma * (1.0 - done) * q_t
            target = target[:, None]

            # ----- critic 1 ----- #
            q1 = ag.critic1.forward(joint_now, cache=True)
            d1 = (q1 - target) * 2.0 / B
            gW, gb, _ = ag.critic1.backward(d1)
            ag.opt_critic1.step(ag.critic1.W, ag.critic1.b, gW, gb)
            losses["critic"] += float(((q1 - target) ** 2).mean())

            # ----- critic 2 ----- #
            q2 = ag.critic2.forward(joint_now, cache=True)
            d2 = (q2 - target) * 2.0 / B
            gW, gb, _ = ag.critic2.backward(d2)
            ag.opt_critic2.step(ag.critic2.W, ag.critic2.b, gW, gb)

            # ----- delayed actor update --------------------------- #
            if self.update_step % self.policy_delay == 0:
                # build action where agent i uses *current* policy,
                # others use replay actions
                act_pi = act.copy()
                a_i = ag.actor.forward(obs[:, i, :], cache=True)
                act_pi[:, i, :] = a_i
                joint_pi = self._joint(obs, act_pi)
                _ = ag.critic1.forward(joint_pi, cache=True)
                # gradient of -Q wrt joint input (size B x joint_dim)
                dq = -np.ones((B, 1)) / B
                _, _, dx = ag.critic1.backward(dq)
                # extract gradient w.r.t. agent i's action
                start = self.n * self.obs_dim + i * self.act_dim
                d_a = dx[:, start:start + self.act_dim]
                # backprop through actor
                _ = ag.actor.forward(obs[:, i, :], cache=True)
                gW, gb, _ = ag.actor.backward(d_a)
                ag.opt_actor.step(ag.actor.W, ag.actor.b, gW, gb)
                losses["actor"] += float(np.mean(-ag.critic1.forward(joint_pi)))

                # ----- soft updates ------------------------------ #
                soft_update(ag.actor_target,   ag.actor,   self.tau)
                soft_update(ag.critic1_target, ag.critic1, self.tau)
                soft_update(ag.critic2_target, ag.critic2, self.tau)

        losses["critic"] /= self.n
        if self.update_step % self.policy_delay == 0:
            losses["actor"] /= self.n
        return losses
