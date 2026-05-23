"""
networks.py
-----------
Lightweight neural network module implemented from scratch with NumPy.
Provides the actor-critic backbones used by every prosumer agent.

We implement:
  * MLP   : feed-forward net with He init, ReLU hidden, configurable head
  * Adam  : Adam optimizer for parameter updates
  * soft_update : Polyak averaging for target networks (used by the critic)

This avoids any heavyweight deep-learning dependency while still being
mathematically equivalent to a standard PyTorch implementation.
"""

import numpy as np


# --------------------------------------------------------------------------- #
#                              activations                                    #
# --------------------------------------------------------------------------- #
def relu(x):
    return np.maximum(0.0, x)


def relu_grad(x):
    return (x > 0.0).astype(x.dtype)


def tanh(x):
    return np.tanh(x)


def tanh_grad(y):
    # gradient w.r.t. pre-activation, given the post-activation y = tanh(x)
    return 1.0 - y * y


# --------------------------------------------------------------------------- #
#                                MLP                                          #
# --------------------------------------------------------------------------- #
class MLP:
    """
    Multi-layer perceptron with ReLU hidden layers.
    The output activation is configurable: 'linear' for value heads,
    'tanh' for bounded continuous actions.
    """

    def __init__(self, sizes, output_activation="linear", seed=None):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.output_activation = output_activation
        self.W, self.b = [], []
        # He initialization for ReLU stacks
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.W.append(rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in))
            self.b.append(np.zeros(fan_out))

    # ------------------------------------------------------------------ #
    def forward(self, x, cache=False):
        """
        x : (batch, in_dim)
        Returns the output. If cache=True, stashes activations for backprop.
        """
        a = x
        acts, pre = [a], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            pre.append(z)
            if i < len(self.W) - 1:
                a = relu(z)
            else:
                a = tanh(z) if self.output_activation == "tanh" else z
            acts.append(a)
        if cache:
            self._cache = (acts, pre)
        return a

    # ------------------------------------------------------------------ #
    def backward(self, dout):
        """
        Backprop given gradient w.r.t. the network output.
        Must be called after forward(..., cache=True).
        Returns gradients for every (W,b) and gradient w.r.t. the input.
        """
        acts, pre = self._cache
        grads_W, grads_b = [None] * len(self.W), [None] * len(self.b)

        # output activation gradient
        if self.output_activation == "tanh":
            dz = dout * tanh_grad(acts[-1])
        else:
            dz = dout

        for i in range(len(self.W) - 1, -1, -1):
            a_prev = acts[i]
            grads_W[i] = a_prev.T @ dz / a_prev.shape[0]
            grads_b[i] = dz.mean(axis=0)
            if i > 0:
                da_prev = dz @ self.W[i].T
                dz = da_prev * relu_grad(pre[i - 1])
        dx = dz @ self.W[0].T
        return grads_W, grads_b, dx

    # ------------------------------------------------------------------ #
    def params(self):
        return self.W, self.b

    def copy_from(self, other):
        for i in range(len(self.W)):
            self.W[i] = other.W[i].copy()
            self.b[i] = other.b[i].copy()


# --------------------------------------------------------------------------- #
#                            Adam optimizer                                   #
# --------------------------------------------------------------------------- #
class Adam:
    def __init__(self, params_W, params_b, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.t = 0
        self.mW = [np.zeros_like(W) for W in params_W]
        self.vW = [np.zeros_like(W) for W in params_W]
        self.mb = [np.zeros_like(b) for b in params_b]
        self.vb = [np.zeros_like(b) for b in params_b]

    def step(self, params_W, params_b, grads_W, grads_b):
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for i in range(len(params_W)):
            self.mW[i] = self.b1 * self.mW[i] + (1 - self.b1) * grads_W[i]
            self.vW[i] = self.b2 * self.vW[i] + (1 - self.b2) * (grads_W[i] ** 2)
            mhat = self.mW[i] / bc1
            vhat = self.vW[i] / bc2
            params_W[i] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

            self.mb[i] = self.b1 * self.mb[i] + (1 - self.b1) * grads_b[i]
            self.vb[i] = self.b2 * self.vb[i] + (1 - self.b2) * (grads_b[i] ** 2)
            mhat = self.mb[i] / bc1
            vhat = self.vb[i] / bc2
            params_b[i] -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


# --------------------------------------------------------------------------- #
#                           target net updates                                #
# --------------------------------------------------------------------------- #
def soft_update(target: MLP, source: MLP, tau: float = 0.005):
    for i in range(len(target.W)):
        target.W[i] = (1 - tau) * target.W[i] + tau * source.W[i]
        target.b[i] = (1 - tau) * target.b[i] + tau * source.b[i]
