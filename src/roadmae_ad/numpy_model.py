"""Executable NumPy implementation of the supplied RoadMAE architecture.

The equations, dimensions, loss and optimizer follow the PyTorch reference.
NumPy uses a different random-number generator, so seed 42 does NOT imply the
same initialized weights, masks, shuffles, losses or scores as PyTorch. This
backend is a deterministic synthetic demonstration, not historical replay.

Parameters use PyTorch state_dict names and shapes, allowing an independently
installed PyTorch implementation to check forward equivalence with identical
weights. Backpropagation below is analytical reverse-mode differentiation.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import erf


SCORING_BATCH_SIZE = 128
SCORING_MASK_SEEDS = (101, 202, 303)


def _unbroadcast(gradient, shape):
    while gradient.ndim > len(shape):
        gradient = gradient.sum(axis=0)
    axes = tuple(i for i, size in enumerate(shape)
                 if size == 1 and gradient.shape[i] != 1)
    if axes:
        gradient = gradient.sum(axis=axes, keepdims=True)
    return gradient.reshape(shape)


class _Tensor:
    """Small internal autodiff tensor; no external autodiff dependency."""

    def __init__(self, value, *, requires_grad=False, edges=()):
        self.value = np.asarray(value)
        self.requires_grad = requires_grad
        self.edges = edges if requires_grad else ()
        self.grad = None

    def backward(self, gradient):
        order, seen = [], set()

        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                for parent, _ in node.edges:
                    visit(parent)
                order.append(node)

        visit(self)
        self.grad = np.asarray(gradient, dtype=self.value.dtype)
        for node in reversed(order):
            if node.grad is None:
                continue
            for parent, pullback in node.edges:
                if parent.requires_grad:
                    contribution = np.asarray(pullback(node.grad),
                                              dtype=parent.value.dtype)
                    parent.grad = (contribution if parent.grad is None
                                   else parent.grad + contribution)


def _result(value, edges):
    active = tuple((parent, fn) for parent, fn in edges if parent.requires_grad)
    return _Tensor(value, requires_grad=bool(active), edges=active)


def _add(a, b):
    return _result(a.value + b.value, (
        (a, lambda g: _unbroadcast(g, a.value.shape)),
        (b, lambda g: _unbroadcast(g, b.value.shape)),
    ))


def _scale(a, value):
    return _result(a.value * value, ((a, lambda g: g * value),))


def _transpose(a, axes):
    inverse = tuple(np.argsort(axes))
    return _result(a.value.transpose(axes),
                   ((a, lambda g: g.transpose(inverse)),))


def _reshape(a, shape):
    return _result(a.value.reshape(shape),
                   ((a, lambda g: g.reshape(a.value.shape)),))


def _slice(a, index):
    def pullback(gradient):
        result = np.zeros_like(a.value)
        result[index] = gradient
        return result
    return _result(a.value[index], ((a, pullback),))


def _matmul(a, b):
    return _result(np.matmul(a.value, b.value), (
        (a, lambda g: _unbroadcast(
            np.matmul(g, np.swapaxes(b.value, -1, -2)), a.value.shape)),
        (b, lambda g: _unbroadcast(
            np.matmul(np.swapaxes(a.value, -1, -2), g), b.value.shape)),
    ))


def _linear(x, weight, bias):
    return _add(_matmul(x, _transpose(weight, (1, 0))), bias)


def _gelu(x):
    value = x.value
    cdf = .5 * (1 + erf(value / math.sqrt(2.)))
    derivative = cdf + value * np.exp(-.5 * value * value) / math.sqrt(2 * math.pi)
    return _result(value * cdf, ((x, lambda g: g * derivative),))


def _layer_norm(x, weight, bias, epsilon=1e-5):
    value = x.value
    centered = value - value.mean(axis=-1, keepdims=True)
    inverse_std = 1 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True)
                              + epsilon)
    normalized = centered * inverse_std

    def input_gradient(gradient):
        g = gradient * weight.value
        return inverse_std * (g - g.mean(axis=-1, keepdims=True)
                              - normalized * (g * normalized).mean(axis=-1, keepdims=True))

    return _result(normalized * weight.value + bias.value, (
        (x, input_gradient),
        (weight, lambda g: _unbroadcast(g * normalized, weight.value.shape)),
        (bias, lambda g: _unbroadcast(g, bias.value.shape)),
    ))


def _softmax(x):
    shifted = x.value - x.value.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probability = exp / exp.sum(axis=-1, keepdims=True)
    return _result(probability, (
        (x, lambda g: probability * (g - (g * probability).sum(axis=-1, keepdims=True))),
    ))


def _masked_replace(x, token, mask):
    mask = mask[:, :, None]
    return _result(np.where(mask, token.value, x.value), (
        (x, lambda g: np.where(mask, 0, g)),
        (token, lambda g: _unbroadcast(np.where(mask, g, 0), token.value.shape)),
    ))


def _validate_tokens(tokens, dtype):
    values = np.asarray(tokens, dtype=dtype)
    if values.ndim != 3 or values.shape[1:] != (16, 8) or len(values) == 0:
        raise ValueError("Tokens must have nonempty shape (n_patches, 16, 8).")
    if not np.isfinite(values).all():
        raise ValueError("Tokens must contain finite values.")
    return np.ascontiguousarray(values)


class RoadMAE512:
    """Same 32-dimensional, two-layer pre-norm Transformer as the reference.

    float64 is offered for numerical gradient checks. The demo uses float32.
    The encoder layers are initialized as exact clones, as in TransformerEncoder.
    """

    def __init__(self, seed=42, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("Supported model dtypes are float32 and float64.")
        rng = np.random.default_rng(seed)
        self.params = {}

        def linear(prefix, n_in, n_out):
            bound = 1 / math.sqrt(n_in)
            self.params[prefix + ".weight"] = rng.uniform(
                -bound, bound, (n_out, n_in)).astype(self.dtype)
            self.params[prefix + ".bias"] = rng.uniform(
                -bound, bound, n_out).astype(self.dtype)

        def norm(prefix):
            self.params[prefix + ".weight"] = np.ones(32, dtype=self.dtype)
            self.params[prefix + ".bias"] = np.zeros(32, dtype=self.dtype)

        linear("inp", 8, 32)
        self.params["masktok"] = np.zeros((1, 1, 32), dtype=self.dtype)
        prefix = "enc.layers.0."
        bound = math.sqrt(6 / (32 + 96))
        self.params[prefix + "self_attn.in_proj_weight"] = rng.uniform(
            -bound, bound, (96, 32)).astype(self.dtype)
        self.params[prefix + "self_attn.in_proj_bias"] = np.zeros(96, dtype=self.dtype)
        linear(prefix + "self_attn.out_proj", 32, 32)
        self.params[prefix + "self_attn.out_proj.bias"].fill(0)
        linear(prefix + "linear1", 32, 64)
        linear(prefix + "linear2", 64, 32)
        norm(prefix + "norm1")
        norm(prefix + "norm2")
        for name, value in list(self.params.items()):
            if name.startswith(prefix):
                self.params[name.replace(prefix, "enc.layers.1.", 1)] = value.copy()
        norm("norm")
        linear("head.0", 32, 32)
        linear("head.2", 32, 5)

    def _forward(self, tokens, mask, *, track):
        values = _validate_tokens(tokens, self.dtype)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != values.shape[:2]:
                raise ValueError("The mask must have shape (n_patches, 16).")
        p = {name: _Tensor(value, requires_grad=track)
             for name, value in self.params.items()}
        x = _Tensor(values)

        def linear(x, name):
            return _linear(x, p[name + ".weight"], p[name + ".bias"])

        def norm(x, name):
            return _layer_norm(x, p[name + ".weight"], p[name + ".bias"])

        h = linear(x, "inp")
        if mask is not None:
            h = _masked_replace(h, p["masktok"], mask)
        batch, n_tokens = values.shape[:2]
        for layer in range(2):
            prefix = f"enc.layers.{layer}."
            z = norm(h, prefix + "norm1")
            qkv = _linear(z, p[prefix + "self_attn.in_proj_weight"],
                          p[prefix + "self_attn.in_proj_bias"])
            projections = []
            for start in (0, 32, 64):
                t = _slice(qkv, (slice(None), slice(None), slice(start, start + 32)))
                projections.append(_transpose(_reshape(t, (batch, n_tokens, 4, 8)),
                                                (0, 2, 1, 3)))
            q, k, v = projections
            attention = _softmax(_scale(_matmul(q, _transpose(k, (0, 1, 3, 2))),
                                        1 / math.sqrt(8)))
            context = _reshape(_transpose(_matmul(attention, v), (0, 2, 1, 3)),
                               (batch, n_tokens, 32))
            h = _add(h, linear(context, prefix + "self_attn.out_proj"))
            z = norm(h, prefix + "norm2")
            h = _add(h, linear(_gelu(linear(z, prefix + "linear1")),
                               prefix + "linear2"))
        h = norm(h, "norm")
        prediction = linear(_gelu(linear(h, "head.0")), "head.2")
        return prediction, h.value.mean(axis=1), p

    def forward(self, tokens, mask=None):
        prediction, embedding, _ = self._forward(tokens, mask, track=False)
        return prediction.value, embedding

    def loss_and_grad(self, tokens, mask):
        """Return mean masked Smooth L1(beta=0.1) loss and parameter gradients."""
        tokens = _validate_tokens(tokens, self.dtype)
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != tokens.shape[:2] or not mask.any():
            raise ValueError("A nonempty mask matching tokens is required.")
        prediction, _, parameters = self._forward(tokens, mask, track=True)
        difference = prediction.value[mask] - tokens[:, :, 2:7][mask]
        absolute = np.abs(difference)
        beta = .10
        loss = np.mean(np.where(absolute < beta, .5 * difference * difference / beta,
                                absolute - .5 * beta))
        gradient = np.zeros_like(prediction.value)
        gradient[mask] = np.where(absolute < beta, difference / beta,
                                  np.sign(difference)) / difference.size
        prediction.backward(gradient)
        gradients = {name: (value.grad if value.grad is not None else
                            np.zeros_like(value.value))
                     for name, value in parameters.items()}
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
            raise FloatingPointError("The loss or gradients are not finite.")
        return float(loss), gradients

    def state_dict(self):
        return {name: value.copy() for name, value in self.params.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.params):
            raise ValueError("Model parameter keys do not match the fixed architecture.")
        for name, destination in self.params.items():
            value = np.asarray(state[name], dtype=self.dtype)
            if value.shape != destination.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid parameter array: {name}")
        for name in self.params:
            self.params[name][...] = np.asarray(state[name], dtype=self.dtype)


def fixed_mask(batch_size, n_tokens, seed):
    """NumPy Bernoulli(0.5) masks; a different RNG stream from PyTorch."""
    return np.random.default_rng(seed).random((batch_size, n_tokens)) < .5


def fit_model(tokens, *, epochs=20, seed=42):
    """Train the complete neural architecture with analytical backprop and AdamW.

    Default hyperparameters match the reference: 20 epochs, batches of 16,
    learning rate 8e-4, weight decay 1e-4, beta1=.9, beta2=.999, epsilon=1e-8.
    NumPy initializations, shuffles and masks are explicitly a separate RNG
    protocol; this routine makes no claim to reproduce historical score values.
    """
    x_train = _validate_tokens(tokens, np.float32)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")
    model = RoadMAE512(seed=seed)
    first = {name: np.zeros_like(p) for name, p in model.params.items()}
    second = {name: np.zeros_like(p) for name, p in model.params.items()}
    order_rng = np.random.default_rng(seed)
    losses, step = [], 0
    learning_rate, weight_decay = 8e-4, 1e-4
    beta1, beta2, epsilon = .9, .999, 1e-8
    for epoch in range(epochs):
        order = order_rng.permutation(len(x_train))
        batch_losses = []
        for batch_index, start in enumerate(range(0, len(order), 16)):
            x = x_train[order[start:start + 16]]
            mask = fixed_mask(len(x), 16, seed + epoch * 1000 + batch_index)
            loss, gradients = model.loss_and_grad(x, mask)
            step += 1
            for name, parameter in model.params.items():
                gradient = gradients[name]
                parameter *= 1 - learning_rate * weight_decay
                first[name] *= beta1
                first[name] += (1 - beta1) * gradient
                second[name] *= beta2
                second[name] += (1 - beta2) * gradient * gradient
                denominator = np.sqrt(second[name]) / math.sqrt(1 - beta2 ** step) + epsilon
                parameter -= (learning_rate / (1 - beta1 ** step)) * first[name] / denominator
            batch_losses.append(loss)
        losses.append(float(np.mean(batch_losses)))
    return model, losses


def emb(model, tokens):
    values = _validate_tokens(tokens, model.dtype)
    return np.concatenate([model.forward(values[i:i + SCORING_BATCH_SIZE], None)[1]
                           for i in range(0, len(values), SCORING_BATCH_SIZE)])


def rec(model, tokens):
    """Original score formula, with deterministic NumPy row-position masks.

    Restart seeds at each batch. Score matched clean/perturbed arrays separately
    with identical order and length; changing call order can change scores.
    """
    values = _validate_tokens(tokens, model.dtype)
    output = []
    for i in range(0, len(values), SCORING_BATCH_SIZE):
        x = values[i:i + SCORING_BATCH_SIZE]
        errors = []
        for seed in SCORING_MASK_SEEDS:
            mask = fixed_mask(len(x), 16, seed)
            prediction, _ = model.forward(x, mask)
            error = np.mean(np.abs(prediction - x[:, :, 2:7]), axis=-1)
            error = np.where(mask, error, np.nan)
            errors.append(np.nanquantile(error, .95, axis=1))
        output.append(np.stack(errors, axis=1).mean(axis=1))
    result = np.concatenate(output)
    if not np.isfinite(result).all():
        raise FloatingPointError("The reconstruction scores are not finite.")
    return result


fit = fit_model
