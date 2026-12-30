from __future__ import annotations

import math
from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig

try:
    from picodo import transformer as dense_transformer
except ImportError:
    import transformer as dense_transformer


RESNET_IMAGE_SIZE = 32
RESNET_KERNEL_SIZE = 3


format_param_path = dense_transformer.format_param_path
apply_param_multipliers = dense_transformer.apply_param_multipliers
_partitioned_scaled_normal_init = dense_transformer._partitioned_scaled_normal_init
_rms_norm = dense_transformer._rms_norm


class StackedKernel(nnx.Module):
    def __init__(self, shape, init_fn, *, dtype, rngs: nnx.Rngs):
        self.kernel = nnx.Param(init_fn(rngs.params(), shape, dtype=dtype))


class ResNetBlocks(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        l = int(cfg.L)
        d = int(cfg.D)
        k = RESNET_KERNEL_SIZE
        dtype = cfg.dtype or jnp.float32
        conv_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / (k * k * d)),
            (None, None, None, "data", None),
            cfg,
        )
        out_init = _partitioned_scaled_normal_init(
            cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / (k * k * d)),
            (None, None, None, "data", None),
            cfg,
        )
        self.conv1 = StackedKernel((l, k, k, d, d), conv_init, dtype=dtype, rngs=rngs)
        self.conv2 = StackedKernel((l, k, k, d, d), out_init, dtype=dtype, rngs=rngs)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = ResNetClassifier(model_cfg, nnx.Rngs(0))
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        multipliers[format_param_path(path)] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


def _conv2d_same(x, kernel):
    return jax.lax.conv_general_dilated(
        x,
        kernel,
        window_strides=(1, 1),
        padding="SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )


def _flat_pixels_to_image(x, image_shape: tuple[int, int] | None = None):
    if x.ndim != 3:
        raise ValueError(f"ResNet expects continuous pixels with shape [B, S, C], got {x.shape}")
    seq_len = int(x.shape[1])
    if image_shape is None:
        side = int(math.isqrt(seq_len))
        if side * side != seq_len:
            raise ValueError(f"ResNet requires square image sequences, got S={seq_len}")
        image_shape = (side, side)
    height, width = image_shape
    if int(height) * int(width) != seq_len:
        raise ValueError(f"ResNet image_shape={image_shape} is incompatible with S={seq_len}")
    return x.reshape(x.shape[0], int(height), int(width), x.shape[2])


class ResNetClassifier(nnx.Module):
    """Small scan-based ResNet for flattened grayscale CIFAR-style inputs."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.residual_mult = jnp.asarray(cfg.get("residual_mult", 1.0))
        self.classification = bool(cfg.get("classification", True))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.image_shape = (RESNET_IMAGE_SIZE, RESNET_IMAGE_SIZE)
        input_dim = cfg.get("input_dim", 1)
        self.input_dim = 1 if input_dim is None else int(input_dim)
        if self.input_dim != 1:
            raise ValueError("ResNet currently expects model.input_dim=1 continuous pixels")
        d = int(cfg.D)
        k = RESNET_KERNEL_SIZE
        dtype = cfg.dtype or jnp.float32
        self.stem = StackedKernel(
            (k, k, self.input_dim, d),
            _partitioned_scaled_normal_init(
                cfg.init_std_mult * jnp.sqrt(1.0 / (k * k * self.input_dim)),
                (None, None, None, "data"),
                cfg,
            ),
            dtype=dtype,
            rngs=rngs,
        )
        self.blocks = ResNetBlocks(cfg, rngs)
        readout_dim = int(cfg.get("output_dim", 10))
        self.readout = nnx.Linear(
            in_features=d,
            out_features=readout_dim,
            use_bias=False,
            kernel_init=_partitioned_scaled_normal_init(
                cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / d),
                ("data", None),
                cfg,
            ),
            dtype=dtype,
            rngs=rngs,
        )

    def get_features(self, x):
        h = _conv2d_same(_flat_pixels_to_image(x, self.image_shape), self.stem.kernel.value)
        block_params = (
            self.blocks.conv1.kernel.value,
            self.blocks.conv2.kernel.value,
        )
        residual_mult = self.residual_mult

        def block_body(carry, params):
            conv1_w, conv2_w = params
            branch = _conv2d_same(_rms_norm(carry), conv1_w)
            branch = jax.nn.gelu(branch)
            branch = _conv2d_same(branch, conv2_w)
            carry = carry + residual_mult * branch
            return carry, None

        h, _ = jax.lax.scan(block_body, h, block_params)
        return h

    def _readout_logits(self, h):
        if self.token_regression:
            h = _rms_norm(h)
            logits = self.readout(h)
            return logits.reshape(logits.shape[0], logits.shape[1] * logits.shape[2], logits.shape[3])
        pooled = jnp.mean(h, axis=(1, 2))
        return self.readout(_rms_norm(pooled))

    @nnx.jit
    def get_features_and_logits(self, x):
        h = self.get_features(x)
        return h, self._readout_logits(h)

    @nnx.jit
    def get_classification_logits(self, x):
        return self._readout_logits(self.get_features(x))

    @nnx.jit
    def get_features_classification_logits_and_metrics(self, x):
        h = self.get_features(x)
        return h, self._readout_logits(h), {}

    def __call__(self, x):
        h = self.get_features(x)
        return self._readout_logits(h)


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> ResNetClassifier:
    @nnx.jit
    def _initialize_and_shard_model():
        model = ResNetClassifier(model_cfg, nnx.Rngs(seed))
        if init_mult is not None:
            graphdef, params, residual_state = nnx.split(model, nnx.Param, ...)
            params = apply_param_multipliers(params, init_mult)
            model = nnx.merge(graphdef, params, residual_state)
        model_state = nnx.state(model)
        partition_specs = nnx.get_partition_spec(model_state)
        sharded_state = jax.lax.with_sharding_constraint(model_state, partition_specs)
        nnx.update(model, sharded_state)
        return model

    with mesh:
        return _initialize_and_shard_model()
