import jax
import numpy as np
import jax.numpy as jnp
from pathlib import Path
import glob
from functools import lru_cache, partial
from typing import Iterator, NamedTuple

class FourierTargetParameters(NamedTuple):
    """Holds the fixed parameters defining the Fourier target function."""
    k_vectors: jax.Array
    weights: jax.Array
    phase_shifts: jax.Array

def _generate_fourier_target_parameters(
    key: jax.Array,
    V_input_dim: int,
    N_fourier_modes: int,
    alpha_fourier_exponent: float
) -> FourierTargetParameters:
    """Generates the fixed parameters for a target function composed of Fourier modes."""
    key_mags, key_dirs, key_weights, key_phases = jax.random.split(key, 4)
    uniform_samples = jax.random.uniform(key_mags, (N_fourier_modes,), dtype=jnp.float32)
    k_magnitudes = (1 - uniform_samples) ** (-1.0 / alpha_fourier_exponent)
    random_directions = jax.random.normal(key_dirs, (N_fourier_modes, V_input_dim), dtype=jnp.float32)
    unit_directions = random_directions / jnp.linalg.norm(random_directions, axis=1, keepdims=True)
    k_vectors = jnp.round(k_magnitudes[:, None] * unit_directions)
    initial_weights = jax.random.normal(key_weights, (N_fourier_modes,), dtype=jnp.float32)
    normalized_weights = initial_weights / jnp.linalg.norm(initial_weights)
    phase_shifts = (jnp.pi / 2.0) * jax.random.bernoulli(key_phases, p=0.5, shape=(N_fourier_modes,))
    return FourierTargetParameters(
        k_vectors=k_vectors, weights=normalized_weights, phase_shifts=phase_shifts
    )

@jax.jit
def _calculate_fourier_target(x_batch: jax.Array,
                              fourier_params: FourierTargetParameters) -> jax.Array:
    """Computes the target values based on pre-defined Fourier parameters."""
    k_vectors, weights, phase_shifts = fourier_params.k_vectors, fourier_params.weights, fourier_params.phase_shifts
    batch_phases = 2 * jnp.pi * jnp.einsum('bv,nv->bn', x_batch, k_vectors) + phase_shifts[None, :]
    fourier_series_terms = jnp.sqrt(2) * jnp.cos(batch_phases)
    y_values = jnp.sum(weights[None, :] * fourier_series_terms, axis=1, keepdims=True)
    return y_values

def _make_fourier_loader(
    key_for_x_sampling: jax.Array,
    V_input_dim: int,
    B_batch_size: int,
    fourier_params: FourierTargetParameters,
) -> Iterator[jax.Array]:
    """Creates an infinite data loader for Fourier regression, yielding concatenated [x,y] JAX arrays."""
    generate_y_for_batch = partial(_calculate_fourier_target, fourier_params=fourier_params)
    current_rng_key = key_for_x_sampling
    while True:
        current_rng_key, x_sampling_key = jax.random.split(current_rng_key)
        x_batch = jax.random.uniform(
            x_sampling_key, (B_batch_size, V_input_dim), minval=-0.5, maxval=0.5, dtype=jnp.float32
        )
        y_batch = generate_y_for_batch(x_batch)
        # Concatenate x and y into a single array
        batch = jnp.concatenate([x_batch, y_batch], axis=1)
        yield batch

_SIGNAL_DEFAULT_NOISE_STD = 0.0
_SIGNAL_AR_MAX_FREQ = 256
_SIGNAL_AR_POWER_LAW_EXPONENT = 1.0
_SIGNAL_AR_FORECAST_TAU = 1.0 / 512.0
_SIGNAL_AR_EVAL_EXAMPLES = 1024
_PARTICLE_RBF_NUM_FEATURES = 256
_PARTICLE_RBF_TIME_SCALE = 1.0 / 8.0
_PARTICLE_DAMPING = 4.0
_PARTICLE_EVAL_EXAMPLES = 1024
_KERNEL_SYNTH_REF_LEN = 1024
_KERNEL_SYNTH_MAX_KERNELS = 5
_KERNEL_SYNTH_NUM_FEATURES = 32
_KERNEL_SYNTH_EVAL_EXAMPLES = 1024
_KERNEL_SYNTH_FORECAST_TAU = 64.0 / 1024.0
_CIFAR5M_IMAGE_SIZE = 32
_CIFAR5M_TOKENS_PER_IMAGE = _CIFAR5M_IMAGE_SIZE * _CIFAR5M_IMAGE_SIZE
_CIFAR5M_MIN_SEQ_LEN = 32
_CIFAR5M_TARGET_SHIFT = _CIFAR5M_TOKENS_PER_IMAGE // _CIFAR5M_MIN_SEQ_LEN


class _KernelSynthComponent(NamedTuple):
    kind: str
    params: dict


class _KernelSynthRecipe(NamedTuple):
    components: tuple[_KernelSynthComponent, ...]
    ops: tuple[str, ...]


_KERNEL_SYNTH_PERIODS = (
    # Same period bank as Chronos KernelSynth, normalized by its LENGTH=1024.
    24 / _KERNEL_SYNTH_REF_LEN,
    48 / _KERNEL_SYNTH_REF_LEN,
    96 / _KERNEL_SYNTH_REF_LEN,
    24 * 7 / _KERNEL_SYNTH_REF_LEN,
    48 * 7 / _KERNEL_SYNTH_REF_LEN,
    96 * 7 / _KERNEL_SYNTH_REF_LEN,
    7 / _KERNEL_SYNTH_REF_LEN,
    14 / _KERNEL_SYNTH_REF_LEN,
    30 / _KERNEL_SYNTH_REF_LEN,
    60 / _KERNEL_SYNTH_REF_LEN,
    365 / _KERNEL_SYNTH_REF_LEN,
    365 * 2 / _KERNEL_SYNTH_REF_LEN,
    4 / _KERNEL_SYNTH_REF_LEN,
    26 / _KERNEL_SYNTH_REF_LEN,
    52 / _KERNEL_SYNTH_REF_LEN,
    4 / _KERNEL_SYNTH_REF_LEN,
    6 / _KERNEL_SYNTH_REF_LEN,
    12 / _KERNEL_SYNTH_REF_LEN,
    4 / _KERNEL_SYNTH_REF_LEN,
    4 * 10 / _KERNEL_SYNTH_REF_LEN,
    10 / _KERNEL_SYNTH_REF_LEN,
)
_KERNEL_SYNTH_BANK = (
    tuple(("periodic", period) for period in _KERNEL_SYNTH_PERIODS)
    + tuple(("dot", sigma_0) for sigma_0 in (0.0, 1.0, 10.0))
    + tuple(("rbf", length_scale) for length_scale in (0.1, 1.0, 10.0))
    + tuple(("rq", alpha) for alpha in (0.1, 1.0, 10.0))
    + (("constant", 1.0),)
)


def _kernel_synth_component_min_period(kind: str, value: float) -> float | None:
    if kind == "periodic":
        # Periodic components include harmonics 1..4, so the shortest period is
        # the base period divided by the largest harmonic.
        return float(value) / 4.0
    if kind == "rbf":
        return float(value)
    if kind in {"dot", "constant"}:
        return np.inf
    if kind == "rq":
        # This random-feature RQ approximation has unbounded Student-t
        # frequencies, so it cannot satisfy a strict band-limit.
        return None
    raise ValueError(f"Unknown KernelSynth component kind: {kind}")


def _kernel_synth_bank(min_period: float | None = None) -> tuple[tuple[str, float], ...]:
    if min_period is None:
        return _KERNEL_SYNTH_BANK
    threshold = float(min_period)
    if threshold <= 0.0:
        return _KERNEL_SYNTH_BANK
    bank = tuple(
        (kind, value)
        for kind, value in _KERNEL_SYNTH_BANK
        if (
            (component_min_period := _kernel_synth_component_min_period(kind, value))
            is not None
            and component_min_period >= threshold
        )
    )
    if not bank:
        raise ValueError(f"kernel_synth min_period={min_period} removes every component")
    return bank


@lru_cache(maxsize=None)
def _signal_ar_freqs_and_envelope() -> tuple[np.ndarray, np.ndarray]:
    freqs = np.arange(1, _SIGNAL_AR_MAX_FREQ + 1, dtype=np.float32)
    # PSD is proportional to f^-alpha, so amplitudes scale as f^(-alpha / 2).
    envelope = freqs ** np.float32(-0.5 * _SIGNAL_AR_POWER_LAW_EXPONENT)
    return freqs, envelope.astype(np.float32)


def _eval_power_law_signal(freqs: np.ndarray, weights: np.ndarray, phases: np.ndarray, t: np.ndarray) -> np.ndarray:
    angle = 2.0 * np.pi * t[:, None].astype(np.float32) * freqs[None, :] + phases[None, :]
    values = np.float32(np.sqrt(2.0)) * np.cos(angle) * weights[None, :]
    return values.sum(axis=1).astype(np.float32)


def _generate_signal_ar_example(
    seed: int,
    seq_len: int,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
) -> np.ndarray:
    """Samples one bandlimited signal where only the final token predicts x(1 + tau)."""
    if seq_len < 2:
        raise ValueError(f"signal_ar requires seq_len >= 2, got {seq_len}")

    rng = np.random.default_rng(seed)
    freqs, envelope = _signal_ar_freqs_and_envelope()
    # Include t=1 so the final token is the physical endpoint of the observed
    # interval. The target is a fixed short extrapolation past that endpoint.
    input_t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
    target_t = np.asarray([1.0 + _SIGNAL_AR_FORECAST_TAU], dtype=np.float32)

    weights = rng.standard_normal(len(freqs)).astype(np.float32) * envelope
    norm = np.linalg.norm(weights).astype(np.float32)
    if norm <= np.float32(1e-8):
        weights = envelope / np.linalg.norm(envelope).astype(np.float32)
    else:
        weights = weights / norm
    phases = rng.uniform(0.0, 2.0 * np.pi, size=len(freqs)).astype(np.float32)

    clean = _eval_power_law_signal(freqs, weights, phases, input_t)
    inputs = clean
    input_noise_std = np.float32(noise_std)
    if input_noise_std:
        inputs = inputs + input_noise_std * rng.standard_normal(seq_len).astype(np.float32)

    example = np.zeros((seq_len, 3), dtype=np.float32)
    example[:, 0] = inputs
    example[-1, 1] = _eval_power_law_signal(freqs, weights, phases, target_t)[0]
    example[-1, 2] = np.float32(1.0)
    return example


def _generate_signal_ar_batch(
    seed: int,
    start_example: int,
    batch_size: int,
    seq_len: int,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
) -> np.ndarray:
    return np.stack(
        [
            _generate_signal_ar_example(seed + start_example + i, seq_len, noise_std=noise_std)
            for i in range(batch_size)
        ],
        axis=0,
    ).astype(np.float32)


def _fixed_example_bank_size(batch_size: int, fixed_examples: int) -> int:
    bank_size = max(batch_size, int(fixed_examples))
    return ((bank_size + batch_size - 1) // batch_size) * batch_size


def _make_signal_ar_loader(
    seed: int,
    seq_len: int,
    batch_size: int,
    fixed_examples: int | None = None,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
):
    if fixed_examples is not None:
        bank_size = _fixed_example_bank_size(batch_size, fixed_examples)
        signal_bank = _generate_signal_ar_batch(
            seed,
            0,
            bank_size,
            seq_len,
            noise_std=noise_std,
        )
        start = 0
        while True:
            end = start + batch_size
            yield signal_bank[start:end]
            start = 0 if end >= bank_size else end

    example_id = 0
    while True:
        yield _generate_signal_ar_batch(
            seed,
            example_id,
            batch_size,
            seq_len,
            noise_std=noise_std,
        )
        example_id += batch_size


def _eval_rbf_force(omegas: np.ndarray, weights: np.ndarray, phases: np.ndarray, t: np.ndarray) -> np.ndarray:
    angle = t[:, None].astype(np.float32) * omegas[None, :] + phases[None, :]
    values = np.float32(np.sqrt(2.0)) * np.cos(angle) * weights[None, :]
    return values.sum(axis=1).astype(np.float32)


def _particle_undamped_position_targets(
    omegas: np.ndarray,
    weights: np.ndarray,
    phases: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Computes x(t) = integral_0^t (t - s) f(s) ds for the RFF force."""
    t = t.astype(np.float32)
    small = np.abs(omegas) < np.float32(1e-4)
    omega_safe = np.where(small, np.float32(1.0), omegas)
    # Integral of (t - s) cos(omega s + phase) from 0 to t.
    integrals = (
        (np.cos(phases)[None, :] - np.cos(t[:, None] * omegas[None, :] + phases[None, :]))
        / np.square(omega_safe)[None, :]
        - t[:, None] * np.sin(phases)[None, :] / omega_safe[None, :]
    )
    small_integrals = np.float32(0.5) * np.square(t[:, None]) * np.cos(phases)[None, :]
    integrals = np.where(small[None, :], small_integrals, integrals)
    return (
        np.float32(np.sqrt(2.0))
        * np.sum(weights[None, :] * integrals, axis=1, dtype=np.float32)
    ).astype(np.float32)


def _particle_position_targets(
    omegas: np.ndarray,
    weights: np.ndarray,
    phases: np.ndarray,
    t: np.ndarray,
    damping: float,
) -> np.ndarray:
    """Computes x(t) for v'(t)=f(t)-gamma v(t), x'(t)=v(t), x(0)=v(0)=0."""
    gamma = np.float32(damping)
    if abs(float(gamma)) < 1e-7:
        return _particle_undamped_position_targets(omegas, weights, phases, t)

    t = t.astype(np.float32)
    small_omega = np.abs(omegas) < np.float32(1e-4)
    omega_safe = np.where(small_omega, np.float32(1.0), omegas)
    theta = t[:, None] * omegas[None, :] + phases[None, :]
    denom = np.square(gamma) + np.square(omegas)

    # Kernel K(u)=(1-exp(-gamma u))/gamma gives
    # integral_0^t K(t-s) cos(omega s + phase) ds.
    integral_cos = (
        np.sin(theta) - np.sin(phases)[None, :]
    ) / omega_safe[None, :]
    integral_cos = np.where(
        small_omega[None, :],
        t[:, None] * np.cos(phases)[None, :],
        integral_cos,
    )
    exp_term = np.exp(-gamma * t[:, None])
    retained_integral = (
        gamma * np.cos(theta)
        + omegas[None, :] * np.sin(theta)
        - exp_term * (gamma * np.cos(phases)[None, :] + omegas[None, :] * np.sin(phases)[None, :])
    ) / denom[None, :]
    integrals = (integral_cos - retained_integral) / gamma
    return (
        np.float32(np.sqrt(2.0))
        * np.sum(weights[None, :] * integrals, axis=1, dtype=np.float32)
    ).astype(np.float32)


def _generate_particle_example(
    seed: int,
    seq_len: int,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
    rbf_time_scale: float = _PARTICLE_RBF_TIME_SCALE,
    damping: float = _PARTICLE_DAMPING,
) -> np.ndarray:
    """Samples force f(t) and supervises the full position path of x''(t)=f(t)."""
    if seq_len < 2:
        raise ValueError(f"particle requires seq_len >= 2, got {seq_len}")

    rng = np.random.default_rng(seed)
    time_scale = max(float(rbf_time_scale), 1e-6)
    omegas = rng.normal(
        0.0,
        1.0 / time_scale,
        size=_PARTICLE_RBF_NUM_FEATURES,
    ).astype(np.float32)
    weights = rng.standard_normal(_PARTICLE_RBF_NUM_FEATURES).astype(np.float32)
    norm = np.linalg.norm(weights).astype(np.float32)
    weights = weights / norm if norm > np.float32(1e-8) else weights
    phases = rng.uniform(0.0, 2.0 * np.pi, size=_PARTICLE_RBF_NUM_FEATURES).astype(np.float32)

    input_t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
    force = _eval_rbf_force(omegas, weights, phases, input_t)
    input_noise_std = np.float32(noise_std)
    if input_noise_std:
        force = force + input_noise_std * rng.standard_normal(seq_len).astype(np.float32)

    example = np.zeros((seq_len, 3), dtype=np.float32)
    example[:, 0] = force
    example[:, 1] = _particle_position_targets(omegas, weights, phases, input_t, damping)
    example[:, 2] = np.float32(1.0)
    return example


def _generate_particle_batch(
    seed: int,
    start_example: int,
    batch_size: int,
    seq_len: int,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
    rbf_time_scale: float = _PARTICLE_RBF_TIME_SCALE,
    damping: float = _PARTICLE_DAMPING,
) -> np.ndarray:
    return np.stack(
        [
            _generate_particle_example(
                seed + start_example + i,
                seq_len,
                noise_std=noise_std,
                rbf_time_scale=rbf_time_scale,
                damping=damping,
            )
            for i in range(batch_size)
        ],
        axis=0,
    ).astype(np.float32)


def _make_particle_loader(
    seed: int,
    seq_len: int,
    batch_size: int,
    fixed_examples: int | None = None,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
    rbf_time_scale: float = _PARTICLE_RBF_TIME_SCALE,
    damping: float = _PARTICLE_DAMPING,
):
    if fixed_examples is not None:
        bank_size = _fixed_example_bank_size(batch_size, fixed_examples)
        signal_bank = _generate_particle_batch(
            seed,
            0,
            bank_size,
            seq_len,
            noise_std=noise_std,
            rbf_time_scale=rbf_time_scale,
            damping=damping,
        )
        start = 0
        while True:
            end = start + batch_size
            yield signal_bank[start:end]
            start = 0 if end >= bank_size else end

    example_id = 0
    while True:
        yield _generate_particle_batch(
            seed,
            example_id,
            batch_size,
            seq_len,
            noise_std=noise_std,
            rbf_time_scale=rbf_time_scale,
            damping=damping,
        )
        example_id += batch_size


def _kernel_synth_grid(seq_len: int) -> np.ndarray:
    if seq_len <= 0:
        raise ValueError(f"kernel_synth requires seq_len >= 1, got {seq_len}")
    return np.arange(seq_len, dtype=np.float32) / np.float32(seq_len)


def _make_kernel_synth_component(rng: np.random.Generator, kind: str, value: float) -> _KernelSynthComponent:
    n = _KERNEL_SYNTH_NUM_FEATURES
    if kind == "periodic":
        harmonics = np.arange(1, 5, dtype=np.float32)
        weights = rng.standard_normal((2, len(harmonics))).astype(np.float32)
        weights /= np.float32(np.sqrt(weights.size / 2.0))
        return _KernelSynthComponent(
            kind,
            {
                "period": np.float32(value),
                "harmonics": harmonics,
                "weights": weights,
            },
        )
    if kind == "dot":
        return _KernelSynthComponent(
            kind,
            {
                "slope": np.float32(rng.standard_normal()),
                "bias": np.float32(value * rng.standard_normal()),
            },
        )
    if kind == "rbf":
        omega = rng.normal(0.0, 1.0 / float(value), size=n).astype(np.float32)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
        weights = rng.standard_normal(n).astype(np.float32) / np.float32(np.sqrt(n))
        return _KernelSynthComponent(kind, {"omega": omega, "phase": phase, "weights": weights})
    if kind == "rq":
        alpha = max(float(value), 1e-3)
        omega = rng.standard_t(df=2.0 * alpha, size=n).astype(np.float32)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
        weights = rng.standard_normal(n).astype(np.float32) / np.float32(np.sqrt(n))
        return _KernelSynthComponent(kind, {"omega": omega, "phase": phase, "weights": weights})
    if kind == "constant":
        return _KernelSynthComponent(kind, {"value": np.float32(rng.standard_normal())})
    raise ValueError(f"Unknown KernelSynth component kind: {kind}")


def _make_kernel_synth_recipe(seed: int, min_period: float | None = None) -> _KernelSynthRecipe:
    rng = np.random.default_rng(seed)
    n_kernels = int(rng.integers(1, _KERNEL_SYNTH_MAX_KERNELS + 1))
    bank = _kernel_synth_bank(min_period)
    bank_indices = rng.integers(0, len(bank), size=n_kernels)
    components = tuple(
        _make_kernel_synth_component(rng, *bank[int(idx)])
        for idx in bank_indices
    )
    ops = tuple(rng.choice(np.array(["add", "mul"], dtype=object), size=max(0, n_kernels - 1)))
    return _KernelSynthRecipe(components=components, ops=ops)


def _eval_kernel_synth_component(component: _KernelSynthComponent, t: np.ndarray) -> np.ndarray:
    t = t.astype(np.float32)
    params = component.params
    if component.kind == "periodic":
        phase = 2.0 * np.pi * t[:, None] * params["harmonics"][None, :] / params["period"]
        sincos = np.stack([np.sin(phase), np.cos(phase)], axis=0)
        return np.einsum("kh,knh->n", params["weights"], sincos, optimize=True).astype(np.float32)
    if component.kind == "dot":
        return (params["slope"] * (t - np.float32(0.5)) + params["bias"]).astype(np.float32)
    if component.kind in {"rbf", "rq"}:
        phase = t[:, None] * params["omega"][None, :] + params["phase"][None, :]
        values = np.float32(np.sqrt(2.0)) * np.cos(phase) * params["weights"][None, :]
        return values.sum(axis=1).astype(np.float32)
    if component.kind == "constant":
        return np.full(t.shape, params["value"], dtype=np.float32)
    raise ValueError(f"Unknown KernelSynth component kind: {component.kind}")


def _eval_kernel_synth_recipe(recipe: _KernelSynthRecipe, t: np.ndarray) -> np.ndarray:
    values = _eval_kernel_synth_component(recipe.components[0], t)
    for op, component in zip(recipe.ops, recipe.components[1:]):
        rhs = _eval_kernel_synth_component(component, t)
        if op == "add":
            values = values + rhs
        elif op == "mul":
            values = values * rhs
        else:
            raise ValueError(f"Unknown KernelSynth binary op: {op}")
    return values.astype(np.float32)


def _generate_kernel_synth_example(
    seed: int,
    seq_len: int,
    input_noise_std: float = 0.0,
    forecast_tau: float = _KERNEL_SYNTH_FORECAST_TAU,
    min_period: float | None = None,
) -> np.ndarray:
    for retry in range(8):
        recipe = _make_kernel_synth_recipe(seed + retry * 1_000_003, min_period)
        ref = _eval_kernel_synth_recipe(
            recipe,
            _kernel_synth_grid(_KERNEL_SYNTH_REF_LEN),
        )
        mean = ref.mean(dtype=np.float64).astype(np.float32)
        std = ref.std(dtype=np.float64).astype(np.float32)
        if np.isfinite(std) and std > np.float32(1e-4):
            input_t = _kernel_synth_grid(seq_len)
            values = _eval_kernel_synth_recipe(recipe, input_t)
            target_values = _eval_kernel_synth_recipe(
                recipe,
                input_t + np.float32(forecast_tau),
            )
            values = (values - mean) / std
            target_values = (target_values - mean) / std
            if input_noise_std:
                rng = np.random.default_rng(seed + retry * 1_000_003 + 17)
                values = values + np.float32(input_noise_std) * rng.standard_normal(seq_len).astype(np.float32)
            weights = np.ones(seq_len, dtype=np.float32)
            return np.stack([values, target_values, weights], axis=-1).astype(np.float32)
    raise RuntimeError("Failed to generate a non-degenerate KernelSynth example.")


def _make_kernel_synth_loader(
    seed: int,
    seq_len: int,
    batch_size: int,
    fixed_examples: int | None = None,
    input_noise_std: float = 0.0,
    forecast_tau: float = _KERNEL_SYNTH_FORECAST_TAU,
    min_period: float | None = None,
):
    if fixed_examples is None:
        example_id = 0
        while True:
            batch = [
                _generate_kernel_synth_example(
                    seed + example_id + i,
                    seq_len,
                    input_noise_std,
                    forecast_tau,
                    min_period,
                )
                for i in range(batch_size)
            ]
            example_id += batch_size
            yield np.stack(batch, axis=0).astype(np.float32)
    else:
        bank_size = _fixed_example_bank_size(batch_size, fixed_examples)
        signal_bank = np.stack(
            [
                _generate_kernel_synth_example(
                    seed + i,
                    seq_len,
                    input_noise_std,
                    forecast_tau,
                    min_period,
                )
                for i in range(bank_size)
            ],
            axis=0,
        ).astype(np.float32)
        start = 0
        while True:
            end = start + batch_size
            yield signal_bank[start:end]
            start = 0 if end >= bank_size else end

def make_dummy_ds_loader(seq_len, batch_size):
    """Creates a dummy data loader that returns batches of zeros."""
    # Set a reasonable number of tokens for the dummy dataset
    n_tokens = batch_size * seq_len * 100000  # Arbitrary large number
    
    def get_batch(idx):
        # Return a batch of zeros with shape [batch_size, seq_len]
        return np.ones((batch_size, seq_len), dtype=np.uint16)
    
    return get_batch, n_tokens

def _load_data_shard(file: Path):
    header = np.fromfile(file, dtype=np.int32, count=256)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = np.empty(num_tokens, dtype=np.uint16) # avoid pin_memory copy by @YouJiacheng
        f.seek(256 * 4)
        nbytes = f.readinto(tokens) # avoid bytes->array copy by @YouJiacheng
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len: int):
    files = [Path(file) for file in sorted(glob.glob(filename_pattern))]
    assert len(files) > 0, "No files found"
    # assert batch_size % world_size == 0
    # local_batch_size = batch_size // world_size
    file_iter = iter(files) # use itertools.cycle(files) instead if you want to do multi-epoch training
    try:
      tokens, pos = _load_data_shard(next(file_iter)), 0
    except StopIteration:
      return
    while True:
        if pos + batch_size*seq_len + 1 >= len(tokens):
            try:
              tokens, pos = _load_data_shard(next(file_iter)), 0
            except StopIteration:
              return
        buf = tokens[pos: pos + batch_size*seq_len].reshape(batch_size, seq_len).astype(np.uint16)
        pos += batch_size*seq_len
        yield buf


def make_small_ds_loader(ds_path, split, seq_len, batch_size, rng):
    """note: we assume that the dataset on the disk is already shuffled!"""
    split_path = Path(ds_path) / f'{split}.bin'
    if split == "test" and not split_path.exists():
        val_path = Path(ds_path) / "val.bin"
        if val_path.exists():
            split = "val"
            split_path = val_path
    
    # get num. tokens
    data = np.memmap(split_path, dtype=np.uint8, mode='r')
    n_tokens = len(data)
    
    # Calculate the number of complete batches we can make
    n_batches = n_tokens // (batch_size * seq_len)
    
    if n_batches == 0:
        raise ValueError(f"Not enough tokens ({n_tokens}) for batch_size={batch_size} and seq_len={seq_len}")
    
    batch_counter = 0
    
    def get_batch():
        nonlocal batch_counter
        
        while True:
            # read dataset
            # using np.memmap for each batch to avoid memory leak
            data = np.memmap(split_path, dtype=np.uint8, mode='r')
            
            if rng is None:
                # Sequential order
                batch_id = batch_counter % n_batches
            else:
                # Random order
                # Create unique RNG for this batch using fold_in
                batch_rng = jax.random.fold_in(rng, batch_counter)
                
                # Randomly sample a batch ID
                batch_id = jax.random.randint(batch_rng, shape=(), minval=0, maxval=n_batches)
                batch_id = int(batch_id)
            
            # Convert batch ID to token indices
            start_idx = batch_id * batch_size * seq_len + seq_len * np.arange(batch_size)
            token_idx = start_idx[:, None] + np.arange(seq_len)[None, :]  # [batch, sequence]
            batch = data[token_idx]
            
            batch_counter += 1
            yield batch
    
    return get_batch(), n_tokens


def _is_cifar5m_path(ds_path: str) -> bool:
    return Path(ds_path).name == "cifar5m"


def _is_cifar5m_y_path(ds_path: str) -> bool:
    return Path(ds_path).name == "cifar5m_y"


def _is_cifar5m_mse_path(ds_path: str) -> bool:
    return Path(ds_path).name == "cifar5m_mse"


def _is_cifar5m_alias_path(ds_path: str) -> bool:
    return _is_cifar5m_y_path(ds_path) or _is_cifar5m_mse_path(ds_path)


def _resolve_cifar5m_dir(ds_path: str) -> Path:
    ds_dir = Path(ds_path)
    candidates = [ds_dir]
    if _is_cifar5m_alias_path(ds_path):
        candidates.append(ds_dir.with_name("cifar5m"))
    if not ds_dir.is_absolute():
        local_dir = Path(__file__).resolve().parent / ds_path
        candidates.append(local_dir)
        if _is_cifar5m_alias_path(ds_path):
            candidates.append(Path(__file__).resolve().parent / "cifar5m")

    for candidate in candidates:
        if (candidate / "train.bin").exists():
            return candidate
    return candidates[0]


def _resolve_cifar5m_split_path(ds_path: str, split: str) -> Path:
    ds_dir = _resolve_cifar5m_dir(ds_path)
    split_path = ds_dir / f"{split}.bin"
    if split == "test" and not split_path.exists():
        val_path = ds_dir / "val.bin"
        if val_path.exists():
            split_path = val_path
    return split_path


def _resolve_cifar5m_label_path(ds_path: str, split: str) -> Path:
    ds_dir = _resolve_cifar5m_dir(ds_path)
    label_path = ds_dir / f"{split}_labels.bin"
    if split == "test" and not label_path.exists():
        val_path = ds_dir / "val_labels.bin"
        if val_path.exists():
            label_path = val_path
    return label_path


def cifar5m_fractional_positions(seq_len: int) -> np.ndarray:
    """Return the length-S fractional grid over a 32x32 flattened image."""
    if seq_len <= 0:
        raise ValueError(f"cifar5m requires seq_len >= 1, got {seq_len}")
    # Endpoint=False makes S=1024 the identity grid and smaller S exact
    # lower-resolution views of the same [0, 1) raster trajectory. For S>1024,
    # the same grid requests deterministic linear interpolation.
    return (
        np.arange(seq_len, dtype=np.float64)
        * (_CIFAR5M_TOKENS_PER_IMAGE / float(seq_len))
    )


def _cifar5m_point_sample_images(
    images: np.ndarray,
    seq_len: int,
    offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    positions = cifar5m_fractional_positions(seq_len)
    positions = positions + offset
    valid = positions < float(_CIFAR5M_TOKENS_PER_IMAGE)
    positions = np.minimum(positions, float(_CIFAR5M_TOKENS_PER_IMAGE - 1))
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, _CIFAR5M_TOKENS_PER_IMAGE - 1)
    frac = (positions - left).astype(np.float32)
    if np.all(frac == 0.0):
        values = images[:, left].astype(np.uint16)
        values[:, ~valid] = 0
        return values, valid.astype(np.uint16)
    values = (
        (1.0 - frac[None, :]) * images[:, left].astype(np.float32)
        + frac[None, :] * images[:, right].astype(np.float32)
    )
    values = np.rint(values).clip(0, 255).astype(np.uint16)
    values[:, ~valid] = 0
    return values, valid.astype(np.uint16)


def _cifar5m_resize_images_2d(images: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    out_h, out_w = (int(image_shape[0]), int(image_shape[1]))
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"cifar5m image_shape must be positive, got {image_shape}")
    if out_h == _CIFAR5M_IMAGE_SIZE and out_w == _CIFAR5M_IMAGE_SIZE:
        return images.astype(np.uint16)

    image_grid = images.reshape(images.shape[0], _CIFAR5M_IMAGE_SIZE, _CIFAR5M_IMAGE_SIZE).astype(np.float32)
    y = (np.arange(out_h, dtype=np.float32) + 0.5) * (_CIFAR5M_IMAGE_SIZE / float(out_h)) - 0.5
    x = (np.arange(out_w, dtype=np.float32) + 0.5) * (_CIFAR5M_IMAGE_SIZE / float(out_w)) - 0.5
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.clip(y0 + 1, 0, _CIFAR5M_IMAGE_SIZE - 1)
    x1 = np.clip(x0 + 1, 0, _CIFAR5M_IMAGE_SIZE - 1)
    y0 = np.clip(y0, 0, _CIFAR5M_IMAGE_SIZE - 1)
    x0 = np.clip(x0, 0, _CIFAR5M_IMAGE_SIZE - 1)
    wy = (y - y0).clip(0.0, 1.0).astype(np.float32)
    wx = (x - x0).clip(0.0, 1.0).astype(np.float32)

    top = (1.0 - wx[None, None, :]) * image_grid[:, y0][:, :, x0] + wx[None, None, :] * image_grid[:, y0][:, :, x1]
    bot = (1.0 - wx[None, None, :]) * image_grid[:, y1][:, :, x0] + wx[None, None, :] * image_grid[:, y1][:, :, x1]
    resized = (1.0 - wy[None, :, None]) * top + wy[None, :, None] * bot
    return np.rint(resized).clip(0, 255).astype(np.uint16).reshape(images.shape[0], out_h * out_w)


def _cifar5m_sample_images(
    images: np.ndarray,
    seq_len: int,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    if image_shape is not None:
        if int(image_shape[0]) * int(image_shape[1]) != int(seq_len):
            raise ValueError(f"image_shape={image_shape} is incompatible with seq_len={seq_len}")
        return _cifar5m_resize_images_2d(images, image_shape)
    values, _ = _cifar5m_point_sample_images(images, seq_len)
    return values


def _cifar5m_sample_input_target(
    images: np.ndarray,
    seq_len: int,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    x = _cifar5m_sample_images(images, seq_len, image_shape=image_shape)
    y, weights = _cifar5m_point_sample_images(
        images,
        seq_len,
        offset=float(_CIFAR5M_TARGET_SHIFT),
    )
    weights = np.broadcast_to(weights[None, :], y.shape)
    # Keep a single array for the existing train/eval sharding and stacking
    # paths. get_in_out unpacks this into token input, token target, and mask.
    return np.stack([x, y, weights], axis=-1).astype(np.uint16)


def make_cifar5m_loader(
    ds_path: str,
    split: str,
    seq_len: int,
    batch_size: int,
    rng,
    image_shape: tuple[int, int] | None = None,
):
    split_path = _resolve_cifar5m_split_path(ds_path, split)
    data = np.memmap(split_path, dtype=np.uint8, mode="r")
    n_tokens = len(data)
    if n_tokens % _CIFAR5M_TOKENS_PER_IMAGE != 0:
        raise ValueError(
            f"{split_path} has {n_tokens} tokens, not a multiple of {_CIFAR5M_TOKENS_PER_IMAGE}"
        )
    n_images = n_tokens // _CIFAR5M_TOKENS_PER_IMAGE
    if n_images == 0:
        raise ValueError(f"No complete CIFAR5M images found in {split_path}")

    batch_counter = 0

    def get_batch():
        nonlocal batch_counter
        while True:
            data = np.memmap(split_path, dtype=np.uint8, mode="r")
            if rng is None:
                image_idx = (batch_counter * batch_size + np.arange(batch_size)) % n_images
            else:
                # Image IDs depend only on split seed and batch number, not on
                # seq_len. Runs at different S therefore see the same images.
                batch_rng = jax.random.fold_in(rng, batch_counter)
                image_idx = np.asarray(
                    jax.random.randint(
                        batch_rng,
                        shape=(batch_size,),
                        minval=0,
                        maxval=n_images,
                    )
                )

            image_token_idx = (
                image_idx[:, None] * _CIFAR5M_TOKENS_PER_IMAGE
                + np.arange(_CIFAR5M_TOKENS_PER_IMAGE)[None, :]
            )
            images = data[image_token_idx]
            batch_counter += 1
            yield _cifar5m_sample_input_target(images, seq_len, image_shape=image_shape)

    return get_batch(), n_tokens


def make_cifar5m_y_loader(
    ds_path: str,
    split: str,
    seq_len: int,
    batch_size: int,
    rng,
    image_shape: tuple[int, int] | None = None,
):
    split_path = _resolve_cifar5m_split_path(ds_path, split)
    label_path = _resolve_cifar5m_label_path(ds_path, split)
    if not label_path.exists():
        raise FileNotFoundError(
            f"{label_path} is required for cifar5m_y. Expected one uint8 class label per image."
        )
    data = np.memmap(split_path, dtype=np.uint8, mode="r")
    labels = np.memmap(label_path, dtype=np.uint8, mode="r")
    n_tokens = len(data)
    if n_tokens % _CIFAR5M_TOKENS_PER_IMAGE != 0:
        raise ValueError(
            f"{split_path} has {n_tokens} tokens, not a multiple of {_CIFAR5M_TOKENS_PER_IMAGE}"
        )
    n_images = n_tokens // _CIFAR5M_TOKENS_PER_IMAGE
    if len(labels) != n_images:
        raise ValueError(f"{label_path} has {len(labels)} labels for {n_images} images")
    if n_images == 0:
        raise ValueError(f"No complete CIFAR5M images found in {split_path}")

    batch_counter = 0

    def get_batch():
        nonlocal batch_counter
        while True:
            data = np.memmap(split_path, dtype=np.uint8, mode="r")
            labels = np.memmap(label_path, dtype=np.uint8, mode="r")
            if rng is None:
                image_idx = (batch_counter * batch_size + np.arange(batch_size)) % n_images
            else:
                # Match cifar5m: image IDs depend on seed and batch number,
                # not on seq_len, so S-sweeps see the same images.
                batch_rng = jax.random.fold_in(rng, batch_counter)
                image_idx = np.asarray(
                    jax.random.randint(
                        batch_rng,
                        shape=(batch_size,),
                        minval=0,
                        maxval=n_images,
                    )
                )

            image_token_idx = (
                image_idx[:, None] * _CIFAR5M_TOKENS_PER_IMAGE
                + np.arange(_CIFAR5M_TOKENS_PER_IMAGE)[None, :]
            )
            images = data[image_token_idx]
            x = _cifar5m_sample_images(images, seq_len, image_shape=image_shape)
            y = np.asarray(labels[image_idx], dtype=np.uint16)
            batch_counter += 1
            # Pack labels after the sequence. get_in_out strips this final
            # column, so the model never sees the image label as an input token.
            yield np.concatenate([x, y[:, None]], axis=1).astype(np.uint16)

    return get_batch(), n_tokens


def make_ds_loader(
    ds_path: str,
    split: str,
    seq_len: int,
    batch_size: int,
    seed: int,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
    particle_rbf_time_scale: float = _PARTICLE_RBF_TIME_SCALE,
    particle_damping: float = _PARTICLE_DAMPING,
    kernel_synth_tau: float = _KERNEL_SYNTH_FORECAST_TAU,
    min_period: float | None = None,
    image_shape: tuple[int, int] | None = None,
):
    """
    Main dispatcher for creating data loaders.
    Returns (iterator, total_tokens).
    For Fourier task, total_tokens is a large arbitrary number.
    Fourier loader yields (x,y) JAX arrays. Others yield numpy arrays.
    """
    if ds_path == "fourier":
        # Hardcoded parameters for the Fourier regression task
        V_input_dim = 8 
        N_FOURIER_MODES = 10_000
        ALPHA_FOURIER_EXPONENT = 2

        # Fixed key for generating shared Fourier parameters (ensures same target function)
        fourier_params_key = jax.random.PRNGKey(42)
        shared_fourier_params = _generate_fourier_target_parameters(
            key=fourier_params_key,
            V_input_dim=V_input_dim,
            N_fourier_modes=N_FOURIER_MODES,
            alpha_fourier_exponent=ALPHA_FOURIER_EXPONENT
        )

        # Fixed, distinct keys for x-value sampling for train and test/val splits
        if split == "train":
            key_for_x_sampling = jax.random.PRNGKey(43) # Fixed key for training x samples
        elif split == "val" or split == "test":
            key_for_x_sampling = jax.random.PRNGKey(44) # Fixed key for validation/testing x samples
        else:
            raise ValueError(f"Unknown split for Fourier task: {split}. Use 'train', 'val', or 'test'.")

        loader_iterator = _make_fourier_loader(
            key_for_x_sampling=key_for_x_sampling,
            V_input_dim=V_input_dim,
            B_batch_size=batch_size,
            fourier_params=shared_fourier_params
        )
        # Dummy numbers for total tokens since it's infinite
        num_batches = 1e16
        total_tokens = batch_size * num_batches
        return loader_iterator, total_tokens

    elif ds_path == "signal_ar":
        if split == "train":
            seed_for_sampling = 123
        elif split == "val" or split == "test":
            seed_for_sampling = 124
        else:
            raise ValueError(f"Unknown split for signal_ar task: {split}. Use 'train', 'val', or 'test'.")
        fixed_examples = None if split == "train" else _SIGNAL_AR_EVAL_EXAMPLES
        loader_iterator = _make_signal_ar_loader(
            seed_for_sampling,
            seq_len,
            batch_size,
            fixed_examples,
            noise_std=noise_std,
        )
        num_examples = 1e16 if fixed_examples is None else _fixed_example_bank_size(batch_size, fixed_examples)
        total_tokens = int(num_examples) * seq_len
        return loader_iterator, total_tokens

    elif ds_path == "particle":
        if split == "train":
            seed_for_sampling = 323
        elif split == "val" or split == "test":
            seed_for_sampling = 324
        else:
            raise ValueError(f"Unknown split for particle task: {split}. Use 'train', 'val', or 'test'.")
        fixed_examples = None if split == "train" else _PARTICLE_EVAL_EXAMPLES
        loader_iterator = _make_particle_loader(
            seed_for_sampling,
            seq_len,
            batch_size,
            fixed_examples,
            noise_std=noise_std,
            rbf_time_scale=particle_rbf_time_scale,
            damping=particle_damping,
        )
        num_examples = 1e16 if fixed_examples is None else _fixed_example_bank_size(batch_size, fixed_examples)
        total_tokens = int(num_examples) * seq_len
        return loader_iterator, total_tokens

    elif ds_path == "kernel_synth":
        if split == "train":
            seed_for_sampling = 223
        elif split == "val" or split == "test":
            seed_for_sampling = 224
        else:
            raise ValueError(f"Unknown split for kernel_synth task: {split}. Use 'train', 'val', or 'test'.")
        fixed_examples = None if split == "train" else _KERNEL_SYNTH_EVAL_EXAMPLES
        loader_iterator = _make_kernel_synth_loader(
            seed_for_sampling,
            seq_len,
            batch_size,
            fixed_examples,
            noise_std,
            kernel_synth_tau,
            min_period,
        )
        num_examples = 1e16 if fixed_examples is None else _fixed_example_bank_size(batch_size, fixed_examples)
        total_tokens = int(num_examples) * seq_len
        return loader_iterator, total_tokens

    elif _is_cifar5m_y_path(ds_path):
        return make_cifar5m_y_loader(ds_path, split, seq_len, batch_size, seed, image_shape=image_shape)

    elif _is_cifar5m_mse_path(ds_path):
        return make_cifar5m_loader(ds_path, split, seq_len, batch_size, seed, image_shape=image_shape)

    elif _is_cifar5m_path(ds_path):
        return make_cifar5m_loader(ds_path, split, seq_len, batch_size, seed, image_shape=image_shape)

    elif "fineweb" in ds_path:
      loader = distributed_data_generator(f'{ds_path}/fineweb_{split}_*.bin', batch_size, seq_len)
      total_tokens = count_total_tokens(loader)
      return distributed_data_generator(f'{ds_path}/fineweb_{split}_*.bin', batch_size, seq_len), total_tokens
    else:
        if seed is not None:
            rng = jax.random.PRNGKey(seed)
        else:
            rng = None
        return make_small_ds_loader(ds_path, split, seq_len, batch_size, rng)

def count_total_tokens(data_loader):
    total_tokens = 0
    for batch in data_loader:
        # batch is assumed to be a tensor of shape (B, L)
        total_tokens += batch.size
    return total_tokens

def make_loader(
    ds_path,
    seq_len,
    batch_size,
    split,
    rng,
    *,
    noise_std: float = _SIGNAL_DEFAULT_NOISE_STD,
    particle_rbf_time_scale: float = _PARTICLE_RBF_TIME_SCALE,
    particle_damping: float = _PARTICLE_DAMPING,
    kernel_synth_tau: float = _KERNEL_SYNTH_FORECAST_TAU,
    min_period: float | None = None,
    image_shape: tuple[int, int] | None = None,
):
    if ds_path is None:
        return make_dummy_ds_loader(seq_len, batch_size)
    else:
        return make_ds_loader(
            ds_path,
            split,
            seq_len,
            batch_size,
            rng,
            noise_std=noise_std,
            particle_rbf_time_scale=particle_rbf_time_scale,
            particle_damping=particle_damping,
            kernel_synth_tau=kernel_synth_tau,
            min_period=min_period,
            image_shape=image_shape,
        )

def task_for_ds_path(ds_path: str | None) -> str:
    if ds_path == "fourier":
        return "regression"
    if ds_path == "signal_ar":
        return "signal_ar"
    if ds_path == "particle":
        return "particle"
    if ds_path == "kernel_synth":
        return "kernel_synth"
    if ds_path is not None and _is_cifar5m_y_path(ds_path):
        return "cifar5m_y"
    if ds_path is not None and _is_cifar5m_mse_path(ds_path):
        return "cifar5m_mse"
    if ds_path is not None and _is_cifar5m_path(ds_path):
        return "cifar5m"
    return "ntp"


def eval_examples_for_task(task: str) -> int | None:
    if task == "signal_ar":
        return _SIGNAL_AR_EVAL_EXAMPLES
    if task == "particle":
        return _PARTICLE_EVAL_EXAMPLES
    if task == "kernel_synth":
        return _KERNEL_SYNTH_EVAL_EXAMPLES
    return None

def _is_scalar_input_dim(input_dim) -> bool:
    if input_dim is None:
        return False
    try:
        return int(input_dim) == 1
    except (TypeError, ValueError):
        return False


def get_in_out(batch: jax.Array, pad_id: int = 0, task: str = "ntp", input_dim=None):
    """Returns input, output, and weights for a batch of examples."""
    # Assumes input of the form <BOS> <IDs> <EOS> for eval.
    # in our datasets, <BOS> is 0, same as pad_id.
    # by masking out loss on pad_id, we also mask out loss on <BOS> as wanted.
    if task == "ntp":
        x = batch # [B, L]
        y = jnp.pad(x[:, 1:], ((0, 0), (0, 1)), constant_values=pad_id) # shift x by 1 along L axis
        weights = jnp.where(y != pad_id, 1, 0).astype(jnp.float32)
        return x, y, weights
    elif task == "regression":
        # regression task
        x, y = batch[:, :-1], batch[:, -1:]
        weights = jnp.ones_like(y)
        return x, y, weights
    elif task in {"signal_ar", "particle", "kernel_synth"} and batch.ndim == 3 and batch.shape[-1] == 3:
        x = batch[..., 0:1]
        y = batch[..., 1:2]
        weights = batch[..., 2:3].astype(jnp.float32)
        return x, y, weights
    elif task == "cifar5m":
        if batch.ndim != 3 or batch.shape[-1] != 3:
            raise ValueError("cifar5m batches must have shape [B, S, 3] for x/y/weight.")
        x = batch[..., 0]
        y = batch[..., 1]
        weights = batch[..., 2].astype(jnp.float32)
        return x, y, weights
    elif task == "cifar5m_y":
        if batch.ndim != 2 or batch.shape[1] < 2:
            raise ValueError("cifar5m_y batches must have shape [B, S + 1].")
        x = batch[:, :-1]
        if _is_scalar_input_dim(input_dim):
            # Continuous pixel models should see grayscale intensity as an
            # ordered scalar, not as 256 unrelated token IDs.
            x = ((x.astype(jnp.float32) - 128.0) / 128.0)[..., None]
        y = batch[:, -1].astype(jnp.int32)
        weights = jnp.ones_like(y, dtype=jnp.float32)
        return x, y, weights
    elif task == "cifar5m_mse":
        if batch.ndim != 3 or batch.shape[-1] != 3:
            raise ValueError("cifar5m_mse batches must have shape [B, S, 3] for x/y/weight.")
        # Map grayscale uint8 inputs and targets to approximately [-1, 1].
        x = (batch[..., 0].astype(jnp.float32) - 128.0) / 128.0
        y = (batch[..., 1].astype(jnp.float32) - 128.0) / 128.0
        weights = batch[..., 2].astype(jnp.float32)
        return x[..., None], y[..., None], weights[..., None]
    else:
        raise ValueError(f"Unknown task: {task}. Use 'ntp', 'regression', 'signal_ar', 'particle', 'kernel_synth', 'cifar5m', 'cifar5m_y', or 'cifar5m_mse'.")
