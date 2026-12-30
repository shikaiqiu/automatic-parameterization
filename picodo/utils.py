import jax.numpy as jnp
from collections.abc import Mapping


def flatten_dict(d, prefix=None):
  if isinstance(d, Mapping):
    out = {}
    for k, v in d.items():
      nested_prefix = k if prefix is None else f'{prefix}/{k}'
      out |= flatten_dict(v, nested_prefix)
    return out
  else:
    return {prefix: d}


def get_scheduler(schedule, decay_frac, warmup, total_steps):
    """
    Returns a piecewise function of iteration => scale factor in [0, 1].
    """
    schedules = {
        'const': lambda _: 1.0,
        'cosine': lambda t: 0.5 * (1 + jnp.cos(jnp.pi * t)),
        'linear': lambda t: 1.0 - t,
        'quadratic': lambda t: 1.0 - t**2,
        'power': lambda t: (1 - t)**2,
        'exp': lambda t: 10.0 ** (-t),
        'multicosine': lambda t: 0.5 * (1 + jnp.cos(3*jnp.pi * t))
    }
    if schedule == 'const' or decay_frac == 0:
        base_fn = lambda _: 1.0
    else:
        base_fn = lambda t: schedules[schedule](
            jnp.maximum(0.0, (t - (1 - decay_frac)) / decay_frac)
        ).clip(min=0)
    if warmup > 0:
        return lambda t: jnp.where(
            t < warmup,
            t / warmup,
            base_fn((t - warmup)/(total_steps - warmup))
        )
    else:
        return lambda t: base_fn(t / total_steps)
