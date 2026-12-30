import os
import time
import jax
import jax.numpy as jnp
import optax
import wandb
try:
  from picodo import lin_transformer
  from picodo import data, utils
  from picodo import gated_delta_net
  from picodo import gru
  from picodo import mlp_mixer
  from picodo import resnet
  from picodo import rnn
  from picodo import monarch_transformer
  from picodo import transformer
  from picodo import mlp
  from picodo.optimizers import (
      scale_by_adam_residual,
      scale_by_muon,
      scale_by_adamuon,
      scale_by_momentum,
      scale_by_sign_momentum,
      scale_by_shampoo,
      scale_by_soap,
  )
except ImportError:
  import lin_transformer
  import data, utils
  import gated_delta_net
  import gru
  import mlp_mixer
  import resnet
  import rnn
  import monarch_transformer
  import transformer
  import mlp
  from optimizers import (
      scale_by_adam_residual,
      scale_by_muon,
      scale_by_adamuon,
      scale_by_momentum,
      scale_by_sign_momentum,
      scale_by_shampoo,
      scale_by_soap,
  )
from flax import nnx
from tqdm.auto import tqdm
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from omegaconf import ListConfig, open_dict
from omegaconf.dictconfig import DictConfig
import pickle
from math import prod
from functools import partial


CLASSIFICATION_TASKS = {"cifar5m_y"}
MASKED_MSE_TASKS = {"cifar5m_mse"}
CONTINUOUS_SIGNAL_TASKS = {"signal_ar", "particle", "kernel_synth"}
RESNET_IMAGE_SIZE = 32
RESNET_SEQUENCE_LENGTH = RESNET_IMAGE_SIZE * RESNET_IMAGE_SIZE


def configure_model_for_task(cfg: DictConfig) -> str:
  """Apply task-implied model dimensions before the model is built."""
  task = data.task_for_ds_path(cfg.ds_path)
  with open_dict(cfg.model):
    if str(cfg.get('arch', '')) == 'resnet':
      cfg.model.S = RESNET_SEQUENCE_LENGTH
      cfg.model.base_S = RESNET_SEQUENCE_LENGTH
    if task in {'cifar5m', 'cifar5m_y', 'cifar5m_mse'}:
      # Pixel tokens are grayscale uint8 values even when the target is a
      # 10-way image label, so the embedding vocabulary remains 256.
      cfg.model.V = 256
    if task == 'cifar5m_y':
      cfg.model.output_dim = 10
      cfg.model.classification = True
      if str(cfg.get('arch', '')) == 'resnet':
        cfg.model.input_dim = 1
    if task in CONTINUOUS_SIGNAL_TASKS or task == 'cifar5m_mse':
      cfg.model.input_dim = 1
      cfg.model.output_dim = 1
      cfg.model.token_regression = True
  return task


def _make_optimizer_base_transform(
    cfg: DictConfig,
    *,
    eps: float | None = None,
    matrix_eps: float | None = None,
    ns_eps: float | None = None,
    param_name: str | None = None,
):
  if eps is None:
    eps = cfg.opt.eps
  if matrix_eps is None:
    matrix_eps = cfg.opt.get('matrix_eps', 1e-5)
  if ns_eps is None:
    ns_eps = cfg.opt.get('ns_eps', 1e-8)
  muon_adam_adam_names = {'embed.embedding', 'pos_embed.embedding', 'readout.kernel'}
  if cfg.opt.name == 'sgd':
    return scale_by_momentum(
        b1=cfg.opt.b1,
        b1_mult=cfg.opt.get('b1_mult', 1.0),
    )
  if cfg.opt.name == 'signsgd':
    return scale_by_sign_momentum(
        b1=cfg.opt.b1,
        b1_mult=cfg.opt.get('b1_mult', 1.0),
    )
  if cfg.opt.name == 'adam':
    return scale_by_adam_residual(
        b1=cfg.opt.b1,
        b2=cfg.opt.b2,
        eps=eps,
        b1_mult=cfg.opt.get('b1_mult', 1.0),
        b2_mult=cfg.opt.get('b2_mult', 1.0),
    )
  if cfg.opt.name == 'muon':
    return scale_by_muon(
        beta=cfg.opt.get('b1', 0.95),
        eps=eps,
        b1_mult=cfg.opt.get('b1_mult', 1.0),
    )
  if cfg.opt.name == 'muon_adam':
    if param_name in muon_adam_adam_names:
      return scale_by_adam_residual(
          b1=cfg.opt.b1,
          b2=cfg.opt.b2,
          eps=eps,
          b1_mult=cfg.opt.get('b1_mult', 1.0),
          b2_mult=cfg.opt.get('b2_mult', 1.0),
      )
    return scale_by_muon(
        beta=cfg.opt.get('b1', 0.95),
        eps=eps,
        b1_mult=cfg.opt.get('b1_mult', 1.0),
    )
  if cfg.opt.name in {'adamuon', 'adamuon_rms_align'}:
    return scale_by_adamuon(
        beta1=cfg.opt.get('b1', 0.95),
        beta2=cfg.opt.b2,
        eps=ns_eps,
        adam_eps=eps,
        rms_align=cfg.opt.name == 'adamuon_rms_align',
    )
  if cfg.opt.name == 'shampoo':
    return scale_by_shampoo(
        b1=cfg.opt.b1,
        b2=cfg.opt.b2,
        matrix_eps=matrix_eps,
        freq=int(cfg.opt.get('freq', 1)),
        rel_eps=bool(cfg.opt.get('rel_eps', True)),
        block_size=int(cfg.opt.get('block_size', 0)),
        max_precond_dim=int(cfg.opt.get('max_precond_dim', 10000)),
        eigh=bool(cfg.opt.get('eigh', True)),
    )
  if cfg.opt.name == 'soap':
    return scale_by_soap(
        b1=cfg.opt.b1,
        b2=cfg.opt.b2,
        eps=eps,
        matrix_eps=matrix_eps,
        freq=int(cfg.opt.get('freq', 1)),
        rel_eps=bool(cfg.opt.get('rel_eps', False)),
        block_size=int(cfg.opt.get('block_size', 0)),
        max_precond_dim=int(cfg.opt.get('max_precond_dim', 10000)),
        eigh=bool(cfg.opt.get('eigh', True)),
        eigh_warmup_steps=int(cfg.opt.get('eigh_warmup_steps', 50)),
    )
  raise NotImplementedError(f"Unsupported optimizer for Picodo train: {cfg.opt.name}")


def _make_optimizer_transform(
    cfg: DictConfig,
    schedule_fn,
    lr_scale: float,
    *,
    eps: float | None = None,
    ns_eps: float | None = None,
    param_name: str | None = None,
):
  transforms = [
      _make_optimizer_base_transform(cfg, eps=eps, ns_eps=ns_eps, param_name=param_name),
      optax.scale_by_schedule(schedule_fn),
      optax.scale(-1.0 * cfg.opt.lr * lr_scale),
  ]
  weight_decay = float(cfg.opt.get('weight_decay', 0.0))
  if weight_decay != 0.0:
    # Place decay after LR scaling so cfg.opt.weight_decay is the independent
    # per-step shrink coefficient lambda, not a term multiplied by LR.
    transforms.append(
        optax.add_decayed_weights(
            -weight_decay * cfg.opt.get('weight_decay_mult', 1.0)
        )
    )
  return optax.chain(*transforms)


def _resolve_learning_rate(cfg: DictConfig) -> float:
  lr = float(cfg.opt.lr)
  if lr < 0:
    lr = 2.0 ** lr
    with open_dict(cfg.opt):
      cfg.opt.lr = lr
  return lr


def _resolve_weight_decay(cfg: DictConfig) -> float:
  weight_decay = float(cfg.opt.get('weight_decay', 0.0))
  if weight_decay < 0:
    weight_decay = 2.0 ** weight_decay
    with open_dict(cfg.opt):
      cfg.opt.weight_decay = weight_decay
  return weight_decay


def _parse_optimizer_shorthand_value(value: str):
  lowered = value.lower()
  if lowered == 'true':
    return True
  if lowered == 'false':
    return False
  if lowered in {'none', 'null'}:
    return None
  try:
    number = float(value)
  except ValueError:
    return value
  if number.is_integer() and all(char not in value.lower() for char in ('.', 'e')):
    return int(number)
  return number


def _resolve_optimizer_name_shorthand(cfg: DictConfig) -> None:
  """Parse optimizer-name suffixes like ``muon|lr:4e-2``.

  The referenced optimizer sweeps use ``opt.name`` to select both the optimizer
  family and an optimizer-specific global LR multiplier. We fold that multiplier
  into ``opt.lr_global_mult`` here, then strip ``opt.name`` back to the true
  optimizer name so the rest of the training code does not need to know about
  the shorthand syntax.
  """
  if "opt" not in cfg or "name" not in cfg.opt:
    return

  name = str(cfg.opt.name)
  if '|' not in name:
    return

  base_name, *fields = name.split('|')
  with open_dict(cfg.opt):
    cfg.opt.name = base_name
    lr_global_mult = float(cfg.opt.get('lr_global_mult', 1.0))
    for field in fields:
      if not field:
        continue
      if ':' not in field:
        raise ValueError(f"Malformed optimizer shorthand field '{field}' in opt.name={name!r}")
      key, raw_value = field.split(':', 1)
      value = _parse_optimizer_shorthand_value(raw_value)
      if key == 'lr':
        parsed_lr_mult = float(value)
        if parsed_lr_mult < 0:
          parsed_lr_mult = 2.0 ** parsed_lr_mult
        lr_global_mult *= parsed_lr_mult
      else:
        cfg.opt[key] = value
    cfg.opt.lr_global_mult = lr_global_mult


def _apply_global_lr_multiplier(cfg: DictConfig) -> None:
  if "opt" not in cfg:
    return
  lr_global_mult = float(cfg.opt.get('lr_global_mult', 1.0))
  if lr_global_mult == 1.0:
    return
  with open_dict(cfg.opt):
    cfg.opt.lr = float(cfg.opt.lr) * lr_global_mult
    # Make config resolution idempotent. After this point cfg.opt.lr is the
    # effective global LR, and per-parameter cfg.opt.lr_mult is still separate.
    cfg.opt.lr_global_mult = 1.0


def _resolve_negative_multiplier_value(value):
  if value is None:
    return None
  if isinstance(value, DictConfig):
    with open_dict(value):
      for key in list(value.keys()):
        value[key] = _resolve_negative_multiplier_value(value[key])
    return value
  if isinstance(value, dict):
    return {key: _resolve_negative_multiplier_value(item) for key, item in value.items()}
  if isinstance(value, ListConfig):
    for idx in range(len(value)):
      value[idx] = _resolve_negative_multiplier_value(value[idx])
    return value
  if isinstance(value, list):
    return [_resolve_negative_multiplier_value(item) for item in value]
  if isinstance(value, tuple):
    return tuple(_resolve_negative_multiplier_value(item) for item in value)
  try:
    scalar = float(value)
  except (TypeError, ValueError):
    return value
  if scalar < 0:
    return 2.0 ** scalar
  return value


def resolve_negative_multiplier_shorthand(cfg: DictConfig) -> None:
  """Parse negative ``*_mult`` config values as powers of two.

  This mirrors ``opt.lr=-x -> 2**(-x)`` and applies recursively to dict-valued
  multiplier fields such as ``model.init_mult`` and ``opt.lr_mult``.
  """
  if isinstance(cfg, DictConfig):
    with open_dict(cfg):
      for key in list(cfg.keys()):
        value = cfg[key]
        if str(key).endswith("_mult"):
          cfg[key] = _resolve_negative_multiplier_value(value)
        elif isinstance(value, (DictConfig, ListConfig)):
          resolve_negative_multiplier_shorthand(value)
    return
  if isinstance(cfg, ListConfig):
    for item in cfg:
      if isinstance(item, (DictConfig, ListConfig)):
        resolve_negative_multiplier_shorthand(item)


def _resolve_resnet_fixed_image_shape(cfg: DictConfig) -> None:
  """ResNet currently supports fixed 32x32 CIFAR images only."""
  if str(cfg.get("arch", "")) != "resnet" or "model" not in cfg:
    return

  with open_dict(cfg.model):
    cfg.model.S = RESNET_SEQUENCE_LENGTH
    cfg.model.base_S = RESNET_SEQUENCE_LENGTH


def resolve_config_shorthands(cfg: DictConfig) -> None:
  """Resolve user-facing numeric shorthands in-place before use/logging."""
  resolve_negative_multiplier_shorthand(cfg)
  _resolve_optimizer_name_shorthand(cfg)
  _resolve_resnet_fixed_image_shape(cfg)
  if isinstance(cfg, DictConfig) and "opt" in cfg and "lr" in cfg.opt:
    _resolve_learning_rate(cfg)
    _apply_global_lr_multiplier(cfg)
  if isinstance(cfg, DictConfig) and "opt" in cfg and "weight_decay" in cfg.opt:
    _resolve_weight_decay(cfg)


def _resolve_sequence_batch_size(cfg: DictConfig) -> int:
  batch_size = cfg.opt.get('B')
  if batch_size is not None:
    return int(batch_size)

  token_batch_size = cfg.opt.get('B_tok')
  if token_batch_size is None:
    raise ValueError('opt.B or opt.B_tok must be set')

  seq_len = int(cfg.model.S)
  resolved_batch_size = int(token_batch_size) // seq_len
  if resolved_batch_size < 1:
    raise ValueError(
        f'opt.B_tok={token_batch_size} is smaller than model.S={seq_len}; '
        'cannot form a non-empty sequence batch'
    )

  with open_dict(cfg.opt):
    cfg.opt.B = resolved_batch_size
  return resolved_batch_size


def _resolve_num_train_steps(cfg: DictConfig, tokens_per_step: int) -> int:
  total_train_tokens = cfg.get('T')
  if total_train_tokens is not None:
    num_steps = int(total_train_tokens) // int(tokens_per_step)
  else:
    configured_steps = cfg.get('step')
    if configured_steps is None:
      raise ValueError('Either top-level T or step must be set')
    num_steps = int(configured_steps)

  if num_steps < 1:
    raise ValueError(f'Number of training steps must be positive, got {num_steps}')
  return num_steps


def _resolve_num_eval_steps(
    cfg: DictConfig,
    tokens_per_step: int,
    *,
    batch_size: int | None = None,
    task: str | None = None,
) -> int:
  eval_sequences = cfg.get('T_eval_seq')
  if eval_sequences is None and task is not None:
    eval_sequences = data.eval_examples_for_task(task)
  if eval_sequences is not None:
    if batch_size is None:
      raise ValueError('batch_size is required when resolving sequence-count eval')
    num_steps = (int(eval_sequences) + int(batch_size) - 1) // int(batch_size)
    return max(num_steps, 1)

  total_eval_tokens = cfg.get('T_eval')
  if total_eval_tokens is None:
    return 1
  num_steps = (int(total_eval_tokens) + int(tokens_per_step) - 1) // int(tokens_per_step)
  return max(num_steps, 1)


def _resolve_warmup_steps(cfg: DictConfig, tokens_per_step: int) -> int:
  warmup_tokens = cfg.opt.get('warmup_tokens')
  if warmup_tokens is None:
    return int(cfg.opt.get('warmup_steps', 0))
  if int(warmup_tokens) < 0:
    raise ValueError(f'opt.warmup_tokens must be nonnegative, got {warmup_tokens}')
  warmup_steps = int(warmup_tokens) // int(tokens_per_step)
  with open_dict(cfg.opt):
    cfg.opt.warmup_steps = warmup_steps
  return warmup_steps


def _count_params(params) -> int:
  return sum(prod(p.shape) for p in jax.tree_util.tree_leaves(params))


def _estimate_flops_per_token(cfg: DictConfig, params, format_param_path) -> int:
  """Estimate training FLOPs per token using the 6N rule.

  Scan depth is already present in the parameter tree. The only tied reuse not
  counted by N is the outer looped-transformer scan, which reuses blocks.*.
  """
  loops = max(int(cfg.model.get('loops', 1)), 1)
  if loops == 1:
    return 6 * _count_params(params)

  block_params = 0
  non_block_params = 0

  def visit(path, leaf):
    nonlocal block_params, non_block_params
    param_count = prod(leaf.shape)
    name = format_param_path(path)
    if name.startswith('blocks.'):
      block_params += param_count
    else:
      non_block_params += param_count
    return None

  jax.tree_util.tree_map_with_path(visit, params)
  return 6 * (non_block_params + loops * block_params)


def _wandb_service_wait_seconds(cfg: DictConfig) -> float:
  wait = cfg.get('wandb_service_wait')
  if wait is None:
    wait = os.environ.get('WANDB__SERVICE_WAIT', os.environ.get('WANDB_SERVICE_WAIT', 300))
  return float(wait)


def _wandb_setting_matches_service_wait(settings, service_wait: float) -> bool:
  for attr in ('x_service_wait', '_service_wait'):
    value = getattr(settings, attr, None)
    if value is None:
      continue
    try:
      if float(value) == float(service_wait):
        return True
    except (TypeError, ValueError):
      continue
  return False


def _set_wandb_service_wait_env(service_wait: float) -> None:
  # W&B's Python setting name has changed across releases; the service process
  # ultimately receives os.environ, so set both spellings as a release-agnostic
  # fallback in addition to passing a Settings object to wandb.init.
  wait = str(float(service_wait))
  os.environ['WANDB__SERVICE_WAIT'] = wait
  os.environ['WANDB_SERVICE_WAIT'] = wait


def _wandb_settings(service_wait: float):
  # W&B has renamed this internal setting across releases. Try the current
  # public-ish name first, then the older underscore form used in older stacks.
  for kwargs in (
      {'x_service_wait': service_wait, 'init_timeout': service_wait},
      {'_service_wait': service_wait, 'init_timeout': service_wait},
      {'x_service_wait': service_wait},
      {'_service_wait': service_wait},
  ):
    try:
      settings = wandb.Settings(**kwargs)
    except (TypeError, ValueError):
      continue
    if _wandb_setting_matches_service_wait(settings, service_wait):
      return settings

  try:
    settings = wandb.Settings(init_timeout=service_wait)
  except (TypeError, ValueError):
    try:
      settings = wandb.Settings()
    except (TypeError, ValueError):
      return None

  for key in ('x_service_wait', '_service_wait'):
    try:
      settings.update_from_dict({key: service_wait})
    except (AttributeError, TypeError, ValueError):
      pass
    if _wandb_setting_matches_service_wait(settings, service_wait):
      return settings
    try:
      setattr(settings, key, service_wait)
    except (AttributeError, TypeError, ValueError):
      pass
    if _wandb_setting_matches_service_wait(settings, service_wait):
      return settings
  return None


def _wandb_init_retries(cfg: DictConfig) -> int:
  return max(int(cfg.get('wandb_init_retries', 2)), 0)


def _wandb_init_retry_sleep_seconds(cfg: DictConfig) -> float:
  return max(float(cfg.get('wandb_init_retry_sleep', 10.0)), 0.0)


def _is_wandb_service_startup_error(exc: BaseException) -> bool:
  """Recognize transient W&B service-launch failures without masking auth bugs."""
  seen = set()
  current: BaseException | None = exc
  while current is not None and id(current) not in seen:
    seen.add(id(current))
    name = type(current).__name__
    message = str(current)
    if (
        name == 'ServicePollForTokenError'
        or 'Failed to read port info' in message
        or 'poll_for_token' in message
    ):
      return True
    current = current.__cause__ or current.__context__
  return False


def _reset_wandb_after_failed_init() -> None:
  # A failed init may leave W&B's module-level service object in a bad state.
  # teardown() is available in recent W&B versions; finish() is a harmless
  # fallback for older versions or partially-created runs.
  for cleanup in (getattr(wandb, 'teardown', None), getattr(wandb, 'finish', None)):
    if cleanup is None:
      continue
    try:
      cleanup()
      return
    except Exception:
      pass


def _init_wandb_with_retries(cfg: DictConfig, init_kwargs: dict) -> None:
  attempts = 1 + _wandb_init_retries(cfg)
  sleep_seconds = _wandb_init_retry_sleep_seconds(cfg)
  for attempt in range(1, attempts + 1):
    try:
      wandb.init(**init_kwargs)
      return
    except Exception as exc:
      if not _is_wandb_service_startup_error(exc) or attempt == attempts:
        raise
      print(
          f"wandb.init service startup failed on attempt {attempt}/{attempts}; "
          f"retrying in {sleep_seconds:g}s."
      )
      _reset_wandb_after_failed_init()
      if sleep_seconds > 0:
        time.sleep(sleep_seconds)


@nnx.jit
def eval_features_and_logits(features, logits, prev_features, prev_logits):
  delta_features = features - prev_features
  delta_logits = logits - prev_logits
  return {'h': jnp.sqrt(jnp.mean(features**2)), 'dh': jnp.sqrt(jnp.mean(delta_features**2)),
          'f': jnp.sqrt(jnp.mean(logits**2)), 'df': jnp.sqrt(jnp.mean(delta_logits**2))}

def train_and_evaluate(cfg: DictConfig):
  quiet = bool(cfg.get('quiet', False))
  resolve_config_shorthands(cfg)
  batch_size = _resolve_sequence_batch_size(cfg)
  tokens_per_step = batch_size * cfg.model.S
  _resolve_warmup_steps(cfg, tokens_per_step)
  B_eval = batch_size; tokens_per_step_eval = B_eval * cfg.model.S
  task = configure_model_for_task(cfg)
  loader_kwargs = {}
  if cfg.arch == 'resnet' and task in {'cifar5m', 'cifar5m_y', 'cifar5m_mse'}:
    loader_kwargs['image_shape'] = (RESNET_IMAGE_SIZE, RESNET_IMAGE_SIZE)
  if task in {'signal_ar', 'particle'}:
    loader_kwargs = {
        'noise_std': float(cfg.get('noise_std', 0.0)),
    }
    if task == 'particle':
      loader_kwargs['particle_rbf_time_scale'] = float(
          cfg.get('particle_rbf_time_scale', 1.0 / 8.0)
      )
      loader_kwargs['particle_damping'] = float(cfg.get('particle_damping', 4.0))
  elif task == 'kernel_synth':
    loader_kwargs = {
        'noise_std': float(cfg.get('noise_std', 0.0)),
        'kernel_synth_tau': float(cfg.get('kernel_synth_tau', 64.0 / 1024.0)),
    }
    if cfg.get('min_period') is not None:
      loader_kwargs['min_period'] = float(cfg.min_period)
  get_batch_train, total_train_tokens = data.make_loader(
      cfg.ds_path,
      cfg.model.S,
      batch_size,
      'train',
      cfg.seed if cfg.shuffle else None,
      **loader_kwargs,
  )
  get_batch_test, total_test_tokens = data.make_loader(
      cfg.ds_path,
      cfg.model.S,
      B_eval,
      'test',
      None,
      **loader_kwargs,
  )
  num_train_steps = _resolve_num_train_steps(cfg, tokens_per_step)
  num_valid_steps = _resolve_num_eval_steps(
      cfg,
      tokens_per_step_eval,
      batch_size=B_eval,
      task=task,
  )

  if os.path.exists(f'{cfg.ds_path}/meta.pkl'):
    # find vocab size
    with open(f'{cfg.ds_path}/meta.pkl', 'rb') as f:
      meta = pickle.load(f)
      cfg.model.V = int(jnp.ceil(meta['vocab_size'] / 32)) * 32
  elif task in {'cifar5m', 'cifar5m_y', 'cifar5m_mse'}:
    cfg.model.V = 256

  # model
  mesh = Mesh(mesh_utils.create_device_mesh((jax.device_count(),)), ('data',))
  # Create the model
  if cfg.arch == 'transformer':
    arch_module = transformer
  elif cfg.arch == 'lin_transformer':
    arch_module = lin_transformer
  elif cfg.arch == 'mlp_mixer':
    arch_module = mlp_mixer
  elif cfg.arch == 'monarch_transformer':
    arch_module = monarch_transformer
  elif cfg.arch == 'gated_delta_net':
    arch_module = gated_delta_net
  elif cfg.arch == 'delta_net':
    arch_module = gated_delta_net.delta_net
  elif cfg.arch == 'decay_delta_net':
    arch_module = gated_delta_net.decay_delta_net
  elif cfg.arch == 'gru':
    arch_module = gru
  elif cfg.arch == 'resnet':
    arch_module = resnet
  elif cfg.arch == 'rnn':
    arch_module = rnn
  elif cfg.arch == 'mlp':
    arch_module = mlp
  else:
    raise ValueError(f'Unknown model type: {cfg.arch}')
  create_model_fn = arch_module.create_sharded_model

  init_mult = cfg.model.get('init_mult')
  model = create_model_fn(cfg.model, mesh, cfg.seed, init_mult=init_mult)
  graphdef, params_template, residual_state = nnx.split(model, nnx.Param, ...)
  num_params = _count_params(params_template)
  flops_per_token = _estimate_flops_per_token(cfg, params_template, arch_module.format_param_path)
  flops_per_step = flops_per_token * tokens_per_step
  if not quiet:
    print(f'Number of parameters: {num_params:.2g}')
    print(f'FLOPs per step: {flops_per_step:.2g}')

  data_sharding = NamedSharding(mesh, P('data'))

  schedule_fn = utils.get_scheduler(
      cfg.opt.schedule,
      cfg.opt.decay_frac,
      cfg.opt.warmup_steps,
      num_train_steps
  )

  lr_multipliers = cfg.opt.get('lr_mult')
  eps_multipliers = cfg.opt.get('eps_mult')
  ns_eps_multipliers = cfg.opt.get('ns_eps_mult')
  force_param_transforms = cfg.opt.name == 'muon_adam'
  if lr_multipliers is None and eps_multipliers is None and ns_eps_multipliers is None and not force_param_transforms:
    tx = _make_optimizer_transform(cfg, schedule_fn, 1.0)
  else:
    all_names = set(lr_multipliers.keys()) if lr_multipliers is not None else set()
    if eps_multipliers is not None:
      all_names.update(eps_multipliers.keys())
    if ns_eps_multipliers is not None:
      all_names.update(ns_eps_multipliers.keys())
    if force_param_transforms:
      def collect_name(path, _):
        all_names.add(arch_module.format_param_path(path))
        return None
      jax.tree_util.tree_map_with_path(collect_name, params_template)
    transforms = {
      '__default__': _make_optimizer_transform(
          cfg,
          schedule_fn,
          1.0,
          eps=None,
          ns_eps=None,
          param_name=None,
      ),
    }
    for name in sorted(all_names):
      lr_scale = lr_multipliers.get(name, 1.0) if lr_multipliers is not None else 1.0
      eps_scale = eps_multipliers.get(name, None) if eps_multipliers is not None else None
      eps = None if eps_scale is None else cfg.opt.eps * eps_scale
      ns_eps_scale = ns_eps_multipliers.get(name, None) if ns_eps_multipliers is not None else None
      if ns_eps_scale is None:
        ns_eps = None
      else:
        ns_eps = cfg.opt.get('ns_eps', 1e-8) * ns_eps_scale
      transforms[str(name)] = _make_optimizer_transform(
          cfg,
          schedule_fn,
          lr_scale,
          eps=eps,
          ns_eps=ns_eps,
          param_name=str(name),
      )
    def label_fn(path, _):
      name = arch_module.format_param_path(path)
      return name if name in transforms else '__default__'
    labels = jax.tree_util.tree_map_with_path(label_fn, params_template)
    tx = optax.multi_transform(transforms, labels)

  optimizer = nnx.Optimizer(model, tx)

  get_in_out = partial(data.get_in_out, task=task, input_dim=cfg.model.get('input_dim'))
  loss_fn = optax.l2_loss if task in {'regression'} | CONTINUOUS_SIGNAL_TASKS else optax.softmax_cross_entropy_with_integer_labels

  def compute_batch_loss(model, batch):
    x, y, weights = get_in_out(batch)
    if task in CLASSIFICATION_TASKS and hasattr(model, 'get_classification_logits'):
      logits = model.get_classification_logits(x)
    else:
      logits = model(x)
    losses = jnp.square(logits - y) if task in MASKED_MSE_TASKS else loss_fn(logits, y)
    if task in {'signal_ar', 'particle', 'kernel_synth'}:
      return jnp.sum(losses * weights) / weights.sum()
    if task in {'regression'} | CONTINUOUS_SIGNAL_TASKS:
      return jnp.mean(losses)
    if task in CLASSIFICATION_TASKS:
      return jnp.mean(losses)
    if task in MASKED_MSE_TASKS:
      return jnp.sum(losses * weights) / weights.sum()
    mean_loss = jnp.sum(losses * weights) / weights.sum()
    return mean_loss

  @nnx.jit
  def batch_loss_fn(model, batch):
    return compute_batch_loss(model, batch)

  @nnx.jit
  def loss_and_grad(model, batch):
      return nnx.value_and_grad(batch_loss_fn)(model, batch)

  @nnx.jit
  def train_step(optimizer, batch):
      loss, grads = loss_and_grad(optimizer.model, batch)
      optimizer.update(grads)
      return {'train_loss': loss}

  def eval_step(param, dataset):
    eval_model = nnx.merge(graphdef, param, residual_state)
    losses = [batch_loss_fn(eval_model, dataset[i]) for i in range(dataset.shape[0])]
    return {'test_loss': jnp.mean(jnp.stack(losses))}

  with mesh:
    ds_valid = jnp.stack([jax.device_put(next(get_batch_test), data_sharding) for i in range(num_valid_steps)])

  # start wandb
  if cfg.wandb_project is not None:
    config_source = cfg.get('_wandb_config', cfg)
    config = utils.flatten_dict(config_source)
    config['num_params'] = num_params
    config['flops_per_token'] = flops_per_token
    config['flops_per_step'] = flops_per_step
    config = {k.split('/')[-1]: v for k, v in config.items()}
    init_kwargs = {
        'project': cfg.wandb_project,
        'config': config,
        'mode': cfg.wandb_mode,
        'tags': [cfg.wandb_tag],
    }
    service_wait = _wandb_service_wait_seconds(cfg)
    _set_wandb_service_wait_env(service_wait)
    settings = _wandb_settings(service_wait)
    if settings is not None:
      init_kwargs['settings'] = settings
    _init_wandb_with_retries(cfg, init_kwargs)

  # training loop
  pending_train_metrics = None
  pending_eval_metrics = None
  tau = 0
  prev_features = None
  prev_logits = None
  pbar = tqdm(range(num_train_steps), disable=quiet)
  
  eval_steps = set(
      [int(i) for i in jnp.linspace(0, num_train_steps-1, cfg.num_evals//2)] + 
      [int(i) for i in jnp.geomspace(1, num_train_steps-1, cfg.num_evals//2)]
  )
  eval_steps.add(0)

  with mesh:
    for step in pbar:
      lr_t = cfg.opt.lr * schedule_fn(step)
      tokens_seen = step*tokens_per_step
      compute_spent = flops_per_token * tokens_seen
      if pending_eval_metrics is not None:
        if cfg.wandb_project is not None: wandb.log(pending_eval_metrics)
        pending_eval_metrics = None

      # eval step at linearly spaced intervals
      if step in eval_steps or ((step+1) == num_train_steps):
        _, params, _ = nnx.split(model, nnx.Param, ...)

        pending_eval_metrics = eval_step(params, ds_valid)
        eval_x = get_in_out(ds_valid[0])[0]
        extra_activation_metrics = {}
        if task in CLASSIFICATION_TASKS and hasattr(model, 'get_features_classification_logits_and_metrics'):
          features, logits, extra_activation_metrics = model.get_features_classification_logits_and_metrics(eval_x)
        elif hasattr(model, 'get_features_logits_and_metrics'):
          features, logits, extra_activation_metrics = model.get_features_logits_and_metrics(eval_x)
        else:
          features, logits = model.get_features_and_logits(eval_x)
        if prev_features is not None and prev_logits is not None:
          pending_feature_metrics = eval_features_and_logits(features, logits, prev_features, prev_logits)
        else:
          pending_feature_metrics = {'h': jnp.sqrt(jnp.mean(features**2)), 'f': jnp.sqrt(jnp.mean(logits**2))}
        pending_feature_metrics |= extra_activation_metrics
        pending_eval_metrics |= pending_feature_metrics
        prev_features = features
        prev_logits = logits
        pending_eval_metrics |= {
            'step': step,
            'tokens': tokens_seen,
            'compute': compute_spent,
            'flops_per_step': flops_per_step,
            'tau': tau,
            'lr': lr_t,
        }

      # training step
      batch = jax.device_put(next(get_batch_train), data_sharding)
      train_metrics = train_step(optimizer, batch)
      train_metrics |= {'step': step, 'tokens': tokens_seen,
                        'compute': compute_spent,
                        'flops_per_step': flops_per_step,
                        'tau': tau, 'lr': lr_t}
      tau += lr_t

      # async logging
      if pending_train_metrics is not None:
        pbar.set_postfix_str(f'L={pending_train_metrics["train_loss"]:.2f}')
      pending_train_metrics = train_metrics

  if cfg.wandb_project is not None:
      wandb.log(pending_eval_metrics)
      wandb.finish()
  return pending_eval_metrics
