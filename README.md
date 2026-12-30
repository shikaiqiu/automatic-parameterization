# AutoP: Automatic Parameterization

This repository contains the code for the paper [*Scaling General Architectures and Optimizers with Automatic
Parameterization*](https://arxiv.org/abs/2612.46437) (NeurIPS 2026) by Shikai Qiu, Martin Marek, Zixi Chen, Andres
Potapczynski, and Andrew Gordon Wilson.

<p align="center">
  <img src="./assets/autop.png" alt="Overview of AutoP" width="820">
</p>

AutoP is a library for deriving hyperparameter scaling rules automatically. Given a training program written in
JAX, it determines how the initialization, learning rate, and other hyperparameters should scale with width,
depth, context length, batch size, or any other size in the program. It provides:

(1) Scaling rules for arbitrary architectures and optimizers, computed directly from the training code; <br>
(2) Diagnostics for an existing parameterization, showing which quantities vanish or blow up with scale; <br>
(3) A single principle, maximal balance, that unifies µP, Depth-µP, CompleteP, and the SDE scaling rules for batch
size.

## Installation

```shell
git clone https://github.com/shikaiqiu/automatic-parameterization && cd automatic-parameterization
pip install -e .                 # core library (JAX, NumPy, SciPy)
pip install -e ".[examples]"     # also installs optax, Flax, and transformers for the examples
pip install -e ".[paper]"        # dependencies of the paper's training code in picodo/ (JAX 0.6.2, Flax 0.10.7)
```

AutoP runs on CPU and GPU. It was tested with JAX 0.6.2, 0.10.2 and 0.12.2 (the last on CPU), and it requires
`jax<0.13` because later releases are untested. The HuggingFace examples use the Flax models, which require
`transformers<5`.

## Features

* Solves for the scaling exponent of every hyperparameter, including per-layer initialization scales, learning
  rates, weight decay, Adam's epsilon and betas, multipliers, and clipping thresholds.
* Supports many scaling dimensions: width, depth, context length, number of heads, experts, loop iterations, or
  graph nodes, and batch size at a fixed data budget.
* Supports custom and Optax optimizers, e.g., SGD, Adam, AdamW, Muon, NorMuon, Shampoo, SOAP, Hyperball, Lion, LAMB,
  Adafactor, schedule-free AdamW, and sharpness-aware minimization.
* Works out of the box on all 35 Flax model families in HuggingFace Transformers.
* Detects the exact symmetries of the program and reports a range for exponents that are not uniquely determined.
* Raises an explicit error on unsupported operations instead of silently returning a wrong answer.

## Quick Start

1. **Solve for the scaling rule.** Define a function that builds the training program at a given size. The program
should run training and return the final loss.

```python
import jax, jax.numpy as jnp, numpy as np
from autop import autop, check

def program_at(sizes):
    n, keys = sizes["width"], jax.random.split(jax.random.PRNGKey(0), 5)
    params = {"W0": jax.random.normal(keys[0], (n, 8)), "W1": jax.random.normal(keys[1], (n, n)),
              "w": jax.random.normal(keys[2], (n,))}
    data = {"x": jax.random.normal(keys[3], (4, 8)), "y": jax.random.normal(keys[4], (4,))}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params}}

    def fn(params, data, hp):                   # the whole training program
        def loss(p):
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T)
            return jnp.mean((h @ p["w"] - data["y"]) ** 2)

        def adam(state, t):
            p, m, v = state
            g = jax.grad(loss)(p)
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
            v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
            return ({k: p[k] - hp["lr"][k] * m[k] / (jnp.sqrt(v[k]) + hp["eps"][k]) for k in p}, m, v), None

        zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
        (trained, _, _), _ = jax.lax.scan(adam, (params, zeros, zeros), jnp.arange(4))
        return loss(trained)

    return fn, (params, data, hp)

result = autop(program_at, base={"width": 64}, symbol="width")
print(result)
```
```
AutoP rule, n = width: meets every requirement
(1 answer, 2 exact symmetries)

  parameter   init     lr     eps
  W0          1        1      n^-1
  W1          n^-1/2   n^-1   n^-1
  w           n^-1     n^-1   1

  exact symmetries (fixed by the gauge), as shifts of the exponents:
    init W0 +1, init w -1, eps W0 -1, eps w +1, lr W0 +1, lr w -1
    init W1 +1, init w -1, eps W1 -1, eps w +1, lr W1 +1, lr w -1
```
Each entry is the power of the width `n` by which the hyperparameter scales, and `1` means that it does not scale.
The exponents are also in `result.exponents`, e.g., `result.exponents["hp:lr/W1"]` is `-1.0`. Here AutoP recovers µP
for Adam, including the scaling of epsilon, in about five seconds.

2. **Apply the rule at a larger size.**
```python
print(result.multipliers(16))                    # multiplier for each hyperparameter at 16x the base width
fn, (params, data, hp) = program_at({"width": 1024})
params, hp = result.apply(params, hp, 16)        # rescaled parameters and hyperparameters at width 1024
print(hp["lr"])
```
```
{'init:W0': 1.0, 'init:W1': 0.25, 'init:w': 0.0625, 'hp:eps/W0': 0.0625, 'hp:eps/W1': 0.0625, 'hp:eps/w': 1.0,
 'hp:lr/W0': 1.0, 'hp:lr/W1': 0.0625, 'hp:lr/w': 0.0625}
{'W0': np.float32(0.01), 'W1': np.float32(0.000625), 'w': np.float32(0.000625)}
```

3. **Check an existing parameterization.** `check` verifies a given set of exponents and reports the violations.
For example, lowering the exponent of the hidden-layer learning rate by 1/2 puts the network in the lazy regime:
```python
lazy = {**result.exponents, "hp:lr/W1": -1.5}
print(check(program_at, {"width": 64}, "width", lazy))
```
```
Check, n = width: 2 requirements missed

  requirement            off by   next to         where
  term:gt:dW:W1,max#0    n^-1/2   init:W1,max#0   demo.py:14:16 (loss)
  term:max:dW:W1,max#0   n^-1/2   init:W1,max#0   demo.py:14:16 (loss)

  max#0 is at demo.py:13:16 (loss)
```
The output shows that at the second ReLU, the update to `W1` is smaller than its initialization by a factor of
`width^-1/2`.

4. **Other scaling dimensions.** For batch size at a fixed number of training examples, AutoP recovers the SDE
scaling rules for Adam:
```shell
python -m autop.examples.batch_size
```
```
AutoP rule in the batch size B at a fixed number of examples: meets every requirement
  learning rate   B^1/2
  1 - beta1       B
  1 - beta2       B
  epsilon         B^-1/2
  initialization  1
```
For the depth of a residual network, only CompleteP satisfies the principle:
```shell
python -m autop.examples.depth
```
```
gamma ~ L^-0.5
  Check, n = depth: 2 requirements missed

    requirement             off by   next to          where
    term:gt:dW:W1,div#3     n^-1/2   div#3,init:W1    depth.py:42:42 (block)
    term:max:dW:W1,div#14   n^-1/2   div#14,init:W1   depth.py:42:42 (block)
    ...

gamma ~ L^-0.75
  Check, n = depth: 2 requirements missed
    ...

gamma ~ L^-1
  Check, n = depth: meets every requirement
```

5. **Off-the-shelf models and optimizers.** AutoP works directly with Optax optimizers and HuggingFace Flax models:
```shell
python -m autop.examples.hf gpt2             # scaling rule for the HuggingFace GPT-2
python -m autop.examples.hf_transfer gpt2    # learning rate sweep across widths using this rule
```

## Examples

Run each example with `python -m autop.examples.<name>`.

| Example | Description | Solve time (one CPU core) |
|:--------|:------------|:--------------------------|
| `mlp_width` | µP for a 3-layer MLP trained with Adam | seconds |
| `depth` | Depth scaling of a residual network: CompleteP vs. Depth-µP | seconds |
| `batch_size` | SDE scaling rules for Adam at a fixed data budget | seconds |
| `context` | Context length scaling for a selective state space model and rotary attention | ~20 seconds |
| `sam` | Sharpness-aware minimization with per-layer perturbation radii (µP²) | seconds |
| `lora` | LoRA fine-tuning, recovering the learning rate ratio of LoRA+ | seconds |
| `hf <model>` | Scaling rule for a HuggingFace Flax model | 40 seconds (GPT-2) to 10 minutes (Marian) |
| `hf_coord <model>` | Coordinate check of the rule across widths | as `hf` |
| `hf_transfer <model>` | Learning rate sweep across widths | as `hf` |

`experiments/` contains the scripts for additional experiments: Optax optimizers across width and batch size, AdamW
weight decay, a graph network with a growing number of nodes, a mixture of experts with a growing number of experts,
and the temperature of a contrastive loss across batch size. `experiments/lr_transfer` runs learning-rate sweeps on a
GPU for HuggingFace models, Optax optimizers, and other sizes such as sequence length, set size, and image resolution.

### Scaling rules found by AutoP

| Setting | Scaling dimension | Rule |
|:--------|:------------------|:-----|
| MLPs and transformers with SGD, Adam, Muon, Shampoo, SOAP | width | µP for each optimizer |
| Hyperball on the hidden matrices of a transformer | width | radius ∝ D^(1/2), learning rate ∝ D^(-1/2) |
| Residual networks and transformers | depth | Depth-µP or CompleteP, depending on the block structure |
| Looped transformers | recurrences | branch multiplier ∝ 1/R |
| Linear attention, state space models, GRU | context length | normalization by 1/S, step size ∝ 1/S |
| Transformer | heads at a fixed head dimension | µP, with the attention logits unchanged |
| Set network with sum pooling | set size | layer after the sum ∝ 1/N, equivalent to mean pooling |
| SGD, Adam, AdamW | batch size | SDE rules, e.g., Adam learning rate ∝ √B and 1 − β ∝ B |
| Muon, Lion, Adagrad, NovoGrad | batch size | learning rate ∝ B, B, B⁰, B^(3/2) |
| Graph network | nodes | message weights ∝ 1/N, equivalent to mean aggregation |
| Mixture of experts | experts | SGD learning rate ∝ E for the router and the experts |
| 35 HuggingFace model families | width | µP, with the attention scaling adapted to each implementation |

See [docs/RESULTS.md](docs/RESULTS.md) for the full list and the commands to reproduce each result.

## Documentation

* [User guide](docs/GUIDE.md)
* [Formulation of the principle](docs/FORMULATION.md)
* [Mathematical details](docs/MATH.md)
* [Full results](docs/RESULTS.md)

## Reproducing the Paper Experiments

Our experiments use a lightweight JAX training codebase forked from [picodo](https://github.com/martin-marek/picodo),
located in `picodo/`. Setting `scale=True` scales the hyperparameters from their base values using the exponents
found by AutoP (`picodo/autop_program.py`). The sweep configurations for each figure are in `picodo/sweeps`. To run
AutoP on the training programs used in the paper:

```shell
pip install -e ".[paper]"
python -m picodo.paper_programs
```

To train a model, e.g., the transformer at width 256 with hyperparameters scaled from width 128:

```shell
python -m picodo.main scale=true model.base_D=128 model.D=256 ds_path=/path/to/data wandb_mode=disabled
```

Here `ds_path` is a directory containing `train.bin` and `val.bin`, each a flat array of `uint8` character codes.
Runs log to Weights & Biases unless `wandb_mode=disabled` is set.

## Tests

```shell
python -m autop.rule_tests                   # 667 unit tests with hand-derived exponents
python -m autop.suite --verify --reject      # 155 programs with known scaling rules
python scripts/fuzz.py                       # randomly generated programs (see scripts/ for other axes)
```

## Repository Structure

- `autop/`: the library
- `picodo/`: training code for the paper experiments
- `experiments/`: scripts for additional experiments
- `scripts/`: fuzzers and numerical checks
- `docs/`: documentation

## Citation

Please cite this work as:

```bibtex
@inproceedings{qiu2026autop,
  title     = {Scaling General Architectures and Optimizers with Automatic Parameterization},
  author    = {Qiu, Shikai and Marek, Martin and Chen, Zixi and Potapczynski, Andres and Wilson, Andrew Gordon},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2612.46437}
}
```
