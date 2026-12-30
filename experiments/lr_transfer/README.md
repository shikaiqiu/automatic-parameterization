# Learning-rate transfer on a GPU

Learning-rate sweeps for the transfer figures of the paper. Each script trains all learning rates and
seeds of one configuration in parallel with `jax.vmap`, once with fixed hyperparameters (`sp`) and once with AutoP's
rule applied from the smallest size (`autop`), and writes one JSON file per size. A sweep takes from under a minute
to half an hour on one GPU.

| Script | Model | Size |
|:-------|:------|:-----|
| `hf_width.py` | one block of a HuggingFace Flax model: GPT-2, GPT-Neo, GPT-J, OPT, LLaMA, Mistral, Gemma, BLOOM, XGLM, and BERT, RoBERTa, ELECTRA as causal language models (`hf_extra.py`); ViT on CIFAR-10 | width |
| `opt_width.py` | the two-block transformer of `../transformer_optimizers` with an Optax optimizer, or with a matrix optimizer on its hidden matrices: Shampoo, SOAP, NorMuon, Hyperball around Adam or Muon (`../transformer_optimizers/matrix_opts.py`) | width |
| `opt_batch.py` | the same transformer at a fixed number of training sequences | batch size |
| `sizes.py` | the experiments in `models.py` | see below |
| `picodo_batch.py` | the paper's three-block transformer on OpenWebText, through picodo's own model, optimizer and data code | batch size, 16 to 512 |
| `picodo_size.py` | the paper's models through picodo's own code in short runs: a looped transformer, linear attention on image pixels, and any other size picodo scales | recurrences, context length, width, depth |
| `picodo_accum.py` | one run of the same code with the gradient accumulated over parts of the batch, for widths whose batch does not fit on one GPU | a single learning rate |
| `joint.py` | the transformer of `models.py` with a branch multiplier, Adam with its moment rates as hyperparameters | width, depth and batch size together |

`models.py` defines the following experiments, each with its own model and dataset:

| Name | Model | Size |
|:-----|:------|:-----|
| `gru`, `ssm` | a GRU or a selective state space model reading MNIST pixel by pixel | sequence length |
| `setsize` | a set network with sum pooling on points sampled from MNIST digits | set size |
| `widthheads` | transformer with a fixed head dimension | number of heads (width = 16 × heads) |
| `depth` | transformer with a branch multiplier | number of blocks |
| `cnndepth`, `cnnwidth` | residual convolutional network on CIFAR-10 | number of blocks, channels |
| `resolution` | MLP on flattened MNIST | input dimension |
| `cnnres` | convolutional network with a dense readout on MNIST | image side |
| `headdim`, `mlp`, `gruwidth`, `bottleneck`, `heads`, `kernel`, `context` | further sizes, with weaker or no effect | |

## Data

- `$OPEN_DATA` (default `~/data/open`): `train.bin` and `val.bin`, character-level text, as in
  `../transformer_optimizers`.
- `$MNIST_DIR` (default `~/datasets/MNIST/raw`): the four raw idx files.
- `$CIFAR_DIR` (default `~/datasets/cifar-10-batches-py`).

## Usage

Run from this folder with the repository root on `PYTHONPATH`. Solve for the rule first (CPU, seconds to minutes),
then sweep each size on a GPU. The `picodo_*.py` scripts need the dependencies of the paper's training code
(`pip install -e ".[paper]"`, with a GPU build of JAX 0.6.2).

```shell
# another size: sequence length of a GRU
python sizes.py solve gru adam
for S in 49 196 784 3136; do python sizes.py train gru $S adam out/gru_$S.json; done
python summary.py 'out/gru_*.json'

# HuggingFace model over the width: tune the init multiplier at width 64, then scale up
python hf_solve.py gpt2 answers
for m in 0.5 1 2 4 8; do INIT_MULT=$m python hf_width.py gpt2 64 answers out/gpt2_m${m}_64.json; done
for D in 128 256 512 1024; do INIT_MULT=4 python hf_width.py gpt2 $D answers out/gpt2_$D.json; done

# Optax optimizer over the width and over the batch size
python ../transformer_optimizers/solve.py width answers/lion.json lion
for D in 64 128 256 512 1024; do python opt_width.py lion $D answers out/lion_$D.json; done
python ../transformer_optimizers/solve.py batch answers/batch_adam.json adam
for B in 1 2 4 8 16; do ANCHOR=1 RATE_MULT=0.0625 python opt_batch.py adam $B answers out/batch_adam_$B.json; done
```

`picodo_batch.py` reruns the batch-size sweeps of the paper's larger experiments with picodo's training code in a
compiled loop (it matches picodo's own loop to four digits on a short run and is far faster per run):

```bash
A="T=99876864 model.D=128 model.L=3 opt.b1=0.997 opt.b2=0.999 opt.base_B=16 opt.lr=1 opt.warmup_tokens=2097152"
OPEN_DATA=/data/open python picodo_batch.py solve out/mults_adam.json opt.weight_decay=-13 opt.B=32 $A "opt.name='adam|lr:1e-3'"
for B in 16 32 64 128 256 512; do                       # the weight decay per step, 2^-19 to 2^-10
  OPEN_DATA=/data/open python picodo_batch.py out/wd_${B}_sp.json - wd -6:3 2 opt.weight_decay=-13 opt.B=$B $A "opt.name='adam|lr:1e-3'"
  OPEN_DATA=/data/open python picodo_batch.py out/wd_${B}_autop.json out/mults_adam.json wd -6:3 2 opt.weight_decay=-13 opt.B=$B $A "opt.name='adam|lr:1e-3'"
done
```

The other hyperparameters are swept the same way (`lr`, `b1`, `b2` in place of `wd`). `picodo_accum.py` runs one
learning rate of picodo's code at a width whose batch does not fit on a GPU, with the gradient accumulated over equal
parts of the batch (at width 128 it reproduces the paper's AdaMuon run to 0.001 in test loss).

`joint.py` scales three sizes of one program together. AutoP is solved once per size on the same program, and the
three rules multiply:

```bash
python joint.py solve out                         # joint_width.json, joint_depth.json, joint_batch.json
for rung in 0 1 2 3; do python joint.py train $rung out out/joint_$rung.json; done
```

The rungs are (width, depth, batch size) = (64, 2, 2), (128, 4, 4), (256, 8, 8), (512, 16, 16) at 64,000 training
sequences. The transformer has exact symmetries (a scale on a matrix in front of a normalization), so the batch-size
answer can come back in a form that moves the initialization: the same rule in its usual form (learning rates
B^(1/2), epsilons B^(-1/2), moment rates B) also satisfies the condition, which `check` confirms.


Three more arms and sweeps use the same scripts. `TABLE=mup python hf_width.py ...` replaces AutoP's answer by muP's
table applied to the code as written, which differs in the key projections. `HYPER=gamma BASE_LR=-8 python sizes.py
train depth ...` sweeps a scalar multiplier of an experiment (a branch multiplier `gamma`, a recurrence's update rate
`m`) at a fixed learning rate instead of the learning rate. `POOL=4096 python opt_batch.py ...` trains on a fixed pool
of sequences, several epochs over a small training set, where the weight decay has an optimum.

The batch-size rules describe training below the critical batch size, where minibatch noise limits the learning
rate. The commands above start from `B = 1` with the rates `1 - beta` at 1/16 of Optax's defaults, so that the rule
gives the defaults at `B = 16`. At larger batch sizes the scaled learning rate reaches the largest stable one and the
loss increases under both rules. To sweep another hyperparameter around its base value, set `HYPER` and the base
learning rate:

```shell
for B in 1 2 4 8 16; do
  ANCHOR=1 RATE_MULT=0.0625 BASE=wd=0.025 HYPER=r1 BASE_LR=-11 python opt_batch.py adamw $B answers out/adamw_r1_$B.json 64000 4 -5:4
done
```

Matrix optimizers use the same scripts with the names `shampoo`, `soap`, `normuon`, `adamh` and `muonh`:

```shell
python ../transformer_optimizers/solve.py width answers/normuon.json normuon
for D in 64 128 256 512; do python opt_width.py normuon $D answers out/normuon_$D.json; done
```

Shampoo and SOAP recompute their eigendecompositions every `REFRESH_EVERY` steps (10), and the epsilon of their
hidden matrices is set with `SHAMPOO_EPS` (1e-6) and `SOAP_EPS` (1e-8). SOAP transfers the learning rate only with
an epsilon large enough to matter, e.g., `SOAP_EPS=1e-3`. For Hyperball, no exponents satisfy maximal balance
exactly and `solve.py` does not settle, so `../transformer_optimizers/hyperball_rule.py` writes the rule and
verifies it with `autop.check`:

```shell
python ../transformer_optimizers/solve.py width answers/adam.json adam
python ../transformer_optimizers/hyperball_rule.py adamh answers/adam.json answers/adamh.json
```

`gpud.py` is a small job daemon for running many sweeps on several GPUs: `python gpud.py 0,1,2,3` runs the commands
found as files in `queue/todo`, one per free GPU.
