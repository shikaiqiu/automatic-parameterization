# What AutoP finds

The runs behind the claims of the README, with the commands that reproduce them. Times are on a 4-core CPU.

- [The paper's training programs](#the-papers-training-programs)
- [Examples](#examples)
- [HuggingFace's Flax models](#huggingfaces-flax-models)
- [Coordinate checks](#coordinate-checks)
- [Learning-rate transfer](#learning-rate-transfer)
- [Learning-rate transfer on a GPU](#learning-rate-transfer-on-a-gpu)
- [Optimizers over the batch size](#optimizers-over-the-batch-size)
- [A graph network over its number of nodes](#a-graph-network-over-its-number-of-nodes)
- [A mixture of experts over its number of experts](#a-mixture-of-experts-over-its-number-of-experts)
- [LoRA over its rank](#lora-over-its-rank)
- [AdamW's weight decay](#adamws-weight-decay)
- [A contrastive temperature over the batch size](#a-contrastive-temperature-over-the-batch-size)
- [optax's contrib optimizers](#optaxs-contrib-optimizers)
- [Readings against measured growth](#readings-against-measured-growth)
- [Validation in detail](#validation-in-detail)

## The paper's training programs

`python -m picodo.paper_programs` runs AutoP from scratch on the training programs of the paper's
experiments (its picodo models and optimizers, unchanged, at small sizes) and checks each answer against
the rule the paper uses: µP over the width for the transformer under Adam, SignSGD, AdaMuon and SGD and
for the Monarch, mixture-of-experts and ResNet models, CompleteP over the depth, a branch multiplier ~ 1/R
over a looped transformer's recurrences, and over the context µP along the MLP-Mixer's token axis and
linear attention's normalization by 1/S (`picodo/paper_programs.json` states each rule and its
exponents).

## Examples

`python -m autop.examples.mlp_width` runs the README's program, a 3-layer MLP trained with Adam written out
in plain JAX (seconds), and prints µP, with Adam's epsilon at the scale of the gradient's entries.
`python -m autop.examples.batch_size` scales the batch size of the same MLP at a fixed budget of
samples, with Adam written out in the program (seconds), and prints the rules of the SDE
analysis: the learning rate as `B^(1/2)`, the moment rates `1 - beta` as `B`, and epsilon as `B^(-1/2)`.
`python -m autop.examples.depth` checks a residual network's depth scalings with `check()` (seconds):
of the branch multipliers from `L^(-1/2)` (Depth-µP) to `L^(-1)` (CompleteP), only CompleteP meets the
principle, since below it each block's hidden layer is lazy, and `... depth solve` also solves from scratch.
`python -m autop.examples.context` scales the context length of two models in plain JAX (about 20 seconds):
a selective state space model (a Mamba-style recurrence), whose step multiplier scales as `S^(-1)` so
that the state remembers a fixed fraction of the sequence, and attention with rotary position
embeddings, whose RoPE scale grows as `S` (position interpolation), every other hyperparameter
unchanged. This assumes the longer sequences are the same data at a finer resolution: AutoP scales
the model for the data it is given.
`python -m autop.examples.sam` trains the MLP with sharpness-aware minimization, its gradient taken at
the parameters moved along their own gradient by a radius per layer (seconds): AutoP returns µP and
each radius as sqrt(fan_out/fan_in), so that every layer's perturbation is at the scale of its
weights, the condition of µP².
`python -m autop.examples.lora` finetunes a frozen MLP with a low-rank adapter `alpha B A` of a fixed
rank, A at random and B at zero, with Adam (seconds): AutoP returns A's learning rate as `1/n` and B's
as `1`, the ratio `n` of LoRA+ (Hayou et al., 2024).
Where the principle admits an interval, `autop()` reports the range spanned by the answers its search
reaches, extended along the line through two answers as far as every requirement holds.

## HuggingFace's Flax models

`python -m autop.examples.hf <model>` runs AutoP on one of HuggingFace's Flax models as the library ships it
(one block trained with Adam, its readout untied by the config except in BART's family and Whisper, which keep it
tied). It takes from under a minute to ten minutes on one CPU core and needs `transformers`. Its registry holds every model
family HuggingFace ships in Flax, 35 of them, and LLaMA with grouped-query attention. Each returns one answer,
and all but BlenderbotSmall and Marian one that meets every requirement: µP outside the attention, and inside
it what keeps the logits' learned part at order one for the way the model's code writes them. Where the logits
are divided by √d with separate Q, K and V (OPT, GPT-J, LLaMA with and without grouped-query attention,
Mistral, Gemma, RoFormer, XGLM, BERT, RoBERTa, XLM-RoBERTa, pre-LN RoBERTa, DistilBERT, ELECTRA, ALBERT,
BigBird, BART, mBART, Pegasus, Blenderbot, Whisper, ViT, BEiT, DINOv2, CLIP, Wav2Vec2), µP's logits over d
need n^(-1/2) more on q·k, and AutoP puts it on the key projection (initialization n^(-1), rate n^(-3/2)).
Where they are not scaled (GPT-Neo, whose code multiplies the query by √d against Flax's division by it, T5,
mT5 and LongT5), the key takes µP's whole n^(-1) (initialization n^(-3/2), rate n^(-2)). Where Q, K and V are
one weight (GPT-2, and BLOOM, which interleaves them head by head), Q and K share the missing n^(-1/2): the
fused projection sits n^(-1/4) below µP (initialization n^(-3/4), rate n^(-5/4)) and the attention's output
projection, whose input V shrinks with it, n^(1/4) above. The same fused code with logits over d returns µP
(suite case `fused-qkv-inv-adam`). ResNet and RegNet return µP with the channels as the width (RegNet's
grouped convolutions, with a fixed number of groups, scale as dense ones). Gemma multiplies its embedding by
√d and normalizes before every block and the readout, so the residual stream's scale is an exact symmetry:
AutoP's gauge, which reads multipliers at one, keeps the embedding at order one and puts the blocks' output
projections n^(1/2) above µP, which trains as the embedding n^(-1/2) below and the projections at µP (that
point meets every requirement too). Wav2Vec2's positional convolution normalizes its weight over all its input
and output channels at each tap (PyTorch's `weight_norm` with `dim=2`), and the Flax port initializes its gain
at order one, so the positional embedding shrinks as n^(-1/2) with the width as shipped (RMS 0.43, 0.19 and
0.088 at widths 64, 256 and 1024), and AutoP's answer puts the gain at n^(1/2), which keeps it at order one.
RegNet's Flax port calls each block's main path without its `deterministic` flag, so the main path's
BatchNorms normalize by running statistics that training never updates (mean zero, variance one): AutoP reads
that closed-over zero mean as no scale, as it reads a literal zero, so each convolution's scale against its
gain is an exact symmetry and the answer is unique up to it. BlenderbotSmall returns the answer of the models
with logits over √d, with the network at initialization short at one term: its decoder adds learned positions
after the token embedding's LayerNorm, so the first attention reads the table raw, and the table's initial
value meets the initial query and key weights only in a sum of independent products, n^(-1/2) below the logits
(suite case `positions-after-norm-adam`). Marian, which has no embedding LayerNorm and normalizes after its
blocks, gives way the same way at its token embedding's initial value, in the encoder and the decoder. LLaMA,
Mistral and Gemma cut their rotary table's last axis to the number of positions, so the registry gives them
4096 positions, and RoFormer's rotary code calls an array method this JAX lacks, which the registry swaps for
`jnp.split`.

## Coordinate checks

`python -m autop.examples.hf_coord <model>` checks an answer by training the library's model at widths 64 to
1024 under AutoP's answer and under µP's table applied to the code as written, reading the attention logits
from the attention maps the model returns: an encoder-decoder's cross-attention, which its copy task trains,
and the first attention of any other model, which learns to fetch the sequence's first token. A batch holds
two sequences of 16 tokens, fewer tokens than the smallest width: Adam's first updates are signs of a sum over
the batch's tokens, which dilutes each token's coherent part, and with more tokens than the width AutoP's
change falls with the width until the width passes their number. The gap between the two rules is no evidence
by itself, since they differ by one factor on the key's initialization and learning rate, which under Adam
scales the logits' change by that factor, and what tells is whether a rule's change stays put as the width grows.
Over all 28 text models of the library with attention, the exponent of the logits' change in the width (fitted
over widths 256 to 1024) lies between -0.41 and +0.02 after one step and between -0.47 and +0.12 after five
under AutoP's answer, and between +0.11 and +0.94, and +0.03 and +0.79, under the table. Fitted over widths
1024 to 4096 (two seeds), it lies between -0.35 and +0.08 after one step and between -0.45 and
+0.22 after five under AutoP's answer, and between +0.31 and +1.04, and +0.19 and +0.97, under the table:
under AutoP's answer the change never grows like the table's, and on about a third of the models (RoBERTa,
XLM-RoBERTa, DistilBERT, BART, mBART, BlenderbotSmall, BLOOM, pre-LN RoBERTa) it still falls slowly at these
widths. Mistral's Flax port
starts its attention projections at Flax's default 1/sqrt(fan-in), six times the configured 0.02 at width 64,
so its logits start at order one and its change settles later than LLaMA's, the same model started at 0.02:
after five steps 0.154, 0.125 and 0.100 at widths 1024, 2048 and 4096, against 0.0133, 0.0138 and 0.0122.
Trained for 100 steps on 16 sequences per batch (`hf_coord t5 16 0`, the encoder's self-attention), T5's
logits move by 0.85 at every width from 256 to 1024 under AutoP's answer, with the loss falling from 3.94 at
width 64 to 2.97 at 1024, where under the table they move by 1.8 at width 64 and 13.6 at 1024 and the loss
stays at 3.9.

## Learning-rate transfer

`python -m autop.examples.hf_transfer <model>` sweeps the base learning rate of a causal model at widths 64
to 1024, under the library's initialization with one learning rate for every parameter and under AutoP's
answer. Under AutoP's answer the best rate is 2^-8 at every width from 128 to 1024 on GPT-2 and from 64 to
1024 on LLaMA and GPT-Neo, and under the library's initialization it falls from 2^-9 or 2^-8 at width 64 to 2^-13,
the grid's edge, at widths 512 and 1024 (with each width's rate tuned, the library's initialization ends 0.01
to 0.04 lower there on its bigram task).

On the same GPT-2 code, `experiments/gpt2_fused_attention` sets µP's table, applied to the code as written (the fused
Q, K and V projection as one hidden matrix, the logits still over √d), against AutoP's answer, on a copy task that
only attention solves (Adam, 120 steps, widths 64 to 2048, two seeds). Under both the best base rate stays between
2^-7.9 and 2^-7.1 at every width, and at 2^-8, just below it, the loss falls with the width under both, to 0.0078 at
width 2048 under the table and to 0.0089 under AutoP's answer. They differ at small rates, where learning to attend
limits the copy: at 2^-12 the loss falls from 3.66 at width 64 to 2.28 at 2048 under the table and to 3.20 under
AutoP's answer, and at 2^-13, where AutoP's answer barely trains (4.04 from width 256 on), the table's loss falls
faster with each doubling (by 0.09, 0.14 and 0.27 over the last three, to 3.51). Under the table the attention's
learned logits grow as the square root of the head dimension, so at a fixed rate the attention learns faster the
wider the model, while AutoP's answer keeps them at order one. At these widths that growth speeds learning up at
small rates without moving the best rate: the experiment shows the mechanism AutoP's answer removes, not a loss it
improves.

Over eleven of optax's optimizers, a two-block pre-LN transformer in plain JAX (four heads at a fixed count, an
untied readout) trains on character-level OpenWebText (batches of 16 x 64, 1000 steps, two seeds) with each
optimizer as optax ships it (`experiments/transformer_optimizers`). Under standard practice (matrices at 1/fan_in,
embeddings at N(0, 1), one learning rate) the best learning rate falls by 1.2 to 1.5 octaves per doubling of the width for Adam, Lion, RMSprop and
AdEMAMix (Adam's from 2^-6.8 at width 64 to 2^-12.1 at 1024), and width 64's best rate reused at width 1024 ends at
2.878 for Adam against 1.906 at that width's own best. Under AutoP's answer from width 64 the best rate moves by
-0.25 to +0.1 octaves per doubling, and at each width AutoP's answer also beats standard practice's best (RMSprop at
width 512: 1.840 against 1.920, Adam at 256: 1.868 against 1.911). LAMB and Adafactor, which scale each step by the
weight's own norm, nearly transfer under standard practice (-0.28 and -0.17 octaves per doubling). AutoP's answers
are µP of each optimizer's class with the key projection n^-1/2 below it (the code divides the logits by the square
root of the head dimension), with Adam's epsilon n^-1 per hidden layer, RMSprop's n^-2 (it sits inside the root),
Adagrad's initial accumulator n^-2, Lion's weight decay n, and Muon's hidden matrices n^0. Adam's epsilon matters:
at a base epsilon of 2^-8, one epsilon for every width ends at 2.331, 2.296, 2.309 and 2.392 from width 64 to 512,
where AutoP's per-layer epsilon ends at 2.331, 2.187, 2.081 and 2.050, the loss falling with width as it should.

Cautious Adam (Liang et al., 2024) keeps Adam's update where it agrees in sign with the gradient and rescales it by
`mask.size / (mask.sum() + 1)`. AutoP reads it as Adam's µP over the width (`optzoo.make("cautious")`), its mask a
step in $u\,g$ with $u\,g$'s dependences over its scale, and reports the literal 1 in the rescaling as a term that
falls short, by $n^{-2}$ for a hidden matrix and $n^{-1}$ for the others. The 1 vanishes against the count of the
entries kept, which is what it is there for, and AutoP reports it because a constant the program adds is a term
like any other.

## Learning-rate transfer on a GPU

`experiments/lr_transfer` sweeps the learning rate at each size with fixed hyperparameters and with AutoP's rule
applied from the smallest size (1000 steps, two or more seeds per learning rate). The table gives how far the optimal
learning rate moves between the smallest and the largest size.

| Model | Size | Rule found by AutoP | Fixed hyperparameters | AutoP |
|:------|:-----|:--------------------|:----------------------|:------|
| 12 HuggingFace families, one block, causal LM | width 64 to 1024 | µP adapted to each implementation | 4× to 32× lower for eleven (BLOOM's loss is flat in the learning rate at width 1024) | within 2× |
| 12 Optax optimizers, two-block transformer | width 64 to 1024 | µP for each optimizer | over 10× lower for nine, 2× to 4× for LAMB, Adafactor, Muon | within 2× |
| Shampoo, NorMuon, Hyperball (around Adam and Muon) on the hidden matrices of the same transformer | width 64 to 512 | Shampoo: Muon's spectral learning rates. NorMuon: Adam's µP. Hyperball: radius ∝ D^(1/2), relative step ∝ D^(-1/2) | 2× lower (Shampoo), 16× (NorMuon), 4× (Hyperball) | unchanged, within 2× for Hyperball around Muon |
| Transformer, head dimension 16 | 4 to 64 heads (width 64 to 1024) | µP, attention logits unchanged | 32× lower | unchanged |
| GRU and selective state space model on pixel-by-pixel MNIST | sequence length 49 to 3136 | update multiplier ∝ 1/S | loss at the base rate 0.19 → 1.7 (GRU) | loss stays below 0.35 |
| Set network with sum pooling | set size 16 to 1024 | layer after the sum ∝ 1/N | unchanged, loss 1.09 | unchanged, loss 0.94 |
| Residual CNN on CIFAR-10 | 2 to 32 blocks | branch multiplier ∝ 1/L | 8× lower | 2× lower |
| Residual CNN on CIFAR-10 | 16 to 256 channels | µP | 16× lower | unchanged |
| MLP on MNIST | input dimension 49 to 3136 | first-layer learning rate ∝ 1/d | 4× lower | unchanged |
| CNN with a dense readout on MNIST | image side 7 to 56 | readout learning rate ∝ 1/fan-in | 8× lower | unchanged |
| Transformer under Adam, SGD, Lion, Muon | 2 to 64 blocks (Adam), 2 to 16 | branch multiplier ∝ 1/L | up to 4× lower | within 2× |
| Transformer, 8 Optax optimizers | batch size 1 to 16 at 64,000 sequences | SDE rules, learning rate ∝ B for LAMB and Lion, ∝ B² for SGD with momentum | 2× to 32× higher | within 2×, 4× for ADOPT |

For the HuggingFace models, the library's initialization does not depend on width, so a single multiplier on the
initial weights is tuned together with the learning rate at width 64 and both rules start from it. Under AutoP the
loss at the base learning rate decreases from width 64 to 1024 for all twelve families.

SOAP solves to the same spectral learning rates as Shampoo, so AutoP leaves the hyperparameters of its hidden
matrices unchanged and the outcome depends on its epsilon. With an epsilon comparable to the rotated gradient (1e-3)
the optimal learning rate stays within 2× under AutoP, and with a negligible one (1e-8) it falls with width under
both rules, as for Adam. For Hyperball no exponents satisfy maximal balance exactly: the relative step shrinks as
D^(-1/2), so it is negligible next to the weights inside the radial projection. The rule above is the one with only
that term negligible (`experiments/transformer_optimizers/hyperball_rule.py`).

Some sizes show little or no effect: the head dimension and MLP hidden size of a transformer at a fixed width, the
bottleneck of an autoencoder, the hidden size of a GRU, and ViT on CIFAR-10. The number of heads at a fixed width
and head dimension has no exponents that satisfy maximal balance.

The batch-size rules describe training below the critical batch size, where minibatch noise limits the learning
rate. There the loss against the learning rate is the same curve at every batch size under AutoP, and the same holds
for AdamW's weight decay and moment rates. Above it the scaled learning rate exceeds the largest stable one and the
loss increases under both rules: with the rates 1 - beta at Optax's defaults at B = 16, this happens near B = 128
for Adam and near B = 16 for SGD with momentum, whose learning rate grows as B² under the rule (a momentum rate of
0.025 at B = 16 keeps it below critical). ADOPT is the one exception below the critical batch size: its optimum
moves by 4× between B = 1 and B = 16, and by 2× from B = 2. AMSGrad takes Adam's SDE rules on this transformer and
transfers as Adam does.

The same experiment on the three-layer MLP of `experiments/batch_optimizers` covers ten optimizers (`transfer.py`,
2^17 examples, B = 1 to 16, plain SGD added, for which AutoP gives the linear rule). With the hyperparameters fixed
at their values at B = 1, the best learning rate rises by 1 to 2 octaves for Adam, AMSGrad, RMSprop and schedule-free
AdamW, 3 for NovoGrad, 4 for SGD with and without momentum and 5 for Lion. Under AutoP's rules it stays within one
octave (two for Lion at B = 8). Adagrad's rule leaves the learning rate unchanged and its best rate moves by one
octave. Adamax is the exception, its best learning rate falling by 2 octaves under the rule (its running maximum,
below). At B = 32 plain SGD's scaled learning rate passes the largest stable one.

Three checks of the batch-size rules on the two-block transformer (B = 1 to 16, `experiments/lr_transfer`). The
learning-rate rule alone, with the moment rates and epsilon held at their values at B = 1, does not transfer: Adam's
best loss rises from 1.69 to 1.82 and Lion's from 1.80 to 2.17, against 1.70 and 1.78 under the full rule. A moment
rate with an optimum inside its range transfers: Lion's 1 - beta2 keeps its optimum and its curve under AutoP, while
with fixed hyperparameters the optimum moves by 8× and the best loss rises from 1.74 to 2.33, and SGD's momentum rate
gives the same curve at every batch size. The weight decay transfers where it has an optimum: AdamW on a fixed pool of
4096 sequences seen 64 times (`POOL=4096`, 256,000 sequences) is best at a decay of 0.1 at B = 1 (loss 1.89, against
3.43 at a decay 32 times smaller and 2.83 at one 16 times larger), and the loss against the decay is the same curve
from B = 1 to 16 under AutoP, while with fixed hyperparameters the optimum moves by 8× and the loss at the base decay
rises to 2.91. Tuned at B = 16 and scaled up on the same pool, the curves coincide to B = 64 and the optimum falls 2×
to 4× below the rule from B = 128 to 512. On fresh data the loss only rises with the decay (780,000 sequences at
B = 16), and with 16 passes or a pool of 16384 sequences the optimum is shallow.

The branch multiplier over the depth (`sizes.py` with `HYPER=gamma`): with every other hyperparameter fixed, the best
multiplier falls as 1/L for the two-block transformer scaled in depth (halving with each doubling from L = 2 to 32)
and for the residual CNN, and under AutoP's gamma ~ 1/L it stays at its base value. The update rate of a GRU or a state space
model over the sequence length does not follow the rule as closely on flattened images: its optimum falls more slowly
than 1/S (the row length, not the sequence length, sets the useful timescale there).

The paper's three-block transformer on OpenWebText at batch sizes 16 to 512 (`picodo_batch.py`, 99.9M tokens, two
seeds): Adam's weight decay per step, with the full rule solved on picodo's program (learning rates B^(1/2), epsilons
B^(-1/2), moment rates B, decay per step B). Under AutoP the best decay stays at its B = 16 value up to B = 256 and
one octave below it at 512, with the loss at the transferred value between 1.72 and 1.77. With fixed hyperparameters
the best decay grows by 8× and the best loss rises from 1.77 to 2.73. The same solve for Muon gives learning rates B
on every layer, the momentum rate B and the decay per step B.

The paper's looped transformer and linear attention in short runs (`picodo_size.py`, 1000 steps, two seeds). Two
weight-tied blocks applied R = 1 to 16 times: under AutoP (gamma ~ 1/R) the best learning rate is the same at every R
and the loss at the base learning rate goes from 2.20 to 2.15, with fixed hyperparameters it rises to 2.58. Linear
attention on CIFAR-10 pixels at context lengths 32 to 256: the best learning rate falls by up to 4× with fixed
hyperparameters and by at most 2× under AutoP (kappa ~ 1/S), with losses 1.93 and 1.82 at S = 256. At these small sizes
the MLP-Mixer does not gain: up to context 256 the best learning rate under AutoP is 4× above the base one and the loss
at the base learning rate is 1.66 against 1.60 with fixed hyperparameters (the longer runs show the gain from context
256 on). A Monarch transformer up to width 512 shows no difference between the two.

Muon's batch-size rule in short runs (`picodo_batch.py` with the multipliers solved on picodo's program, two blocks,
64,000 sequences, B = 1 to 16, 1 - beta = 0.05/16 at B = 1): under AutoP (learning rate B, 1 - beta B) the best learning
rate and the best momentum rate do not move and the loss stays at 1.77. With fixed hyperparameters the best learning
rate grows by 4×, and the loss at the base learning rate rises to 2.33.

Adam's momentum in the same setting does not follow its rule. From the base rate 1 - beta1 = 0.003 at B = 16 (0.1 at
512 under the rule), the loss keeps falling as the rate grows, and the best rate is 0.19 to 0.38 at every batch size
under both arms: an average over a few steps, outside the regime of the rule, which assumes averages over many
steps. With fixed hyperparameters the best rate therefore does not move, and under AutoP the best multiplier on
the scaled rate falls from 2^7 at B = 16 to 2 at B = 512. At the base rate the loss under AutoP still improves
with the batch size (2.05 to 1.76) while with fixed hyperparameters it rises to 2.74. At B = 16 the loss is flat in
the learning rate (within 0.11 over 2^7, with and without weight decay it has no clear optimum) and in 1 - beta2.

Width, depth and batch size together (`joint.py`): one program with three sizes, AutoP solved once per size, the
three rules multiplied. From (64, 2, 2) to (512, 16, 16) at 64,000 sequences the best learning rate falls by 32× with
fixed hyperparameters (loss at the base learning rate 1.75, 1.72, 2.54, 2.69) and stays within 2× under AutoP (1.75,
1.58, 1.48, 1.46, below the best loss with fixed hyperparameters at any learning rate, 1.64 at the largest size). The batch-size answer of this program
comes back with small exponents on the initialization, a point of the family that the transformer's scale symmetries
generate: the usual form (learning rates B^(1/2), epsilons B^(-1/2), moment rates B) also passes `check`.

Linear attention on text over the context length (`sizes.py` experiment `linattn`, `HYPER=kappa`) is not a usable
test of kappa ~ 1/S: the best loss worsens with the context length at a fixed learning rate and the best multiplier
does not move from its value at S = 16.

Two gaps on the transformer program over the batch size. optax's NovoGrad meets no exponents there: the closest
are the MLP's (learning rate B^(3/2), both rates B), and a sweep under them gives the same curve from B = 1 to 16,
but `check()` reports update terms at the softmax, RMS-norm and GELU inputs short by B^-2. Adamax solves, with the
learning rates of the readout and the last attention output left in an interval that is open below B^(1/2).

## Optimizers over the batch size

At a fixed number of examples, the batch size B halving while the steps double, AutoP gives Adam's SDE rules
(the learning rate as B^(1/2), each moment's rate 1 - beta as B, epsilon as B^(-1/2)) to optimizers whose state
is not a running sum of increments. AMSGrad divides by the running maximum of its second moment, Adamax by a
decaying running maximum of |g|, and schedule-free AdamW takes the gradient at an interpolation of its iterate
and the iterates' running average and keeps no first moment (`batch-amsgrad`, `batch-adamax`,
`batch-schedule-free`). Schedule-free AdamW's interpolation
weight is not pinned, since what it adds shares the learned change's origin, and it may stay fixed or shrink
with B. ADOPT sets its second moment to g^2 at the first step and divides each gradient by the moment before
it, and it solves to the same rules written out and as optax ships it without clipping (`batch-optax-adopt`).
With its default clipping at count^(1/4), optax's ADOPT has no exponents that meet every requirement: the
bound counts steps, which grow as 1/B at a fixed budget, so at Adam's SDE rules, the closest point, the
normalized update falls B^(1/4) short of it. With a bound that counts examples, (count B)^(1/4), the SDE rules
meet every requirement. optax's NovoGrad, which branches on its count
for its first step, divides each layer's gradient by its norm and keeps a momentum b m + g/|g| without Adam's
1 - b: its learning rate comes out as B^(3/2), the B^(1/2) of a normalized gradient times the B by which the
momentum, summing about 1/B normalized gradients, outgrows Adam's average (`batch-optax-novograd`). optax's SGD
with momentum is undamped in the same way, t = g + b t, and comes out at B^2 (`batch-optax-sgdm`). Lion's
learning rate comes out as B, the sign of a momentum averaged over the run moving as a deterministic sign
method's, with its interpolation weight 1 - b1 at B^(1/2) or anything smaller (`batch-optax-lion`), and optax's
RMSprop puts epsilon inside the root, so it follows v ~ 1/B (`batch-optax-rmsprop`).

A sweep of nine optimizers as optax ships them, on a 3-layer MLP fitting a random teacher (B from 2 to 64 at 2^15
examples and from 2 to 32 at 2^17, each decay's rate scaled as AutoP returns it and schedule-free AdamW's b1 at 0.9,
the best learning rate the minimum of a parabola fitted on a half-octave grid over three seeds,
`experiments/batch_optimizers`), measures the best learning rate's exponent in B against AutoP's, at the smaller
budget and then the larger: Adam 0.59 and 0.55, AMSGrad 0.54 and 0.52, RMSprop 0.35 and 0.48, and schedule-free
AdamW 0.51 and 0.47 against 0.5, Lion 1.09 and 1.17 against 1, NovoGrad 1.76 and 1.52 against 1.5, SGD with momentum
2.03 and 1.93 against 2, Adagrad 0.20 and 0.15 against 0 (where no exponents meet every requirement, its
accumulator starting at the literal 0.1), and Adamax 0.18 and 0.08 against 0.5. The larger budget, deeper in the
limit B -> 0 where the minibatch noise leads, moves most slopes toward AutoP's. NovoGrad's layer norm is led by the
noise over most of training, as that limit assumes, but by the mean gradient at the first steps of the larger
batches, whose norm sets its second moment for the first quarter of training. RMSprop's B = 64 run at the smaller
budget trains worse than the rest, and without it the slope is 0.42 to 0.46. Schedule-free AdamW's b1 mixes the
iterate with the iterates' average, which AutoP keeps of order one: with 1 - b1 scaled as B, as for a decay, the
slopes were 0.71 and 0.79 and the loss at B = 2 half again the loss at B = 64, the optimizer pushed toward
evaluating its gradient at the average alone.

Adamax divides by a running maximum of |g| over about 1/(1 - b2) ~ 1/B steps, and the maximum of many draws
follows the tail of their distribution, which a calculus of Gaussian scales reads at its typical size. At a trained
point of the sweep's network the gradient's noise falls as B^(-0.50), as the calculus reads it, while its maximum
over Adamax's window falls as B^(-0.97) (B^(-0.79) at initialization), where Gaussian noise would give B^(-0.58):
single examples' gradients are heavy-tailed (a kurtosis of 17 at B = 2), so the maximum is one outlier divided by
B. A learning rate that keeps the step lr/u growing as B then grows as B^0.03 to B^0.2, as measured, and the
B^(1/2) that AutoP returns holds only where the window's maximum is Gaussian
(`experiments/batch_optimizers/window_max.py`).

optax's own Adam, its decays passed as `b = 1 - rate` with the rate in `hp`, solves to the SDE rules
(`batch-optax-adam`). The calculus reads optax's moment update, (1 - b) g + b m, as the rate form m + r (g - m) that the paper's
programs write, cancelling 1 - (1 - rate) exactly. optax's Muon applies Adam to vectors, and with its
decays passed as rates that Adam takes its own SDE rule, B^(1/2) against Muon's B, once `adam_learning_rate`
is its own hyperparameter (`optax-muon-batch`).

On a two-block transformer over the batch size at a fixed budget of 16000 sequences, AutoP gives Adam and
AdEMAMix the SDE rules, a weight average's rate B (Busbridge et al.'s rule for an exponential moving average of
the weights) beside Adam's, and Lion a learning rate B with its 1 - b1 at B^(1/2) or faster. With Adam's base
learning rate tuned at B = 8, AutoP's rules keep the best base rate at 2^-9 from B = 8 to 64, where a fixed rate's
best moves to 2^-8.

optax's schedule-free AdamW over the batch size meets no exponents. It keeps y, the point where the gradient is
taken, and z, and recovers the average x = (y - (1 - b1) z) / b1 at every step, so y passes through
b1 ((1 - c) (y - ...) / b1): the loop rule reads b1 (y / b1) as y times a factor of order one, a decay at a rate of
order one per step, where the step's true factor is 1 - c with c ~ 1/T. The same optimizer written with x carried
solves to the SDE rules with b1 fixed (`batch-schedule-free`), and a sweep with b1 = 0.9 measures 0.51 (2^15
examples) for the learning rate's exponent. Exact cancellation of a coefficient against its inverse is outside the
calculus (a known gap).

The rest of optax as it ships, each decay passed as its rate: AdaBelief, NAdam and Adan solve to Adam's SDE
rules, AdamW to them with its weight decay as B^(1/2) (optax multiplies it by the learning rate, so the decay
per step goes as B and over the run's 1/B steps stays of order one), LAMB to its learning rate as B, and
AdEMAMix to the SDE rules with the weight of its slow momentum free. RAdam rectifies once rho_t, a schedule of
the step count that grows as 1/(1 - b2), passes 5, a comparison that a typical step has long decided, and it
solves to the SDE rules with its constants short: the 4 and 2 of rho_t - 4 and rho_t - 2 fall behind rho_t, as
Adagrad's initial accumulator of 0.1 falls behind its sum. Fromage meets no exponents: it divides the weights
by sqrt(1 + lr^2) every step, which over the 1/B steps compounds to exp(-lr^2 T / 2) unless lr ~ B^(1/2), where
its drift wants lr ~ B^0. Two are not read: SM3, whose accumulators are running maxima of values that read
them (refused by name), and Yogi, whose second moment moves by (1 - b2) g^2 toward g^2 with the sign of their
difference and no decay, a fixed point that the calculus does not see, so it reads v short of g^2.

## A graph network over its number of nodes

`autop.cases.graph` classifies the nodes of a dense stochastic block model with two rounds of sum aggregation,
h <- relu(W_s h + gamma W_m sum_j A_ij h_j), trained with Adam at a fixed width while the number of nodes N grows.
A node's degree grows as N, and AutoP returns the message weights' initialization and learning rate as N^-1 and
their epsilon as N, mean aggregation's 1/N, whether the program closes over the adjacency, passes it as data, or
sums over every node (`gnn-adj-nodes`, `gnn-data-nodes`, `gnn-all-nodes`). Trained on one graph and tested on a fresh one at the learning rate tuned at 64 nodes,
AutoP's answer keeps the accuracy at 0.77, 0.84, 0.85, 0.88 and 0.86 from 64 to 4096 nodes, while sum aggregation
with every hyperparameter fixed falls to 0.49 and 0.40 at 2048 and 4096 nodes, as low as its best over every rate
there (`experiments/graph_nodes`).

## A mixture of experts over its number of experts

`experiments/moe_experts` makes the hidden layer of a small regression network a residual mixture of E expert MLPs at a
fixed width and solves it over E. With soft routing each expert's output enters times its gate, about 1/E, and so does
its gradient and the router's. Under Adam, which normalizes each entry's step, AutoP keeps every learning rate and
initialization fixed and puts the router's and the experts' epsilons at E^-1, and under SGD with momentum it puts
their learning rates at E. A Switch transformer's load-balancing weight stays fixed. In a sweep on a fixed random
teacher (1000 steps of SGD with momentum, batches of 32, two seeds, E from 4 to 128), with every rate fixed the best
held-out loss grows with the number of experts (0.0077 at E = 4, 0.0150 at 32 and 64, 0.0147 at 128, where the best
base rate has moved up from 2^-3 to 2^-2), while under AutoP's rule the curves coincide, the best base rate stays at
2^-3 and the best loss stays between 0.0066 and 0.0096, lowest at E = 128. Top-k routing over E at a
fixed batch is refused: the k experts each input reaches make sparse gradients in the experts, and Adam's division of
two sparse moments is dense to a record of entry scales (rule test `sparse-scatter`).

## LoRA over its rank

Over the rank r of LoRA's adapters at a fixed base width, AutoP returns LoRA's own scale alpha / r under Adam (every
exponent zero with the scale written that way, epsilon r^-1) and both adapter learning rates r under SGD. A sweep
finetuning a width-256 base on Python source (`experiments/transformer_optimizers`) finds the same best base rate at ranks 2, 8 and 32 under alpha / r and
under rsLoRA's alpha / sqrt(r), and a 20-step coordinate check at base width 512 favours rsLoRA: the adapters'
output grows as r^-0.45 under alpha / r and r^0.05 under alpha / sqrt(r). The two readings differ in the limit they
take. AutoP's rank grows at a fixed width, where the coherent part of B's update leads, its sum over the rank
weighted by how the update's inputs align with the next ones, while at ranks below the width the incoherent part,
of size sqrt(r), leads. On one LoRA layer (`experiments/transformer_optimizers/lora_layer.py`, seconds), the solve
with the width growing as the square of the rank returns the same alpha and B rate as at a fixed width, so the limit
taken is not what separates the two. Two things do. With B started at zero under Adam, alpha is an exact symmetry with
B's learning rate and epsilon, so alpha / r against alpha / sqrt(r) only moves B's rate by r^1/2, and the question is
how the product of alpha and B's rate scales. And the calculus gives every sample's data a mean of order one, so
successive inputs to the adapter are coherent and the coherent part of B's update leads at any rank, while the
coordinate check feeds random tokens through a random base, whose inputs share almost no direction from one sample
to the next. With the data's mean removed from the calculus (a probe, not a mode of the code), the joint limit reads
the adapter's learned term at alpha / r short by r^-1/2, the deficit that rsLoRA's sqrt(r) makes up, though in that
variant no exponents meet every requirement and raising B's rate does not close the gap. So the difference lies at
least in part in what successive inputs share, and stays open.

## AdamW's weight decay

With optax's AdamW on the optimizer experiments' transformer, every parameter's weight decay a hyperparameter of its
own (`experiments/transformer_optimizers`, `solve.py width` and `solve.py batch` with `adamw`), AutoP returns µP over
the width with each decay one over its learning rate: n for the hidden matrices and the readout (n^3/2 for the key,
whose rate is n^-3/2), order one for the embeddings and the gains, so the decay per step, the learning rate times the
decay, is of order one for every parameter (2 minutes). Over the batch size at a fixed number of examples it returns
the SDE rules for Adam (the learning rate B^1/2, both 1 - beta as B, epsilon B^-1/2) with every decay B^1/2, so the
decay per step grows as B and over the T ~ 1/B steps of training the decay's timescale stays a fixed fraction of the
run (18 minutes). Both are the rules found by sweeping for AdamW: a timescale 1/(eta lambda) that tracks the length of
training in examples (Wang & Aitchison, 2024; Bergsma et al., 2025), so lambda ~ n under µP's rates and eta lambda ~ B
at a fixed budget. Here they come from the decay's loop rule, r T at its own scale. A pilot sweep at width 64 over 1000
steps (`sweep_wd.py`) found the loss rising with the decay from the smallest one tried at a constant learning rate,
and a shallow best decay with the rate decayed to zero, so the transfer sweep waits for longer runs.

## A contrastive temperature over the batch size

A symmetric InfoNCE loss, as CLIP and SimCLR train with (`experiments/contrastive_batch`), uses the batch twice: as
the examples averaged and as the negatives each softmax compares. AutoP's answer over the batch size at a fixed
number of examples meets every requirement with every range a point: Adam's SDE rules and a temperature of order one,
tau ~ B^0, since the softmax over B candidates is an average over the negatives that converges at a fixed tau and its
log B offset carries no gradient. A sweep of tau from 0.02 to 0.5 at B = 16 to 256, Adam's hyperparameters scaled by
AutoP's answer, keeps the whole curve of retrieval accuracy against tau in place: 0.395 or 0.396 at tau = 0.5 at every
B, the best tau between 0.05 and 0.1 with no trend, and the best accuracy 0.447 to 0.452.

## optax's contrib optimizers

On a 3-layer ReLU MLP over the width (`experiments/optax_contrib`), with one optax instance per parameter, each with
its own learning rate and its own epsilon or initial estimate, AutoP reads optax.contrib's optimizers as µP of their
class wherever the calculus covers the program. Momo (a Polyak step with momentum) and schedule-free SGD get SGD's
µP rates, and Momo-Adam, simplified AdEMAMix and D-Adaptation's AdamW get Adam's, each meeting every requirement in
seconds. D-Adaptation's initial estimate d0 comes out as µP's learning rate of its layer (n^0 for the input layer,
n^-1 for the hidden matrix and the readout), so even this parameter-free optimizer transfers its first steps only
with d0 scaled per layer as a learning rate is. Reading it needed a contraction with an exact zero to be zero (its
accumulator at the first step, rule test `vdot-zero-flat`), and reading MADGRAD needed a rule for the cube root, odd
and homogeneous of degree 1/3 (rule test `cbrt-odd`). MADGRAD then meets every requirement on a wide family (every
initialization at n^-1/2 and every learning rate open below), whose ends a sweep would have to check. With one
instance for every parameter, as these optimizers usually run, D-Adaptation's and MADGRAD's single step meets no
exponents, since each layer needs a rate of its own and one estimate serves them all. The optimizers that set their
steps from a parameter's distance from its initial value read once a sum cancels a value against its own negation
(MATH.md §2). DoWG meets every requirement at µP's initializations with its initial squared distance at n, 1 and n^-1,
each layer's µP movement squared, and DoG along a family in which only the product of its learning rate and its
initial distance is pinned (n^0, n^-1/2 and n^-1/2, each layer's µP movement over its initial norm), its later steps
adapting to the distance traveled. On the two-block transformer of `experiments/transformer_optimizers` DoWG meets
every requirement too, each parameter's initial squared distance its µP movement squared (n for the embeddings, gains
and positions, 1 for the hidden matrices, n^-1 for the readout and the keys). Prodigy meets every requirement once its
epsilon is a hyperparameter of each parameter, as Adam's is: it reads as Adam's µP, its initial estimate d0 at Adam's
µP learning rate of each layer (n^0, n^-1, n^-1) and its epsilon at Adam's (n^-1, n^-1, n^0). With the epsilon fixed at
its default, the term d eps it adds beside sqrt(v) cannot be balanced in every layer, and no exponents meet. Mechanic
and COCOB meet every requirement on wide families as MADGRAD does, their adaptive steps leaving directions free, and
the instances shared by every parameter come out with every initialization at n^-1/2, which a coordinate check would
have to confirm before any of these is reported as a rule. AcProp, whose second moment is the gradient's variance around its average, finds no steady state with the
experiment's fixed batch, where that variance vanishes.

On the transformer, sweeps of the two initial estimates check whether they must be scaled per layer (1000 steps at
widths 64 to 512, two seeds for Prodigy and one for DoWG with three at four of its values, `hp_sweeps.pdf` in the
experiment's folder). Prodigy reads there as Adam's µP as well, its d0 at n^-1 for the hidden matrices and the
readout, n^-3/2 for the keys and n^0 for the embeddings, positions and gains. Below a blow-up edge its loss changes
little over 16 octaves of d0, since d grows from d0 to the distance it estimates, and the edge is where the scaling
shows. With one d0 for every layer and width, 2^-8 trains well at widths 64 and 128, worse at 256 (1.97, against 1.89
at its best value) and diverges at 512 (2.69), so the edge moves to smaller values as the width grows. With AutoP's
per-layer d0 from width 64 the edge stays between 2^-8 and 2^-4 at every width, the best d0 stays at 2^-8 from width
128 on, and at width 512 the best loss is 1.845 against 1.857 with one value. DoWG, whose steps have no per-coordinate
scale, reaches only about 2.6 in 1000 steps at any initial squared distance from 2^-34 to 2^2 in either arm, so its
sweep shows that this distance barely matters, as DoWG intends, and little about transfer: at width 512 each arm has
three values between 2^-22 and 2^2 where single-seed runs diverge or degrade, too few seeds to tell the arms apart.

## Readings against measured growth

The suite and the rule tests check AutoP against derivations by hand. To check the calculus against numbers instead,
we wrote about four hundred small programs in two sets, measured the growth of each output over widths up to
65536 with up to 256 seeds, and set the least-squares exponent against the calculus's reading of the same program. The
first covered the instructions the suite exercises least (comparisons used as numbers, slices at traced indices,
maxima, logarithms, prefix scans, re-indexings, leaves with an axis of fixed size, powers, masks), the second the change
a training step makes, normalizations inside training, masks and indices before they meet floats, reductions,
elementwise functions far from zero and the reuse of one weight.

```
python scripts/growth_check.py [names] [--no-measure]
```

runs the smallest form of each disagreement they found, 53 in all, seven found since, most by a third check that pairs
each of 35 elementwise instructions with its input at the scales $n^{-1/2}$, $1$ and $n^{1/2}$
(`python scripts/stein_check.py`: $\sum f(x)$, $\sum f(x)\,x$, which reads $f$'s mean slope by Stein's lemma, $\sum
f(x)\,y$ for an independent $y$, and the derivative as autodiff writes it, 465 programs), 25 from a review of
the latest rules for comparisons, selects and maxima (group H), and 10 from a
review of the select read as its cases times their steps (group I: a part both cases hold, parts of opposite signs,
the 1 of cases near one, a loop's carry and a decay through a select, and even functions of inputs with a mean). A
fifth review, of the rules that answered the fourth (about 50 programs measured), found six regressions and three
older misreads, which thirteen rule tests now pin (`select-dup-summand` to `where-abs-times-x`). A sixth review,
of everything the calculus gained since (the fifth's fixes, rates held fixed over a growing loop and shared repeated
instructions), measured about 70 programs and found five regressions and four older misreads: repeated instructions
matched in the base trace only (an arange of a fixed length and one of the size, equal at the base, or two calls whose
literals agree there), a negated carry passed through a sum ($c \leftarrow x - c$), a rolled carry no longer known as
the carry, a reversed negation read as a negation, cos's mean slope over-read for a small input with a mean, a value
and its negation missed where the value is a sum, a split's halves read as one value, and a carry replaced by an exact
zero or by a select on a flag table left unrefused. Ten rule tests (`cse-iota-twin` to `cos-small-mean`) pin the
fixes, and a flip of a carry whose increments have a mean, an overestimate, was listed as an approximation until
the sign flips of a carry came to be read by one rule, which refuses it (MATH.md §6). Each
fix is a rule test that fails on the code before it. Of the 95, 63 read their measurement (a maximum of $n^2$ entries and a log of a
sum over $n$ classes up to a log factor), 14 are refused by name (among them a band of fixed width, attention to the
first $k$ keys, the positions of the top half of a vector, a sort, whose entries' means depend on their positions, a
matrix's trace, a value taken at one position of $n$ by an inequality, and a one-hot over a growing number of classes
times a value, the cross-entropy over a growing number of
classes, whose gradient's spikes over a background of $1/n$ one scale per entry cannot tell apart, written with
`one_hot` or with `where`), and 18 remain approximations listed in MATH.md §10: re-indexings along a growing axis, a
prefix sum or running maximum summed again along its own axis, centering over a growing axis (a LayerNorm's output
against a vector with a mean), the derivatives of tanh, the logistic and the absolute value as autodiff writes them,
whose opposite parts cancel exactly, the difference of two masks' means, an xor of signs, a running maximum's first
position, a `where` by a mask broadcast over two growing axes, a symmetric clamp written with nested selects
(`jax.nn.hard_tanh`), and a numerically stable sigmoid written with `where`, whose cases agree at the threshold
without sharing a part. The change a training step makes read correctly in
about sixty one- and two-step programs (SGD, momentum, Adam, signSGD, Lion, a factored second moment and Newton-Schulz
updates on MLPs and an attention block), and every disagreement found at standard parametrization or under a growing
weight decay misses a requirement, so it is no silent misread. The fixes that matter most for real programs:
- a masked mean over the context, `sum(mask * l) / sum(mask)` in every padded language-model loss, read its
  denominator at order one, so the loss after one SGD step read $S^{4.5}$ where it is of order one,
- a comparison used as a number carried the compared value's own dependences, while a step in a value of scale $n^s$
  has them over $n^s$, so a ReLU written as `(x > 0) * x` read $n^0$ where it is $n^{1/2}$ for a value of scale
  $n^{-1/2}$ (cautious optimizers write such masks, comparing an update with a gradient), and `floor` of a small
  value, a step at zero, read the same way,
- the derivative of `x ** 3.0`, whose exponent autodiff computes in the program as `3.0 - 1.0`, was read as a
  transcendental's, and $\cos$, an even function, had a slope with a mean,
- a logarithm was read at its input's scale, so the log of a sum over $n$ classes read $n$ where it is $\log n$,
- a comparison or a maximum of two values that both vary (AMSGrad's $\max(\hat v, v)$) followed its first operand
  alone, `and`, `or` and `not` of comparisons dropped the step they make, and so did a mask broadcast, padded,
  gathered or concatenated before a `where`, and a `where` with constant branches,
- the start index of a dynamic slice (a step counter, a data index) joined the value it moves,
- the rows of one leaf with an axis of fixed size (`X[0]` and `X[1]`, a DenseGeneral kernel's Q and K) read as one
  Gaussian, the maximum of a matrix as an exact zero, `x ** 3.0` as an even power, and an axis of $n + c$ entries (a
  block of 16 tokens beside $n$) at exponent $0.74$,
- the top half of a vector and running maxima over a fixed axis lost the mean a maximum has, and
  `einsum('ij,ij->i', W, W)`, `lax.clamp`, `round`, `floor` and `cummin` were refused though they read,
- a select kept its branch's mark of a value near one, so `1 - where(m, 1, 0)` read as an exact zero, and exp's
  $1 + d$ was read on its raw input, so `exp(W * W) - 1` read zero and an exponential of a scan's stacked outputs
  crashed, a crash that `Program.run` reported as a divergence (it now raises any error that is no refusal),
- a comparison with a constant on its left (`jnp.less(1.0, x)`, a hyperparameter threshold `c < x`) stepped in the
  constant, a sign written with `where` kept a mean when negated, written as `x > y`, compared with a small epsilon or
  concatenated, and inside a scan over depth a mask times its value and a maximum over a fixed axis lost each layer's
  mean,
- sorted values read as the unsorted ones and a matrix against its own transpose row by row
  (`einsum('ij,ij->i', W, W.T)`) as against itself, and the last row of a leaf read as `X[-1]`, which JAX writes as a
  dynamic slice at a start computed from literals, was not cut from the rows beside it,
- the derivative of a function of $|x|$ as autodiff writes it ($\sqrt{|x|}$, $\log|x|$, $|x|^{1.5}$, an L1 term's
  gradient through a log), paired with its input, read $n^{1/2}$ below its measurement at every input scale: autodiff
  writes $|x|$'s derivative as a select of $g$ and $-g$, and a select is now what its cases share plus the rest of each
  case times its step, as a mask times a value is. With softplus's NaN check ($x \ne x$) decided, 15 of `stein_check.py`'s readings moved from
  disagreeing with their measured slopes to agreeing, and none the other way.

Loops are where the reviews kept finding misreads, so `scripts/loop_check.py` draws loops at random instead: a carry of
8 entries over $S$ steps of data, its new value built from sums, decays, gates, re-indexings, negation, selects by the
data or by a schedule $t \bmod m$, resets, running maxima, ring-buffer writes and `lax.cond`, each read by the calculus
and measured over $S$ from 16 to 256 with 64 seeds. Its first 400 programs found what eight reviews had not: a positive
multiple of the carry beside the carry, $c + c/2$, $c + \sigma(z)\,c$ or a gate written as a quotient
$c + c/(1 + e^{-z})$, read as a decay where it grows geometrically (seven programs, now refused), a gated decay written
as a quotient, $c - c/(1 + e^{-z})$, read $S^8$ where it is of order one, and no rule for a remainder, so that every
loop branching on $t \bmod m$ was refused (now read). Of the 400, 159 read their measurement (155 before a carry's sign
flips came to be read by one rule, 132 before that), six whose output is exactly zero at the measured lengths count
apart, the 11 that grow geometrically and were read are refused, none reads wrong after reading right, and two that
grow as $S$ are read as diverging, a carry plus $\tanh$ of itself, whose $\tanh$ is the carry again while it is small
and saturates once it grows (a recurrence that is no residual sum). Six hundred more programs (400 to 999) read the
same way: 235 read their measurement, the 33 that grow geometrically are refused, and the 4 misreads are again a carry
plus $\tanh$ of itself read as diverging. The rest are refused: resets and buffers written along the loop by design, a
carry multiplied by a fraction with nothing passed through ($c/2 + x$, a forget gate $\sigma(z)\,c + x$, which a
program reads once it writes the gate's deviation from one, $(1 - m\,\sigma(z))\,c$ with the rate $m$ a hyperparameter,
as the suite's GRU does), a carry negated at some steps beside increments with a mean, whose sum depends on where the
flips fall, and a nonlinear recurrence.

The ninth to eleventh reviews each read the loop rule as the one before left it and measured over two hundred small
loops between them. They found a guard that no longer passed its carry through, pieces of a carry moved over one
another and read as the whole carry, a placement or a roll passed as a summand that lost what its pieces add, a crash
on a piece contracted into another, a piece that only keeps its entries vetoing the other pieces' decay, and carries
that each step replaces and that read one another in a cycle, read as fresh values where they accumulate or grow. Each
is fixed with a rule test that fails on the code before it (`MATH.md` §6 names them), and of 105
probes written to find misreadings none now reads wrong: those measured read their measurement or are refused, and one, a decay written as a
placement of halved pieces, is flagged as diverging.

## Validation in detail

```
python -m autop.suite --verify --reject [filters]
```

checks every validation case: its known answer (µP for MLPs, transformers, tied embeddings with and
without learnable normalization gains, MoE, convolutions and structured layers, Depth-µP and CompleteP, looped transformers, a gated delta rule (a matrix state
over a fixed context) in a depth stack, and over the context length linear
attention, the mixer, RoPE's position interpolation, a learned positional embedding and the rates
of an SSM and a GRU, the SDE rules for the batch size, AdamW, SGD with a coupled weight decay, Muon,
AdaMuon, Shampoo and SOAP, sharpness-aware minimization, whose radius per layer comes out as
sqrt(fan_out/fan_in), µP²'s condition, LoRA finetuning, whose adapter's learning rates come out a
factor n apart as in LoRA+, Adafactor, schedule-free AdamW, per-entry gradient clipping, gradient
centralization, soft-capped logits, one epsilon shared by every layer, batch norm, a hardtanh activation,
weights computed from parameters (weight normalization by rows, by columns and under SGD, weight
standardization, spectral normalization, LAMB and LARS), parallel attention and MLP branches, LayerScale
and layer-wise learning-rate decay over the depth, ALiBi over the context, Flax's nn.LayerNorm as it is on a
residual stream, a graph network over its number of nodes, and over the batch size LAMB, LARS, AMSGrad,
Adamax, ADOPT, schedule-free AdamW, optax's Adam, NovoGrad, SGD with momentum and Muon as the library writes
them, a warmup, global-norm
clipping, a moving average of the weights and an embedding lookup) meets every requirement, and
moving any single exponent by 1/2 misses one. Four residual blocks read out without a final norm (ReLU
and SwiGLU branches, Adam and SGD) have no exponents that keep every term: their answer, µP, leaves only
the network at initialization short, and every single move is worse in the principle's order
(`autop.api.shortfall`).
`scripts/fuzz.py`, `fuzz_depth.py`, `fuzz_ctx.py`, `fuzz_batch.py`, `fuzz_attn.py`,
`fuzz_attn_depth.py`, `fuzz_components.py`, `fuzz_optim.py` and `fuzz_optim_depth.py` generate small
programs, each of which must solve uniquely with every requirement met or be refused by name, and,
wherever its answer is known by hand, return that answer:
- 1440 MLPs over the width (six activations, three normalizations, residual or not, biases, an output
  multiplier, five optimizers, two losses), the 720 without a residual stream at µP of their
  optimizer's class, and the 720 with one at µP as well, with the network's output at initialization
  named as the term that falls short,
- 162 residual stacks over the depth, the 81 with a branch multiplier at CompleteP, or Depth-µP for
  one matrix per block,
- 54 recurrences and attention layers over the context length, the 42 with a rate at r ~ 1/S (S for
  RoPE's scale),
- 120 MLPs over the batch size at the SDE rules (RMSprop's learning rate ~ sqrt(B), Adagrad's B^0
  with its epsilon ~ 1/B),
- 504 transformer blocks over the width (softmax attention, linear attention with and without a
  normalization of its output, or none) at µP of their optimizer's class, and 144 transformers over
  the depth at CompleteP,
- 160 transformers with dropout, grouped-query attention, tied embeddings, gradient clipping and a
  moving average of the weights under five optimizers, at µP with the tied output multiplier at 1/n,
  the clipping threshold at the gradient's norm and the average's rate at n^0,
- 540 MLPs over the width with fifteen optimizers (among them Adafactor, Lion, schedule-free AdamW,
  Adam-atan2 and per-entry gradient clipping) at µP of their optimizer's class, and 84 residual
  stacks over the depth with fourteen of them at CompleteP, or Depth-µP for one matrix per block.
Every program that solves returns its hand answer. An answer off the grid of twelfths counts as a
finding too: it is a point where the search stopped inside a family of answers. The programs that do
not solve are those where the program at initialization reaches a nonlinear instruction along a path
that feature learning makes vanish (a residual stream read out without a final normalization,
attention read off the raw embedding, and linear-attention stacks over the depth), linear attention
without a normalization of its output over the width, which starts on a saddle that training leaves
only after a number of steps growing like log n (with that normalization, as GLA, RetNet, Mamba-2 and
Gated DeltaNet have, it solves to µP), and linear-attention blocks with a norm on the keys under SGD,
where the first step's change persists in the weights and a family of exponents meets every requirement
(fuzz_attn 487, FORMULATION.md, Q13). Under Adam the same blocks solve to µP, their moments at the fixed
point that forgets the first steps.
`python -m autop.rule_tests` checks the calculus rule by rule, each test a small program whose exponent is derived by hand,
read with terms as a solve reads it. A Kronecker-factored layer is refused
(a factor's gradient sums over the other factor's index, which needs dependences bound to value axes,
MATH.md §10), and a refusal names the instruction, never a silent answer.
`python scripts/coverage.py run OUT.json -m autop.rule_tests` (and `report DIR`) measures which lines of the
package a set of runs executes, with nothing installed: over the suite, the paper programs, the rule tests
and a sample of every fuzzer the calculus runs 93% of its lines, and what none of them reaches is refusals and
rules for instruction patterns no test program contains.
