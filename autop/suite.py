"""The validation suite: programs whose answers are known by hand, the exponents they should get, and
the runner that solves (or checks) them.

    python -m autop.suite [filters...] [--verify] [--reject]

--verify --reject is the cheap two-sided check before any solve: the known answer meets every
requirement, and each exponent moved alone by 1/2 misses one (2 interpretations per exponent); a
move that still meets them all is an undeclared tie or a requirement the calculus misses.

For each case: the solve at the steady state, from several starts (5 s at the median, and up to a few
minutes for the largest transformers and the batch-size cases). --verify instead checks the known answer at the steady
state with one interpretation. Prints the verdict against the expected exponents, the requirements still violated at the
answer, and the distinct ends that tied."""
import sys
import time
import traceback

from .api import _violations, autop, shortfall
from .program import Program
from .cases import (arch, batch, flaxnorm, fused, graph, looped, mlp, optaxzoo, optzoo, precond, reparam, resmlp, skip,
                    transformer)
from .examples import context

CASES = []


def case(name, program_at, base, symbol, expected, group="", note="", scaled=None, predicted=(), family=None,
         short=False):
    """predicted: hyperparameters whose expected value is this calculus's own derivation (no published rule).
    family: (a -> expected exponents, (lo, hi)) when every a in [lo, hi] is a correct answer (a tie); the
    answer passes if it is one of them, and the check confirms both ends and the middle.
    short: no exponents keep every term, and at the answer only the network at initialization (products of
    initial values alone) falls short; the check confirms that, and that every single move is worse in
    the principle's order (api.shortfall)."""
    CASES.append(dict(name=name, program_at=program_at, base=base, symbol=symbol, expected=expected,
                      group=group, note=note, scaled=scaled, predicted=tuple(predicted),
                      family=family, short=short))


for depth in (2, 3):
    for act in ("relu", "tanh"):
        for opt in ("sgd", "signsgd", "adam"):
            case(f"mlp{depth}-{act}-{opt}", mlp.make(depth, act, opt), {"width": 256}, "width",
                 mlp.expected(depth, opt), group="M1 MLP width", note="µP, TP5 Table 3 (no multipliers)")


for gauge in ("absorbed", "mult"):
    for opt in ("adam", "signsgd", "sgd"):
        case(f"resmlp-{gauge}-{opt}-completep", resmlp.make(gauge, opt), {"width": 32, "depth": 4}, "depth",
             resmlp.expected_depth(gauge, opt), group="M2 depth (pre-LN residual MLP)",
             note="Blocks with a hidden layer: CompleteP (alpha = 1), the one branch exponent that meets every "
                  "requirement (below it each block's learned change falls short at its activation); exponents in L")


for mlpk in ("relu", "swiglu"):
    for opt in ("adam", "sgd"):
        case(f"skip-{mlpk}-{opt}", skip.make(mlpk, opt), {"width": 16}, "width", skip.expected(mlpk, opt),
             group="M1 MLP width", short=True,
             note="A residual block read out without a final norm: µP, the network's output at initialization "
                  "short along the skip path (TP4's dichotomy); SwiGLU under Adam is fuzz_attn 354")
case("skip-relu-sgd-stopgrad-bias", skip.make("relu", "sgd", bias=True), {"width": 16}, "width",
     dict(skip.expected("relu", "sgd"), **{"hp:lr/fb": None}), group="M1 MLP width", short=True,
     note="skip-relu-sgd with a readout bias under stop_gradient, whose learning rate changes nothing: an input of no "
          "effect beside terms that fall short (bug: autop() raised a KeyError)")
case("skip-gelu-layernorm-sgd", skip.make_ln("sgd"), {"width": 32}, "width", skip.EXPECTED_LN_SGD,
     group="M1 MLP width", short=True,
     note="Pre-LayerNorm residual GELU blocks under SGD with a squared loss, read out without a final norm (width fuzz "
          "680): µP with the network at initialization short")


case("flax-layernorm-adam", flaxnorm.make(), {"width": 16}, "width", flaxnorm.EXPECTED, group="M1 MLP width",
     note="Flax's nn.LayerNorm as it is on a residual stream (variance mean(x^2) - mean(x)^2, floored at zero): "
          "µP, the normalization one instruction whose input is the stream")
case("flax-layernorm-table-adam", flaxnorm.make_table(), {"width": 16}, "width", flaxnorm.EXPECTED_TABLE,
     group="M1 MLP width", note="XGLM's stream: the embedding times sqrt(d) plus a closed-over sinusoidal table, "
          "through Flax's LayerNorm: the embedding at n^-1/2, every requirement met (the table's mean is the "
          "stream's own term, not something else against the variance)")
case("stopgrad-bias-adam", flaxnorm.make_stopgrad_bias(), {"width": 16}, "width", flaxnorm.EXPECTED_STOPGRAD,
     group="M1 MLP width",
     note="A readout bias added under stop_gradient (HuggingFace BART's final logits bias): its learning rate and "
          "epsilon change nothing, so they get no exponent (None); µP for the rest")
case("positions-after-norm-adam", flaxnorm.make_positions(True), {"width": 16}, "width", flaxnorm.EXPECTED_POSITIONS,
     group="M4 transformer", short=True,
     note="HuggingFace's BlenderbotSmall decoder: learned positions added after the token embedding's LayerNorm, "
          "so the first attention reads the table raw: µP with the key n^-1/2 below, the table's initial value "
          "meeting the initial query and key short by n^-1/2 at the softmax (the network at initialization)")
case("positions-in-norm-adam", flaxnorm.make_positions(False), {"width": 16}, "width", flaxnorm.EXPECTED_POSITIONS,
     group="M4 transformer",
     note="BART's stream: the positions normalized with the tokens, whose normalized value is one term: the same "
          "answer, every requirement met")
case("fused-qkv-adam", fused.make_attn(), {"width": 16}, "width", fused.EXPECTED_ATTN, group="M4 transformer",
     note="GPT-2's attention: Q, K and V from one matrix split in three, logits over sqrt(head dim). The blocks are "
          "independent matrices with the leaf's one initialization and rate, so Q and K share muP's extra n^-1/2: "
          "the fused projection n^-1/4 below muP and the output projection n^1/4 above (HuggingFace's Flax GPT-2 "
          "gives the same)")
case("fused-qkv-inv-adam", fused.make_attn(scale="inv"), {"width": 16}, "width", fused.EXPECTED_ATTN_INV,
     group="M4 transformer", note="The same fused projection with logits over the head dim: muP")
case("fused-qkv-gqa-adam", fused.make_attn(H=4, G=2), {"width": 16}, "width", fused.EXPECTED_ATTN,
     group="M4 transformer", note="Grouped-query attention's fused projection, K and V half as wide as Q (cut "
                                  "unequally), logits over sqrt(head dim): as GPT-2's")
case("fused-qkv-neox-adam", fused.make_attn(layout="interleaved"), {"width": 16}, "width", fused.EXPECTED_ATTN,
     group="M4 transformer", note="GPT-NeoX's layout: each head's q, k and v side by side in the one projection, "
                                  "reshaped to (heads, 3 head dim) and split, so each block is strided: as GPT-2's")
case("fused-qkv-bloom-adam", fused.make_attn(layout="bloom"), {"width": 16}, "width", fused.EXPECTED_ATTN,
     group="M4 transformer", note="BLOOM's layout: the same order as GPT-NeoX's, reshaped to (heads, 3, head dim) and "
                                  "q, k and v each taken at its index: as GPT-2's")
case("fused-swiglu-adam", fused.make_glu(), {"width": 16}, "width", fused.EXPECTED_GLU, group="M1 MLP width",
     note="A SwiGLU block whose gate and value are one matrix split in two (LLaMA-style fused gate/up): muP")


for gauge in ("absorbed", "mult"):
    for opt in ("adam", "sgd"):
        case(f"resmlp1-{gauge}-{opt}", resmlp.make(gauge, opt, single=True), {"width": 32, "depth": 4}, "depth",
             resmlp.expected_depth(gauge, opt, single=True), group="M2 depth (pre-LN residual MLP)",
             note="One matrix per block (TP6): Depth-µP; exponents in L")


for gauge in ("absorbed", "mult"):
    for opt in ("adam", "sgd"):
        case(f"looped-{gauge}-{opt}-completep", looped.make(gauge, opt), {"width": 32, "depth": 2, "loops": 2},
             "loops", looped.expected_loops(gauge, opt), group="M3 looped recurrence",
             note="Weight-tied L-block stack iterated R times; exponents in R; gamma ~ 1/R")

for opt in ("adam", "sgd"):
    case(f"transformer-width-{opt}", transformer.make(opt), {"width": 16, "heads": 2, "depth": 2}, "width",
         transformer.expected_width(opt), group="M4 transformer",
         note="Width with fixed heads (head dim grows): muP, attention logit multiplier 1/d")
    case(f"transformer-heads-{opt}", transformer.make(opt), {"dh": 8, "heads": 2, "depth": 2}, "heads",
         transformer.expected_heads(opt), group="M4 transformer",
         note="Heads with fixed head dim: muP in D = H dh, attention multiplier H^0")
    case(f"transformer-depth-{opt}", transformer.make(opt), {"width": 16, "heads": 2, "depth": 2}, "depth",
         transformer.expected_depth(opt), group="M4 transformer",
         note="Depth: blocks with a hidden layer, CompleteP (alpha = 1), the one branch exponent that meets every "
              "requirement")

# parallel blocks (GPT-J, PaLM): attention and the MLP read one normalization of the stream and add together
for opt in ("adam", "sgd"):
    case(f"transformer-parallel-depth-{opt}", transformer.make(opt, parallel=True),
         {"width": 16, "heads": 2, "depth": 2}, "depth", transformer.expected_depth(opt), group="M4 transformer",
         note="Depth with parallel attention and MLP branches: CompleteP")
case("transformer-parallel-width-adam", transformer.make("adam", parallel=True), {"width": 16, "heads": 2, "depth": 2},
     "width", transformer.expected_width("adam"), group="M4 transformer",
     note="Width with parallel attention and MLP branches: muP")


for kind in ("monarch", "lowrank"):
    case(f"structured-{kind}-adam", arch.structured(kind, "adam"), {"m": 4 if kind != "lowrank" else 32}, "m",
         arch.expected_structured(kind), group="M5 architectures",
         note="Structured hidden layer: each factor scales with its own fan-in (exponents in the factor size m)")
case("moe-adam", arch.moe("adam"), {"width": 32}, "width", arch.expected_moe(), group="M5 architectures",
     note="Soft MoE: muP with the experts as hidden layers and the router as an output layer")
case("moe-topk-adam", arch.moe_topk("adam"), {"width": 32}, "width", arch.expected_moe(), group="M5 architectures",
     note="Sparse mixture of experts (the router's top k logits through jax.lax.top_k, as in the paper's picodo): "
          "muP with the experts as hidden layers and the router as an output layer, as for the soft mixture")
case("conv-adam", arch.conv("adam"), {"width": 8}, "width", arch.expected_conv(), group="M5 architectures",
     note="Conv net: channels as width")
case("linattn-adam", arch.linear_attention("adam"), {"ctx": 8}, "ctx", arch.expected_linear_attention(),
     group="M5 architectures", note="Linear attention over context length S: alpha ~ 1/S")
case("mixer-adam", arch.mixer("adam"), {"ctx": 8}, "ctx", arch.expected_mixer(), group="M5 architectures",
     note="MLP-Mixer token mixing: width rule on the sequence axis")
case("layerscale-adam", resmlp.layerscale(), {"width": 32, "depth": 4}, "depth", resmlp.EXPECTED_LAYERSCALE,
     group="M2 depth (pre-LN residual MLP)", predicted=("init:g", "hp:lr/g", "hp:eps/g"),
     note="LayerScale: CompleteP with the learned per-block gain in the multiplier's place (init and lr L^-1)")
case("llrd-adam", resmlp.llrd(), {"width": 32, "depth": 8}, "depth",
     {**resmlp.expected_depth("mult", "adam"), "hp:r": -1.0}, group="M2 depth (pre-LN residual MLP)",
     note="Layer-wise learning-rate decay exp(-r (L - 1 - l)): CompleteP, and the decay's r L at its own scale, r ~ "
          "1/L")
case("rope-attn-adam", context.attention_program_at, {"ctx": 8}, "ctx",
     arch.expected_context(("emb", "Wq", "Wk", "Wv", "Wout"), {"rope_scale": 1.0}), group="M5 architectures",
     note="Attention with RoPE over context length: the RoPE scale ~ S (position interpolation, Chen et al. 2023)")
case("alibi-attn-adam", context.alibi_program_at, {"ctx": 8}, "ctx",
     arch.expected_context(("emb", "Wq", "Wk", "Wv", "Wout"), {"alibi": -1.0}), group="M5 architectures",
     note="Attention with ALiBi over context length: the slope ~ 1/S, its bias m S at the softmax's scale")
for kind in ("scan", "exp", "cumprod", "pow"):
    case(f"decay-weights-{kind}", arch.decay_weights(kind), {"S": 16}, "S", arch.EXPECTED_DECAY_WEIGHTS,
         group="M5 architectures",
         note="Weights decaying at rate r over S positions, written as a scan, exp(-r t), cumprod(1 - r) or "
              "(1 - r) ** t: r ~ 1/S in each (the product forms were read without the decay's requirement before)")
case("ssm-adam", context.program_at, {"ctx": 8}, "ctx",
     arch.expected_context(("B", "W_dt", "a", "w_out"), {"m": -1.0}), group="M5 architectures",
     note="Selective state space model (Mamba-style) over context length: the step multiplier ~ 1/S")
case("ssm-every-adam", arch.ssm_every("adam"), {"ctx": 8}, "ctx",
     arch.expected_context(("B", "W_dt", "a", "w_out"), {"m": -1.0}), group="M5 architectures",
     note="The selective state space model with a target at every position: the step multiplier ~ 1/S")
case("ssm-zoh-adam", arch.ssm_every("adam", zoh=True), {"ctx": 8}, "ctx",
     arch.expected_context(("B", "W_dt", "a", "w_out"), {"m": -1.0}), group="M5 architectures",
     note="The same SSM with Mamba's zero-order hold, expm1(-dt a) / (-a) B x: the step multiplier ~ 1/S")
case("learnedpos-adam", arch.learned_positions("adam"), {"ctx": 8}, "ctx",
     {**arch.expected_context(("emb", "pos", "Wq", "Wk", "Wout"), {}), "hp:eps/pos": -1.0},
     group="M5 architectures", predicted=("hp:eps/pos",),
     note="Attention with a learned positional embedding over context length: each position's row sees "
          "1/S of the gradient, so Adam's epsilon for the table ~ 1/S, nothing else changes")
case("matrix-state-depth-adam", arch.matrix_state_depth("adam"), {"depth": 4}, "depth",
     arch.expected_matrix_state_depth(), group="M5 architectures",
     note="Gated delta rule (a matrix state over a fixed context) in a depth stack: CompleteP, the decay "
          "multiplier unchanged (the readout q S is a product of two values, not a normalization)")
case("tied-embedding-adam", arch.tied_embedding("adam"), {"width": 16}, "width", arch.expected_tied_embedding("adam"),
     group="M5 architectures",
     note="One table for the input and the readout: muP with tying, the table at order one and its LR an "
          "input layer's, the output multiplier ~ 1/n")
case("tied-gains-adam", arch.tied_embedding("adam", gains=True), {"width": 16}, "width",
     arch.expected_tied_embedding("adam", gains=True), group="M5 architectures",
     note="Tied embeddings with learnable normalization gains started near one: the gains at order one with "
          "an order-one LR, Adam's epsilon at their gradient's scale ~ 1/n")
case("tied-embedding-sgd", arch.tied_embedding("sgd"), {"width": 16}, "width", arch.expected_tied_embedding("sgd"),
     group="M5 architectures", note="Tied embeddings under SGD: the table's LR ~ n, the output multiplier ~ 1/n")
case("dropout-adam", arch.components("dropout"), {"width": 16}, "width", arch.expected_components("dropout"),
     group="M5 architectures", note="Inverted dropout, a fresh Bernoulli mask every step: µP, the mask a fresh "
     "draw of order one")
case("gqa-adam", arch.gqa("adam"), {"width": 16}, "width", arch.expected_gqa("adam"), group="M5 architectures",
     note="Grouped-query attention, two key and value heads shared by four query heads: µP")
case("clip-tied-adam", arch.clipped_tied("adam"), {"width": 16}, "width", arch.expected_clipped_tied("adam"),
     group="M6 optimizers", note="Global-norm clipping: the threshold at the gradient's norm, n^0 under muP with "
     "tied embeddings; the layers' rescalings it breaks are the gauge's")
case("tied-capz-adam", arch.tied_embedding("adam", capz=True), {"width": 16}, "width",
     arch.expected_tied_embedding("adam", capz=True), group="M5 architectures",
     note="Tied embeddings with logit soft-capping and a z-loss: the cap and the z-loss weight unchanged "
          "(the z-loss is a term of the loss, compared with the cross-entropy)")
case("tied-capz-aux-adam", arch.tied_embedding("adam", capz=True, aux=True), {"width": 16}, "width",
     arch.expected_tied_embedding("adam", capz=True), group="M5 architectures",
     note="tied-capz-adam with the gradient taken as value_and_grad(..., has_aux=True): the z-loss still an objective "
          "of its own (merged with the cross-entropy before, its weight free)")
case("sam-layer-adam", arch.sam(), {"width": 16}, "width", arch.expected_sam(), group="M6 optimizers",
     note="Sharpness-aware minimization, a radius per layer with layerwise norms: µP, and each radius "
     "sqrt(fan_out / fan_in), µP²'s condition (Haas et al., 2024)")
case("lora-adam", arch.lora("adam"), {"width": 16}, "width", arch.expected_lora("adam"), group="M6 optimizers",
     note="LoRA finetuning of a frozen MLP (A at random, B at zero, the rank fixed): A's learning rate "
     "~ 1/n and B's ~ 1, LoRA+'s ratio n (Hayou et al., 2024)")
case("lora-sgd", arch.lora("sgd"), {"width": 16}, "width", arch.expected_lora("sgd"), group="M6 optimizers",
     note="LoRA under SGD: A's learning rate ~ 1/n and B's ~ n, from the backward signal's 1/n at the "
     "adapted layer", predicted=("hp:lr/B",))
case("mlp3-hardtanh-adam", mlp.make(3, "hardtanh", "adam"), {"width": 256}, "width", mlp.expected(3, "adam"),
     group="M6 optimizers", note="A clamp activation, clip(x, -1, 1): muP, as tanh")
case("clip-elem-sgd", optzoo.make("clip_elem"), {"width": 16}, "width", optzoo.expected("clip_elem"),
     group="M6 optimizers", note="Per-entry gradient clipping under SGD: muP, each threshold at its gradient's entries")
case("adafactor", optzoo.make("adafactor"), {"width": 16}, "width", optzoo.expected("adafactor"),
     group="M6 optimizers", note="Adafactor's factored second moments: muP as Adam's")
case("schedulefree-adam", optzoo.make("schedulefree"), {"width": 16}, "width", optzoo.expected("schedulefree"),
     group="M6 optimizers", note="Schedule-free AdamW (the gradient at (1 - beta) z + beta x): muP, beta at order one")
case("adam-cautious-where", optzoo.make("cautious_where"), {"width": 16}, "width", optzoo.expected("cautious_where"),
     group="M6 optimizers", note="Adam's update kept where it agrees in sign with the gradient, written as a select of "
     "the new parameter and the old (where(u g > 0, p - lr u, p)): muP, the parameter's own terms passing the select")
case("adam-floor", optzoo.make("floor"), {"width": 16}, "width", optzoo.expected("floor"), group="M6 optimizers",
     note="Adam with epsilon as a floor, m / sqrt(max(v, eps^2)): muP, epsilon at the gradient's scale, compared "
     "with v at the max (eps^2, made from a hyperparameter alone, is no inner term of the normalization)")
case("adam-eps-mult", optzoo.eps_mult(), {"width": 16}, "width", mlp.expected(3, "adam"), group="M6 optimizers",
     note="Adam with epsilon a literal 1e-8 times a hyperparameter (picodo's form): muP, epsilon at the gradient")
case("adam-centralized", optzoo.centralized(), {"width": 16}, "width", mlp.expected(3, "adam"),
     group="M6 optimizers", note="Adam on gradients centralized over each matrix's fan-in (Yong et al. 2020): muP, the "
     "centered update still summing coherently against the next input")
case("softcap-adam", optzoo.softcap(), {"width": 16}, "width", {**mlp.expected(3, "adam"), "hp:cap": 0.0},
     group="M6 optimizers", note="Logits soft-capped, c tanh(z / c) (Gemma 2): muP, the cap at the logits' scale n^0")
for nm in ("lamb", "lion", "adabelief", "yogi", "adafactor", "adamw", "clip_adam", "muon", "sgd_nesterov", "rmsprop",
           "lars", "adagrad", "novograd", "sm3", "multisteps", "if_finite"):
    case(f"optax-{nm.replace('_', '-')}", optaxzoo.make(nm), {"width": 16}, "width", optaxzoo.expected(nm),
         group="M6 optimizers", note=f"optax.{nm} itself, the library's code: LAMB's rates, or muP of Adam's class")
case("adam-global-eps", optzoo.global_eps(), {"width": 16}, "width", optzoo.EXPECTED_GLOBAL_EPS,
     group="M6 optimizers", predicted=tuple(optzoo.EXPECTED_GLOBAL_EPS),
     note="Adam with one epsilon for every layer: muP along the ReLU symmetries to equal gradient scales n^-2/3")
for agg in ("adj", "data", "all"):
    case(f"gnn-{agg}-nodes", graph.make(agg), {"nodes": 32}, "nodes", graph.EXPECTED, group="M5 architectures",
         note="A graph network over its number of nodes N (dense stochastic block model, sum aggregation, Adam): "
              "a node's degree grows as N, so the message weights take mean aggregation's 1/N; the adjacency closed "
              "over ('adj'), passed as data, or the complete graph's sum ('all') give one answer")
case("batchnorm-adam", optzoo.make("batchnorm"), {"width": 16}, "width", optzoo.expected("batchnorm"),
     group="M5 architectures", note="Batch normalization of the hidden layer: muP, its weight's scale the gauge's")
case("weightnorm-adam", reparam.weightnorm(), {"width": 16}, "width", reparam.EXPECTED_WN,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_WN),
     note="Weight normalization (W = g V / |V_i|): the weight it computes is the parameter; hand answer, measured to "
          "transfer")
case("weightnorm-renamed-adam", reparam.renamed(reparam.weightnorm(), {"lr": "eta", "eps": "epsilon"}), {"width": 16},
     "width", reparam.renamed_expected(reparam.EXPECTED_WN, {"lr": "eta", "eps": "epsilon"}), group="M5 architectures",
     note="weightnorm-adam with its learning rates and epsilons called eta and epsilon: the same answer (the scale of "
          "V, "
          "which no first use sees, was held by name before, and the renamed program came back at V's init n^-1/3)")
case("weightnorm-sgd", reparam.weightnorm(opt="sgd"), {"width": 16}, "width", reparam.EXPECTED_WN_SGD,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_WN_SGD),
     note="Weight normalization under SGD: V's learning rate n^1, the step on W carrying (g / |V_i|)^2; hand answer")
case("weightnorm-col-adam", reparam.weightnorm(axis=0), {"width": 16}, "width", reparam.EXPECTED_WN_COL,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_WN_COL),
     note="Weight normalization along the input (W = g V / |V_:j|): the weight it computes is the parameter; hand "
          "answer")
case("weightstd-adam", reparam.weightstd(), {"width": 16}, "width", reparam.EXPECTED_WS,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_WS),
     note="Weight standardization (each row centered and divided by its standard deviation, times a gain): weight "
          "normalization with the hidden gain carrying the standardized row's norm n^1/2 (init and lr n^-1/2)")
case("spectralnorm-adam", reparam.spectralnorm(), {"width": 16}, "width", reparam.EXPECTED_SN,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_SN),
     note="Spectral normalization (W = g V / sigma(V), power iteration from a random unit vector): the spectral "
          "condition's |W| ~ (fan_out/fan_in)^1/2 from the gains at first use; hand answer, V0's rate measured")
case("spectralnorm-jit-adam", reparam.spectralnorm(jit=True), {"width": 16}, "width", reparam.EXPECTED_SN,
     group="M5 architectures",
     note="spectralnorm-adam with each normalization jitted: the power iteration's random start, closed over "
          "inside a call, is still a Gaussian source (read as a deterministic table before)")
case("lars", reparam.lars(), {"width": 16}, "width", reparam.EXPECTED_LARS,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_LARS),
     note="LARS (SGD with momentum scaled by |W|_F / |g|_F): the trust ratio is the weight's norm over a unit step; "
          "hand answer")
case("lamb", reparam.lamb(), {"width": 16}, "width", reparam.EXPECTED_LAMB,
     group="M5 architectures", predicted=tuple(reparam.EXPECTED_LAMB),
     note="LAMB (Adam scaled by |W|_F / |u|_F): the trust ratio is the weight's entry scale; hand answer, measured to "
          "transfer")
case("ema-adam", arch.components("ema"), {"width": 16}, "width", arch.expected_components("ema"),
     group="M6 optimizers", note="A moving average of the weights, read for the loss: µP, its rate of order one "
     "per step at a fixed number of steps")
case("gru-adam", arch.gru("adam"), {"ctx": 8}, "ctx",
     arch.expected_context(("Wxz", "Whz", "Wxn", "Whn", "wout"), {"m": -1.0}), group="M5 architectures",
     note="GRU over context length, (1 - z) h + z n: the update gate's multiplier ~ 1/S")
for opt in ("shampoo", "soap"):
    case(f"mlp3-relu-{opt}", precond.make(opt), {"width": 32}, "width", precond.expected(opt),
         group="M6 optimizers", note="Matrix preconditioners (Qiu et al. 2025, Table 1, unblocked): "
         "learning rate (fan_out/fan_in)^1/2; epsilon at the preconditioner's eigenvalue (Shampoo) or the "
         "rotated gradient's entry (SOAP)")
for opt in ("adamw", "muon", "adamuon", "sgd-l2"):
    case(f"mlp3-relu-{opt}-opt", mlp.make(3, "relu", opt), {"width": 256}, "width",
         mlp.expected_opt(3, opt), group="M6 optimizers",
         note="Adam eps (TP IVb), AdamW eta*lambda = Theta(1), Muon spectral LR, AdaMuon Adam-like, "
              "SGD's coupled decay eta*l2 = Theta(1)")


# Phase 2: batch size at a fixed sample budget D = B T, in the noise-dominated direction
# B -> 0 (symbol b = 1/B: the batch halves, the step count doubles); exponents are in b,
# so B^x appears as -x
for opt, kw in (("sgd", {}), ("adam", {}), ("sgd", {"wd": True}),
                ("adam", {"wd": True}), ("momentum", {}), ("muon", {})):
    tag = opt + "".join(f"-{k}" for k in kw)
    want = {k: -v for k, v in batch.expected_noise(opt, **kw).items()}
    for p in ("W0", "W1", "wout"):
        want[f"init:{p}"] = 0.0
    case(f"batch-{tag}", batch.make(opt, **kw), {"B": 8, "T": 4}, "b", want, scaled={"B": 4, "T": 8},
         group="P2 batch (noise regime)",
         predicted=("hp:lr", "hp:rate1") if opt == "muon" else (),
         note="Fixed D = B T, B -> 0: SDE scaling rules (SGD eta ~ B; Adam eta ~ sqrt B, 1 - beta ~ B, "
              "eps ~ 1/sqrt B); weight decay eta lambda T = Theta(1). Exponents in b = 1/B")
case("optax-muon-batch", optaxzoo.muon_batch(), {"B": 8, "T": 4}, "b", optaxzoo.EXPECTED_MUON_BATCH,
     scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="optax.contrib.muon itself over the batch size: Muon's eta ~ B and 1 - beta ~ B (the paper's Fig 5), and "
          "the Adam it applies to the readout vector its own SDE rule, eta ~ sqrt(B). Exponents in b = 1/B")
for kind, e, note in (("clip", 0.5, "global-norm clipping: the threshold at the gradient's norm, which the sampling "
                                    "noise "
                                  "sets at B^-1/2"),
                      ("ema", -1.0, "evaluated at a moving average of the weights: its rate r with r T at scale 1, r ~ "
                                    "B")):
    case(f"batch-adam-{kind}", batch.adam_variant(kind), {"B": 8, "T": 4}, "b",
         {"hp:lr": -0.5, "hp:rate1": -1.0, "hp:rate2": -1.0, "hp:eps": 0.5, f"hp:{kind}": e,
          "init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0}, scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
         note="Adam over the batch size at a fixed sample budget "
              "with " + note + ", beside the SDE rules. Exponents in b = 1/B")
for kind, own, note in (
        ("amsgrad", {"hp:rate1": -1.0}, "AMSGrad, Adam over the running maximum of its second moment: the maximum of "
                                        "many values of one scale is of that scale, so Adam's rules"),
        ("adamax", {"hp:rate1": -1.0}, "Adamax, the update over a running maximum of |g| that decays at rate2: "
                                       "Adam's rules, the maximum of Gaussian noise being of its scale (a heavy-tailed "
                                       "noise's maximum falls faster with B, docs/RESULTS.md)"),
        ("schedule-free", {"hp:b1": 0.0}, "schedule-free AdamW, the gradient at (1 - b1) z + b1 x with x the iterates' "
                                          "average (weight 1/(t+1), a decay whose r T is 1 by itself): b1 fixed is "
                                          "one answer of an interval that also lets it shrink with B, since b1 (x - z) "
                                          "shares the learned change's origin")):
    case(f"batch-{kind}", batch.replaced(kind), {"B": 8, "T": 4}, "b",
         {"hp:lr": -0.5, "hp:rate2": -1.0, "hp:eps": 0.5, **own, "init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0},
         scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)", predicted=("hp:lr", "hp:eps", *own),
         note="Optimizer state that each step replaces over the batch size at a fixed sample budget: " + note +
              ". Exponents in b = 1/B")
for name, lr, note in (
        ("adam", -0.5, "optax.adam itself, its decays passed as 1 - rate (1 - b in its moment update is then the rate, "
                       "the ones cancelling): the SDE rules"),
        ("adopt", -0.5, "optax.contrib.adopt without its clipping: v is set to g^2 at the first step (count == 0) and "
                        "normalizes the next gradient, which a typical step of a long run reads as Adam"),
        ("novograd", -1.5, "optax.novograd, its first step a cond on count == 1: each layer's gradient over its norm "
                           "as "
                           "Adam's over its root (sqrt B), and a momentum b m + g/|g| without Adam's 1 - b, 1/B larger "
                           "at 1 - b ~ B, which the learning rate takes back: B^3/2"),
        ("sgdm", -2.0, "optax.sgd with momentum b: t = g + b t, undamped, sums 1/(1 - b) gradients, so SGD's SDE rule "
                       "for "
                       "its effective rate (~ B) puts the learning rate at B^2 (a sweep measures 2.03)"),
        ("lion", -1.0, "optax.lion, the sign of (1 - r1) m + r1 g with m averaged over the run: r1 g, whose noise is "
                       "B^-1/2, "
                       "stays at or below m's noise of order one for r1 ~ B^1/2 or anything smaller (the sign then "
                       "follows "
                       "m alone), and the sign of a mean of order G/sigma moves as a deterministic sign method's, eta "
                       "~ B "
                       "(a sweep measures 1.09 at r1 ~ B^1/2 and about 1 at r1 ~ B)"),
        ("rmsprop", -0.5, "optax.rmsprop, its epsilon inside the root, rsqrt(v + eps): epsilon follows v ~ g^2 ~ 1/B")):
    own = {"sgdm": {"hp:rate1": -1.0}, "lion": {"hp:rate1": -0.5, "hp:rate2": -1.0},
           "rmsprop": {"hp:rate2": -1.0, "hp:eps": 1.0}}.get(name, {"hp:rate1": -1.0, "hp:rate2": -1.0, "hp:eps": 0.5})
    want = {"hp:lr": lr, **own, "init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0}
    case(f"batch-optax-{name}", batch.optax_opt(name), {"B": 8, "T": 4}, "b", want, scaled={"B": 4, "T": 8},
         group="P2 batch (noise regime)", predicted=() if name in ("adam", "sgdm", "rmsprop") else ("hp:lr", "hp:eps"),
         family=((lambda a, w=want: {**w, "hp:rate1": a}), (-2.0, -0.5)) if name == "lion" else None,
         note=note + ". Exponents in b = 1/B")
case("batch-lamb", batch.trust("lamb"), {"B": 8, "T": 4}, "b",
     {"hp:lr": -1.0, "hp:rate1": -1.0, "hp:rate2": -1.0, "hp:eps": 0.5, "init:W0": 0.0, "init:W1": 0.0,
      "init:wout": 0.0},
     scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)", predicted=("hp:lr",),
     note="LAMB over the batch size: the trust ratio divides by |u|, whose entries the noise sets at B^1/2, so the "
          "learning rate goes as B (Adam's sqrt B times the ratio's B^1/2); the rest Adam's SDE rules. Exponents in b "
          "= 1/B")
case("batch-lars", batch.trust("lars"), {"B": 8, "T": 4}, "b",
     {"hp:lr": -0.5, "hp:rate1": -1.0, "init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0},
     scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)", predicted=("hp:lr",),
     note="LARS over the batch size: the gradient over its norm is a normalized step, sqrt B with 1 - beta ~ B")
case("batch-adam-warmup", batch.warmup(), {"B": 8, "T": 4}, "b",
     {"hp:lr": -0.5, "hp:rate1": -1.0, "hp:rate2": -1.0, "hp:eps": 0.5, "hp:warmup": 1.0,
      "init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0}, scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="Adam with a linear warmup over the batch size at a fixed sample budget: the warmup's length ~ T ~ 1/B "
          "(its t / W against 1 over the whole run), beside the SDE rules. Exponents in b = 1/B")

case("batch-ce-adam", batch.cross_entropy(), {"B": 8, "T": 4}, "b",
     {"init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0, "hp:lr": -0.5, "hp:eps": 0.5, "hp:rate1": -1.0,
      "hp:rate2": -1.0}, scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="Adam over the batch size with optax's cross-entropy: its two summands are one objective (no weight "
          "tells them apart), so the SDE rules hold as under a squared loss")

case("batch-ce-adam-masked", batch.cross_entropy(masked=True), {"B": 8, "T": 4}, "b",
     {"init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0, "hp:lr": -0.5, "hp:eps": 0.5, "hp:rate1": -1.0,
      "hp:rate2": -1.0}, scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="batch-ce-adam with its cross-entropy averaged under a sample mask that the step passes to the loss as a "
          "numpy array, beside a z-loss of literal weight: the mask is a constant, so the loss stays one objective "
          "and the SDE rules hold (bug: the mask read as a weight split the loss and missed term:mul:grad:0 by -1/2)")

case("batch-ce-adam-mask-only", batch.cross_entropy(masked="only"), {"B": 8, "T": 4}, "b",
     {"init:W0": 0.0, "init:W1": 0.0, "init:wout": 0.0, "hp:lr": -0.5, "hp:eps": 0.5, "hp:rate1": -1.0,
      "hp:rate2": -1.0}, scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="batch-ce-adam with its cross-entropy averaged under a sample mask of ones the program fixes, alone: the "
          "mask's sum is B exactly, so the SDE rules hold as for the plain mean (bug: the sum read with a fluctuation "
          "B^1/2 missed term:div:grad:0 by -1/2)")

_ps = ("emb", "W1", "wout")
case("batch-embedding-adam", batch.embedding(), {"B": 8, "T": 4}, "b",
     {**{f"init:{k}": 0.0 for k in _ps}, **{f"hp:lr/{k}": -0.5 for k in _ps}, **{f"hp:eps/{k}": 0.5 for k in _ps},
      "hp:rate1": -1.0, "hp:rate2": -1.0},
     scaled={"B": 4, "T": 8}, group="P2 batch (noise regime)",
     note="An embedding lookup over the batch size: each row's gradient sums the positions that read it, over "
          "the shrinking batch axis, so the embedding takes Adam's SDE rule like every other weight")



def expected(c):
    """The case's hand answer where it is evaluated: a hyperparameter expected to change nothing (None) is
    read at the program's own value."""
    return {k: v for k, v in c["expected"].items() if v is not None}


def on_family(c, got, tol=1e-4):
    """The alpha in [lo, hi] at which an answer sits on its case's tie family, or None. A family is
    affine in alpha (every point of the interval is an answer), so alpha is read off the answer."""
    fam, (lo, hi) = c["family"]
    f0, f1 = fam(0.0), fam(1.0)
    alphas = [(got[k] - f0[k]) / (f1[k] - f0[k]) for k in f0 if abs(f1[k] - f0[k]) > 1e-12]
    if not alphas:
        return None
    a = sum(alphas) / len(alphas)
    if not lo - tol <= a <= hi + tol:
        return None
    return a if all(abs(got[k] - v) < tol for k, v in fam(a).items()) else None


def judge(c, got):
    """'PASS', 'PASS (alpha = a)' for an answer anywhere on a case's tie family, or 'FAIL {...}'. A
    hyperparameter expected as None changes nothing and must come back without an exponent."""
    want = dict(c["expected"])
    if c.get("family"):
        a = on_family(c, got)
        if a is not None:
            return f"PASS (alpha = {a:.3g})"
    bad = {k: round(got[k], 3) if k in got else None for k, v in want.items()
           if (v is None) != (k not in got) or (v is not None and abs(got[k] - v) > 1e-6)}
    return "PASS" if not bad else "FAIL " + str(bad)


def analysis(c):
    return Program(c["program_at"], c["base"], c["symbol"], scaled=c.get("scaled"))


def verify(c):
    an = analysis(c)
    points = [("", expected(c))]
    if c.get("family"):
        fam, (lo, hi) = c["family"]
        points = [(f"alpha = {a:g}", {**expected(c), **fam(a)}) for a in (lo, (lo + hi) / 2, hi)]
    notes = []
    for label, e in points:
        v = _violations(an, {k: e.get(k, an.written[k]) for k in an.hypers})
        if c.get("short"):
            # only the network at initialization may fall short
            order = shortfall(v)
            if order[0] or order[1]:
                notes.append(f"{label} short beyond the network at initialization {v[:6]}")
        elif v:
            notes.append(f"{label} violated {v[:6]}")
    what = "expected@steady" + (" (alpha = lo, mid, hi)" if c.get("family") else "")
    return f"{what} {'meets all' if not notes else 'VIOLATES'}", notes


def reject(c, step=0.5):
    """The other side of verify: each exponent moved alone by +-step from the known answer (the
    family's middle for a tie family) should miss some requirement. Returns the moves that still
    meet every one: a tie the case does not declare, or a requirement the calculus misses."""
    an = analysis(c)
    e = expected(c)
    if c.get("family"):
        fam, (lo, hi) = c["family"]
        e = {**e, **fam((lo + hi) / 2)}
    base = {k: e.get(k, an.written[k]) - an.written[k] for k in an.hypers}
    kept = []
    violations = lambda th: _violations(an, {k: an.written[k] + th[k] for k in an.hypers})
    if c.get("short"):
        # where some terms must fall short, a move is kept unless it is worse in the principle's order
        at = lambda th: shortfall(violations(th))
        order = at(base)
    for k in an.hypers:
        if k in c["expected"] and c["expected"][k] is None:
            continue                               # changes nothing: every move keeps every requirement
        for d in (step, -step):
            th = dict(base)
            th[k] += d
            if c.get("short"):
                if at(th) <= order:
                    kept.append(f"{k} {d:+g}")
                continue
            if not violations(th):
                kept.append(f"{k} {d:+g}")
    return kept


def solve(c):
    """The case solved as a user solves it (autop() from scratch at the steady state: the search, the
    principle's order where no exponents meet every requirement, the gauge along the exact symmetries),
    judged against its hand answer."""
    t0 = time.time()
    r = autop(c["program_at"], c["base"], c["symbol"], scaled=c.get("scaled"))
    verdict = judge(c, r.exponents)
    if verdict.startswith("PASS") and r.violations:
        # the hand answer's exponents, but they must also meet every requirement (or, for a short case, only the
        # network at initialization may fall short)
        if not c.get("short"):
            verdict = "FAIL (the answer misses requirements)"
        elif any(shortfall(r.violations)[:2]):
            verdict = "FAIL (short beyond the network at initialization)"
    line = f"steady {verdict} {time.time() - t0:6.1f}s"
    notes = []
    if r.violations:
        notes.append(f"violated {[(lab, round(d, 3) if isinstance(d, float) else d) for lab, d in r.violations[:6]]}")
    wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in r.intervals.items() if b - a > 1e-6}
    if wide:
        notes.append(f"intervals {wide}")
    if len(r.answers) > 1:
        notes.append(f"answers {len(r.answers)}")
    return line, notes


def main(argv):
    only_verify = "--verify" in argv
    flt = [a for a in argv if not a.startswith("--")]
    for c in CASES:
        if flt and not any(f in c["name"] for f in flt):
            continue
        t0 = time.time()
        try:
            line, notes = verify(c) if only_verify else solve(c)
            if "--reject" in argv:
                kept = reject(c)
                notes.append(f"single moves of 1/2 that still meet every requirement: {kept or 'none'}")
        except Exception as err:                  # a bug in the calculus: reported, and the other cases still run
            line, notes = f"ERROR {type(err).__name__}: {err}", [traceback.format_exc()]
        print(f"{c['name']:32s} {line} ({time.time() - t0:.0f}s)", flush=True)
        for n in notes:
            print(f"    {n}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
