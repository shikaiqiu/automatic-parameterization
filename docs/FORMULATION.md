# The AutoP formulation, as implemented (one-variable calculus + one condition)

This file states exactly what the code does, separates consequences of the principle from
conventions, and lists the open questions. The paper's Section 3 and Appendix A should match it.
Details of each rule: MATH.md §§2-6.

- [On one page](#on-one-page)
- [Each known rule is one comparison](#each-known-rule-is-one-comparison)
- [Objects](#objects)
- [Scales (autop/calculus/)](#scales-autopcalculus)
- [Requirements](#requirements)
- [Conventions (choices, not consequences)](#conventions-choices-not-consequences)
- [Open questions and limits](#open-questions-and-limits)

## On one page

The principle. AutoP chooses the exponents under which every term of every nonlinear instruction's
input sits at the instruction's own scale. Where no exponents allow that, the network at
initialization (initial weights, read at whatever earlier layers compute, with no learned change, gradient
or hyperparameter among a term's origins) gives way first: AutoP chooses the exponents under
which no term exceeds its instruction's scale and the fewest other terms fall short of it, every short
term by the least, and it names the terms that fall short. Stability needs no condition of its own,
because a value that grows meets, somewhere, a term that does not grow (the data, a coefficient added
on its own, a transcendental's scale 1), and that term then falls short.

What the words mean.
1. Nonlinear instruction: anything but a layout op, a sum or a product. A division is nonlinear in its
   denominator, a maximum or a minimum is a ReLU of the difference of its operands, and a comparison the unit
   step of that difference, homogeneous of degree zero, so that a select by it is what its cases share plus the
   rest of each case times its step, and a select of one value by its own step (a leaky ReLU written with where)
   is that value times a function of itself. A value times a function of itself (a normalization, GELU's x
   Phi(x), SiLU's x sigma(x)), and a sum of functions of one value one of which is nonlinear ((z + |z|)/2, which
   is relu(z)), is one instruction whose input is the value, inside which a transcendental keeps its scale 1
   (GELU's tanh still needs the value at order one). What instructions with no scale of their own (homogeneous
   ones, and the logarithm) compute from one value alone compares nothing: inside such an instruction, and from
   the parameters alone, where it is a parameter (item 3).
2. Own scale: 1 for a transcendental other than the logarithm, and the order of its input for a homogeneous
   instruction and for the logarithm, which is scale-free (log(n^s c) is s log n + log c).
3. Term: one product along the linear stretch that feeds the instruction, known by its factors' origins whatever
   path computed it, so that terms of the same origins are one term, wherever they are read. The origins are the
   data (with dropout's mask), each centered draw along a growing axis, one per array (a function of its key, as
   a nonlinear instruction's output is a function of its input), the outputs of earlier nonlinear instructions
   (each one), each objective's gradient (item 5), for each parameter on the way its initial value or its learned
   change, and coefficients (a hyperparameter, a learning rate and a decay's rate among them, or a literal), each
   a factor where it scales a term and a term of its own where it is added (Adam's epsilon, a clipping bound), but for
   a constant of order one added to a transcendental's output, part of that output's term as a library function's own
   constant is (1 + tanh(z/2) is a sigmoid's). A
   parameter is also what instructions with no scale of their own compute from the parameters alone (a weight's
   norm, its reciprocal, its logarithm, a gain times a direction), and a random array the program closes over (a
   power iteration's start, a fixed random projection), one that does not learn. A safeguard (a literal epsilon,
   a floor, a mask's sentinel, the branch that only an exact zero selects, and the branch that only a long loop's
   first steps take, where its step counter meets a literal, as in ADOPT and NovoGrad) is taken in its limit.
4. Loops: a loop adds its iterations' increments, so each origin's terms over the iterations are one
   term (the L blocks' learned terms over the depth). A carry's factor near 1 compounds into exp(-rT), a
   transcendental that no line of the program writes, so rT sits at scale 1 in every loop, of growing
   length or fixed (a parameter's weight decay is such a carry). A carry that each iteration replaces adds
   nothing up: a new value that does not read it (Adam's first moment at beta1 = 0) is each iteration's
   own, and a running maximum (AMSGrad's of the second moments, Adamax's of |g|) has the scale of the
   values it compares and depends on each of them as their average does.
5. Training: the outermost loop, judged at its steady state after many steps. A carry that decays at a rate of
   order one per step (a moment) sits at its fixed point there, having forgotten the first steps, while a
   parameter keeps every step. The backward pass is autodiff's, and differentiation is linear, so each objective
   (the loss's summands that one weight scales: a main loss, an auxiliary loss times its weight) gives one
   gradient, one origin, whatever paths autodiff takes, which what is computed from it alone keeps (its square,
   its norm, a moment), and a parameter's learned change has one origin per objective. Summands that no weight
   tells apart (the two of cross-entropy, logsumexp(x) - x[y]) are one objective: comparing them could pin no
   hyperparameter. A penalty made of the parameters alone (an L2 penalty written in the loss) is no objective:
   its gradient is the decay it couples into the update. A learned change meets a draw along a growing axis as
   data where it depends on the draw, a step whose change it holds having read it (an input drawn once, noise from
   one key at every step, a draw read at the first step and again after training, random features of one draw),
   and otherwise only incoherently: what is made with a draw the change does not covary with (noise new at each
   step h + sigma xi, an input drawn along the width at each step, a draw no gradient read, as the loss or a
   metric evaluated with noise, a centered function of such draws, random features of a fresh draw) is
   independent of the change, which was learned without it, so where a sum over that axis meets the two their
   product is no term: the draw reaches an instruction through the initial weights. Along fixed axes alone a draw
   is data, which a learned change meets as it meets any input. Everything else in the loop is
   compared like any other part of the program (Adam's epsilon against sqrt(v), a clipping threshold against the
   gradient's norm, a coupled L2's lambda p against the gradient, the network at a point the gradient moves, as
   in SAM).

Convention. Along a direction the principle leaves free (an exact symmetry of the program, or one that a
comparison breaks only where every requirement still holds, as global-norm clipping breaks the layers'
rescalings), AutoP moves the program's hyperparameters only as far as the gauge asks: each parameter's
output at its first use (where it, or a parameter computed from it, meets the data or an activation),
read with every multiplier at one, at order one at initialization, in order from the input. So the
multipliers carry what the principle asks of them (CompleteP's branch multiplier 1/L, a looped stack's
1/R), and a direction the gauge does not see either (the scale of a weight that is normalized before
use) stays where the program puts it. A hyperparameter that changes nothing at all, an exact symmetry on
its own (the learning rate and epsilon of a parameter whose gradient is stopped, as BART's final logits
bias), gets no exponent, like an input that no instruction reads (Result.unused, suite case
stopgrad-bias-adam).

What exponents cannot decide. Two things the principle asks for lie beyond exponents, and AutoP says so
instead of guessing. A program that starts on a saddle (a learned term that is a product of learned
changes, each short because the others are, as in linear attention without an output norm) leaves it
after ~ log n steps through a feedback whose sign exponents do not carry, so AutoP flags it (Q10). And a
coherent term whose prefactor is small can win on exponents while practical widths still follow the
incoherent one (QK-norm linear attention under SGD, fuzz_attn 487, whose first step persists in SGD's
weights, and DoRA's magnitude): AutoP returns the limit.

Why each clause is there (the program that fails without it).
- Every term at its scale: muP (the hidden learning rate, the readout's initialization), CompleteP's
  1/L, Adam's epsilon, the SDE batch rules, the context rules.
- Every term, which no origin can stand for: a residual stream adds a value and a branch computed from
  it, and the two share every origin, so asking only that each origin reach an instruction at its scale
  (tried) lets the branch swamp the stream. Linear attention over the
  context (fuzz_ctx 30 to 35) then also returns the attention left unnormalized with a readout S^-1
  smaller, where the embedding's own path falls S^-1 short at the logits. That weaker principle met the
  network at initialization outright (fuzz_attn 114 and 354, fuzz 363 and 368, the four short suite
  cases): the products of initial values alone are the terms that it spares, and those the order below
  lets fall short.
- No excess first: a transformer block without normalization (fuzz_attn 114) ties muP's short terms
  with a readout n^1/2 too large, where the logits diverge.
- A term known by its origins: the count does not depend on how a program writes one function (the
  output at initialization short at a softmax's max and at its exp, or a stream's term at a
  normalization's square and its division, is one term), the L blocks' learned terms are one term over
  the depth, and autodiff's paths do not cut a gradient into terms.
- The network at initialization first: the least total alone spreads a residual network's unavoidable
  shortfall over four tanh inputs at off-grid exponents (fuzz 363, 368), and on fuzz_attn 354 (SwiGLU, no
  normalization, Adam), where muP's three short terms are all the network at initialization along its
  skip paths, it prefers a point that gives up a quarter power of the embedding's learned change at the
  first layer. Feature learning makes the network's output at initialization vanish (TP4's dichotomy), so
  a term that carries learning, a gradient or a hyperparameter outranks one made of initial values alone,
  and maximal update is that order. Counting the short terms of the network at initialization decides
  nothing beyond it (the same answers on the suite, the 720 residual
  programs and the attention fuzzers).
- A value times a function of itself as one instruction, gated activations too: GELU written as
  x Phi(x) would otherwise split its output into the value's terms, so a plain GELU network's readout
  meets the network at initialization as a term of its own, short at muP (fuzz 484 and 485, tried by
  letting only homogeneous functions qualify).
- Normalization as one instruction: RMSNorm's square holds cross terms between uncorrelated features,
  short at every point, and Flax's nn.LayerNorm squares the stream's mean inside its variance, where a
  centered embedding row averages to n^-1/2 and a ReLU branch to order one (suite case flax-layernorm-adam).
  Only what is computed from the value alone is inside: Adam's floor max(v, eps^2) still compares eps^2,
  made from a hyperparameter, with v (fuzz_optim's floor programs).
- Division nonlinear in its denominator: Adam's epsilon against sqrt(v).
- A maximum as a ReLU of the difference, a coefficient added as a term: a clipping threshold against the
  gradient's norm (a ReLU's backward compares its input with an exact zero, which is no term).
- A comparison of two values as a step: optax's clip, select(|g| < c, g, g c / |g|), left its threshold free
  over [n^-2.9, n^1/2] where the same clip written with a min pins it at the gradient's norm.
- Own scale 1 for a transcendental: tanh's input W0 x at order one, RoPE's angle base ~ S, exp(A_log).
- Parameters computed from parameters: weight normalization and LAMB, whose norms of weights would
  otherwise compare a weight's learned change with its initial value entry by entry (n^-1/2 short at
  every point, as measured), while what the network sees is the change's action on the
  data, at order one, and autodiff's backward pass of the norm would cut the gradient into terms.
- Safeguards in their limit: a norm's literal epsilon (linear attention's output starts at n^-1/2), and
  optax's guard where(norm == 0, 1, ratio) and floor max(rms, 1e-3), read as terms, made optax.lamb return
  Adam's rates.
- exp(-rT) at scale 1: weight decay ~ 1/T, a state space model's decay ~ 1/S.
- Moments forget: the linear-attention blocks with a key norm (Q13, fuzz_attn 432, 435, 441, 483,
  489) whose family of answers came from a first step the moments kept.
- One term per objective: the z-loss and MoE balance weights at n^0 (Q11). Objectives by their weights:
  cross-entropy's two summands, split, compared a softmax summand with a noisy target summand at Adam's
  second moment over the batch size, short by B^1/2, where a squared loss met (suite case batch-ce-adam).
- The gauge: the exact symmetries (a ReLU's input scale against the next matrix). Read with every
  multiplier at one: a multiplier on a weight's input (gamma rms(o) W_o in the matrix-state depth case)
  shares a symmetry with the weight that a reading including gamma cannot fix, and the answer then
  depended on the search's path.
- What the gauge does not see stays: the scale of V in weight normalization.
- Every draw an origin of its own, and no term of it with a learned change that does not depend on it: an
  MLP with Gaussian noise added to a hidden layer at each step otherwise answered
  with the noise grown as n^1/2 and the hidden learning rate at n^-1/2, so that the change's product with the
  noise reached its scale, where training agrees with µP's learning rates, and read with the data the noise had
  no scale of its own to keep (its best strength, near n^0.5 in a sweep, is a regularizer's, which the
  principle does not judge) (rule tests noise-fresh-steps, noise-same-steps). The rule is read where the
  incoherence happens, at a sum over a growing axis that pairs a learned change with a value made with the draw,
  so that these spellings read alike: Gaussian dropout written as h + sigma h xi, a learned noise scale s xi, a
  readout written as a sum, a second phase of training (rule tests noise-dropout-sum,
  noise-learned-scale, noise-readout-sum, noise-two-phases), while an input drawn along fixed axes, which the first
  layer's change meets as any input, keeps its term (draw-fixed-axis). Whether the change covaries with a draw is
  read off the records at no level, by the covariance every product's mean is read with, a matrix's through what it is
  made of (MATH.md §7): the two covary, and the pairing is a term at every level, or they do not, and it is none. It is
  not read off when the draw was made, how often it is read or how it reaches the loop: the loss evaluated with noise
  after training, from a key of its own, in an evaluation loop or a helper called twice, or from a draw made before
  training, and a metric on a draw no gradient reads, read as the trained network (noise-eval, noise-eval-loop,
  noise-eval-jit-twice, noise-eval-before, noise-metric); noise drawn between two phases of training is data to the
  second (noise-between-phases); one draw broadcast along the steps, tanh of it computed in the step and random features
  of it are data to every step (noise-xs-same, noise-fn-same-steps, rf-same-features); a draw read at the first step
  only is data to the loss after training (noise-first-step, rf-first-step); and noise carried from one step to the next
  settles (noise-carried). Noise beside data in a program that does not train is held to the scale
  of what it is added to, as noise is in training.
- A random constant is a parameter that does not learn: spectral normalization's power-iteration start, read
  as a constant with a mean, summed V0's learned change against it coherently, n^1/2 too high (measured flat
  at the hand answer).

What AutoP finds under this formulation, on the paper's programs, HuggingFace's models as shipped, optimizers
and sizes with no hand rule, and how it was validated (the suite, the fuzzers, coordinate checks and transfer
sweeps): RESULTS.md.

## Each known rule is one comparison

How a parameterization is found by hand, step for step, is the principle applied at one instruction.
Nothing below uses more than the one page.
- Hidden initialization (µP, SP): the gauge (ReLU is homogeneous: its input's scale is a symmetry
  with the next matrix), or a transcendental's scale 1 (tanh: W0 x at order one).
- Hidden learning rate (µP: Adam n^-1, SGD n^0): at the same nonlinearity, the learned term
  (Delta W) x, summed coherently over the width, against the initial term W0 x.
- Readout initialization n^-1 and learning rate (µP): at the loss's softmax (scale 1), W_out,0 h and
  (Delta W_out) h, both coherent once h is trained, while the network's output at initialization (W_out,0
  times untrained features) is what Q8 is about.
- Adam's epsilon at the gradient's scale: Adam's division, sqrt(v) against epsilon.
- Attention multiplier 1/d (µP): at the softmax, the learned logits (Delta q) . k, coherent over d,
  at scale 1.
- Residual multiplier 1/L with Adam's epsilon and learning rate L^-1 (CompleteP): at the stream's
  next nonlinearity, the sum over the L blocks of each block's learned term against the stream.
- Batch size (the SDE rules, Adam's learning rate sqrt(B)): at Adam's division, the gradient's mean
  and its sampling noise against epsilon, over a loop of T ~ 1/B steps.
- Context length: a decay rate r ~ 1/S (SSMs, Gated DeltaNet) is exp(-r S) at its own scale, and RoPE's
  angle base ~ S (position interpolation) is the angle, a sine's input, at scale 1.
- Weight decay, independent (p - lr u - wd p) or coupled (g + lambda p, PyTorch's): the carry's
  rate over the T steps, the input of the exponential it compounds, at its own scale (wd ~ 1/T,
  lambda ~ 1/(lr T)).
- SAM's radius (muP^2, Haas et al. 2024: a layerwise rho ~ sqrt(fan_out/fan_in) with layerwise
  norms): at each nonlinearity of the forward pass at the perturbed point p + rho g/|g|, the
  perturbation's term against the weights' (the gradient one term, so the norm compares nothing).
- LoRA's learning rates (LoRA+, Hayou et al. 2024: under Adam, B's a factor n above A's): at the
  adapted layer's nonlinearity, the adapter's learned terms (Delta B)(A h) and B (Delta A) h, the
  first a sum over the fixed rank and the second coherent over the width, against the frozen weights'
  term W h.
- Weight normalization (W = g V / |V_i|): where W meets the data, W's learned change against its initial
  value, as for muP's W, with V's scale left as written. Under Adam V's learning rate is n^-1/2, and under
  SGD n^1, since SGD's step on W carries (g / |V_i|)^2 ~ n^-1 (measured flat from width 64 to 1024).
- LAMB and LARS over the width: the trust ratio |W| / |u| is the weight's entry scale, so the learning
  rates are muP's over it (n^0, n^-1/2, n^0).
- LAMB over the batch size: over T ~ 1/B steps, the drift at the next nonlinearity, with the trust ratio
  dividing out the B^1/2 that the noise puts in Adam's update, so the learning rate ~ B (measured), and
  LARS, a normalized step, sqrt B.
- One epsilon for every layer: Adam's division at every layer at once, met by moving muP along the ReLU
  network's rescaling symmetries to equal gradient scales (n^-2/3 for three layers).
- LayerScale's gain over depth: at the stream's next nonlinearity, the L blocks' learned terms against the
  stream, the gain in the multiplier's place (init and learning rate L^-1).
- Layer-wise learning-rate decay exp(-r (L - 1 - l)), ALiBi's slope, a warmup's length: each a
  transcendental's or a bound's input at its own scale over the axis it runs along (r ~ 1/L, slope ~ 1/S,
  warmup ~ T).
- Gradient clipping and a moving average of the weights over the batch size: the threshold against the
  gradient's norm, which the noise sets at B^-1/2, and the average's rate times T at scale 1 (rate ~ B).
- Weight standardization (each row centered and divided by its standard deviation, times a gain): weight
  normalization whose hidden gain carries the standardized row's norm n^1/2, so that gain starts and learns at
  n^-1/2.
- Spectral normalization (W = g V / sigma(V), sigma from power iteration): the spectral condition, |W| ~
  (fan_out / fan_in)^1/2, from the gains at first use (the input layer's n^1/2), and V's learning rates as for
  weight normalization (V0's change, at n^0, measured flat from width 64 to 1024, and short at n^-1/2).
- Gradient centralization and logit soft-capping under Adam: muP, the centered update still summing coherently
  against the next input, and the cap c in c tanh(z / c) at the logits' scale n^0.
- Parallel attention and MLP branches (GPT-J, PaLM): CompleteP over depth, muP over width.
- A looped (weight-tied) stack over its recurrences: at the stream's next normalization, the tied branches'
  initial and learned terms, coherent over the R applications, so the branch multiplier ~ 1/R, as CompleteP's
  ~ 1/L (the paper's looped transformer, one answer).
- Linear attention over the context: at the instruction that receives the readout, a state that sums S
  outer products coherently, so a normalization by 1/S, which the gauge places on W_o's initialization
  and learning rate with the multiplier kappa at one (the same network as the paper's kappa ~ 1/S).
- The MLP-Mixer over the context: the token-mixing MLP's activation, with S as its width, so muP along the
  token axis (initialization S^-1/2, learning rate S^-1 under Adam).
- A GRU's update gate over the context: the gate's (1 - z) carry compounded over S steps, an exponential
  whose input sits at scale 1, so the gate ~ 1/S, as Gated DeltaNet's decay and update rate.
The convention decides what the principle cannot, which point of an exact symmetry to report (the
gauge), and a numerical safeguard is read in its limit.

## Objects

- A training program: a JAX function of the initial parameters, the data and the hyperparameters
  that trains (as a loop over steps) and returns the loss of the trained parameters.
- Parameters: each initial array is a random vector or matrix (centered), a constant, or zeros, and a
  vector whose values have a mean that dominates their spread (a gain started near one, a log-spaced
  rate) keeps that mean.
- Sizes: the program is traced at n and 2n, and an axis (or loop length, or size-dependent literal)
  whose length changes by 2^e grows as n^e.
- Unknowns: an exponent s_ω for every hyperparameter ω: the initialization scale of every
  parameter, learning rates, multipliers, Adam's ε, decay rates 1-β, weight decays.

## Scales (autop/calculus/)

Each value is a record: its scale, the scale of its mean, its dependences on fresh Gaussians
(parameter vectors, Z-hats of initial matrices, the data source), its terms (degree parts, each a
record, reset at every nonlinear instruction) and, in depth analyses, parity components. Every scale
is a max-plus function of the exponents and carries its gradient, which gives the solver an exact
local affine model.

- Matrix products follow Tensor Programs (Z-hat: fresh Gaussian, sigma + s_x + E/2, and Z-dot: the
  coherent correction when the input depends on W^T y, 2 sigma + s_y + E).
- Products keep their factors (at most MAX_FACTORS) and sums their summands (at most MAX_SUMMANDS), so a
  moment can pair a factor that two values share, and moments are computed by Wick's rule on demand.
  Past MAX_SUMMANDS, a sum's smallest summands are kept as one summand that pairs through its dependences.
  Dropping them lost pairings that only they carried: from Newton-Schulz's
  second iteration on, Muon's update for the readout lost its alignment with the input layer's
  learned change along a residual stream, so that term came out n^-1/2 short at muP, where a
  two-layer net under Muon measures it flat in the width (64 to 2048).
  Nested sums are distributed at most MOMENT_DEPTH levels deep, and below that a record pairs as one
  variable through its dependences (validated lossless on every point where the uncapped calculus
  finishes).
- A value keeps at most DMAX_PARTS terms. Past the cap the smallest is summed into the nearest,
  which keeps each direction at the level of the largest term that carried it, and the lowest level
  is compared at every site like any other term, so the cap never hides a term below its input.
- Elementwise functions: Taylor expansion around the dominant part (homogeneous of degree y:
  s + (y-1) s_dominant, transcendental: each part at its own scale, plus phi(0)). A transcendental is
  never expanded at infinity: a point where its input exceeds order one fails the condition there, so
  how the calculus reads it decides no answer.
- Loops: a fixed point of the carry, where increments independent across iterations add e/2 and others e, and a carry
  that decays at rate r remembers min(n^e, 1/r) iterations and forgets its initial value when r n^e
  grows. Training is the outermost loop and is judged at its fixed point (steady state). A weight
  decay is such a carry's factor, found by its structure whether written independently of the
  learning rate (p - η u - λ p) or coupled to it (g + λ p): the part of the update that is the
  parameter's own value times a rate made of hyperparameters alone. The rest is what is learned (Δ).
  (It is the loop rule's carry, item 4 of the one page.)
  A carry that each iteration replaces is found from the body's data flow (a product with a literal
  zero cuts it): a new value that does not read the carry remembers one iteration, and a running
  maximum, max(c, x) or max((1 - r) c, x) with x not reading c, is of x's scale and depends on each
  iteration's x as their average over the min(n^e, 1/r) iterations it remembers does.

## Requirements

One condition (MATH.md §5, Q7): every nonlinear instruction receives every term of its input at
the instruction's own scale. Stability follows from it: a value that grows with the size meets, at
some instruction, a term that does not (the data, a constant of the program, a hyperparameter added
on its own, a transcendental's scale 1), and that term then falls below the input there, while a
value that meets no such term grows along an exact symmetry, which the gauge fixes.
(Checked: without stability bounds the suite meets, rejects every single move, has no
flat combined direction and solves uniquely, and so do picodo and Gated DeltaNet, once the calculus
keeps every term however far below the largest. Dropping terms more than 8 below hid the runaway of
a ReLU network under SGD, whose targets and initial weights fall far below its learned change.)
   - A term is one product of the linear stretch feeding the instruction: a factor per parameter
     used on the way (its initial value, decayed where a weight decay acts, or its learned change), the
     outputs of earlier nonlinear instructions (each one term), and the hyperparameters that scale
     it. A hyperparameter added on its own (Adam's epsilon) and data are terms, while a numerical
     safeguard (a literal epsilon much smaller than one, a mask's sentinel) is taken in its limit
     (Conventions). A learned change is one term, and so is the gradient (the derivative of the
     loss with respect to all the parameters at once, whatever paths autodiff takes to compute it)
     with what is computed from it alone. Every site inside the training loop is compared: the
     backward pass then compares nothing of its own, the update compares its constants and other
     terms with the gradient (epsilon against sqrt v, a clipping threshold against its norm, a
     coupled L2's lambda p), and the forward pass at the steady state is the trained network's.
   - Own scale: 1 for a transcendental (its input Theta(1)), and the order of the input for a homogeneous
     instruction (ReLU, a power, a division in a denominator of several terms, a normalization).
     The exponential exp(-r T) that a decaying recurrence compounds receives r T at its own
     scale: r T = Theta(1). This holds however the recurrence writes its factor (c - r c,
     (1 - r) c, exp(g) c, a data-dependent rate, a weight decay independent or coupled), whatever
     its hyperparameters are called, and whether the loop's length grows or is fixed: the condition
     is on the sum of the rate over the loop, not on one iteration's exp(g), nor on that exponential taken
     again elsewhere (an RG-LRU's input gain sqrt(1 - a^2), Mamba's zero-order hold (exp(dt A) - 1) / A).
   - A loop sums the increments of its iterations, and the sum is one term per origin: the current
     iteration's increment is one of its summands, not a term of its own.
   - No term is exempt: a product of initial weights times the trained input of its stretch adds
     coherently at the steady state (the attention logits' q0.k0, a block's initial output at depth),
     since training correlates the input with the weights.
   Judged at the steady state: the trained network after training, and the training loop's last
   step, where training's exponents stop changing as the size grows. The verdict steps training
   until they do (a point whose training never settles has no answer), while the search reads the traced
   steps, whose requirements it navigates, and only its answer is judged at the steady state. (Tried:
   a search at the steady state, with a point that does not settle read as diverged,
   still ends SGD programs with a squared loss and biases at points other than muP, which meets
   every requirement at the steady state there: the traced steps are a landscape the walk can
   follow, so the split is the search's, not the principle's.)

## Conventions (choices, not consequences)

- Gauge: along the directions the principle leaves free that move a parameter's first-use output, the
  output of the first instruction that uses each parameter is Θ(1) at initialization with every
  multiplier at one, imposed in order of first use from the input. A parameter's first use is the first
  instruction that applies it to a value not made of hyperparameters and constants alone (the data or an
  activation): a scaling by a hyperparameter, a constant multiplier written on a weight, or a sum of the
  parameter's own copies (schedule-free AdamW's (1 - beta) z + beta x) passes it on, and a first use
  that sees only zeros (a recurrent weight on a state started at zero) is read where that instruction is
  evaluated last. The program's exact symmetries are such directions, and so are the directions that a
  comparison breaks only where every requirement still holds: global-norm clipping breaks the layers'
  rescalings, but its threshold follows the gradient's norm along them, so the answer walks along them,
  one first-use output at a time, as far as every requirement allows (api._gauge_walk). The gauge fixes
  initializations, and the multipliers carry the scaling (CompleteP's convention): a reading that held a
  multiplier which scales the parameter's input, (gamma x) W, could not fix the symmetry the two share.
  The symmetries are found exactly from the instructions (autop/symmetry.py): rescaling the
  hyperparameters by c^v keeps the loss exactly when every value can be rescaled by c^(a_x) consistently
  with every instruction (products add exponents, sums/comparisons/max share one, powers scale it,
  transcendental inputs, nonzero literals and the loss are dimensionless), the null space of this linear
  system, projected onto the hyperparameters. Examples: relu's homogeneity (first layer against
  readout), a branch multiplier against its block's matrices (init, LR, eps), the attention multiplier
  against Wq or Wk, Wv against Wo, and the scale of a residual stream that only normalizations read.
- The data: every data leaf is one sample source whose entries have a centered part and a mean of order one (the
  input and target of a sample pair from one source), the same at every step, so successive batches share the
  mean's direction and are otherwise independent. Most answers do not turn on it, but one that sums a learned change
  against later inputs over a growing axis does: LoRA over its rank reads the adapter's update as coherent with the
  next inputs through that shared mean, where inputs that share no direction would make it a random walk
  (RESULTS.md, LoRA over its rank).
- Numerical safeguards (a normalization's literal ε, a mask's sentinel) are taken in their limit,
  ε → 0 and the sentinel → ∞: so they are no term, pin no symmetry, and decide a size only where
  what they guard is exactly zero (0/ε = 0). Counted as a size of order one, a literal 1e-6
  defeated any normalization whose input starts below order one (linear attention's output at
  n^-1/2), which practice never sees at its widths, and pinned scales nothing else in the program
  pins. A literal of order one is a term and pins what it meets. The code reads a literal as a
  safeguard when it does not change with the size and its magnitude is at most 1e-3 (float32's 0.001
  included) or above 1e6 (Interp.lit), and a constant the program closes over that holds one such
  value in every entry the same way. The literal safeguards in the suite and the fuzzers are a
  normalization's 1e-5 or 1e-6, a mask's -1e9 and the 1e-30 Adafactor adds to the squared gradient, and in
  optax's code the floor 1e-3 under a parameter's root mean square and Yogi's initial moments 1e-6.
  A safeguard times or over a constant is still one, where a constant is a value that no hyperparameter
  moves (picodo's epsilon, 1e-8 times a hyperparameter, is a term). A guard against an exact zero is a safeguard too:
  where(x == 0, a, b), or where(x <= 0, a, b) for an x that cannot be negative (a norm, a root mean
  square, tracked through roots, squares, exponentials and their sums and products, a ReLU's maximum left
  out, whose entries are exactly zero half the time), takes b wherever x is not exactly zero, through
  broadcasts and logical combinations of such guards, and a comparison with a small safeguard is one with
  zero. optax's LAMB guards its trust ratio this way, where(param_norm == 0 or update_norm == 0, 1, ratio),
  and joining the never-taken 1 with the ratio returned Adam's rates instead of LAMB's.

## Open questions and limits

Q13 (resolved under Adam by item 5). A family of answers in linear-attention blocks with a norm on the keys,
an output norm and a residual stream: every point of a one-parameter family met every requirement (the
readout's initialization n^(-1+t), t in [0, 1/2], with the epsilons following), because at the second
training step the first step's change meets the next backward signal coherently through the output norm.
The alignment is real but small (a cosine near 0.07 at widths 512 to 16384), so the family is genuine in
the limit of a fixed number of steps as the width grows, Tensor Programs' limit, and disappears where
training is read as long compared with log n steps, each moment at its fixed point. Item 5 reads training
so, and the six such blocks under Adam in the attention fuzzer (456, 462, 480, 483, 486, 489) solve to µP,
each with one answer (checked at). Under SGD the first step's change persists in the weights
themselves, so the family stays (fuzz_attn 487 meets every requirement along an interval in the query's,
key's and embedding's learning rates), the case "What exponents cannot decide" names: AutoP returns the limit,
with the interval where its starts end at two points of the family and as one of its points where they end at one
(the family is no direction free to first order there).

Saddles (Q10, resolved as a flag). Linear attention without a normalization of its output starts on a
saddle over the width, a learned term made of learned changes that are each short only because the
others are, which training leaves after about log n steps. At a fixed number of steps no exponents meet
every requirement, and AutoP says so. An output normalization (GLA, RetNet, Mamba-2, Gated DeltaNet)
removes the saddle, and the program solves to µP.

Q8 (resolved, in the one page). A residual stream read out without a final normalization carries the
network's output at initialization to the readout along the skip path, which no exponents keep beside
the learned terms. The network at initialization gives way first, and the answer is µP of the optimizer's
class with that term named as short.

Q14 (resolved, in the one page). What the network at initialization is. A term counts as the network at
initialization when it has an initial weight and no learned change, gradient or hyperparameter among its
origins (program.initial_only), the output of an earlier nonlinear instruction counting as one origin, its own
label, whatever its input held. The narrower reading, products of initial values alone with each such label
resolved through the terms of its instruction's input, would count W_out,0 W_2,0 h through a SwiGLU block,
with h the gated product after training, as learned, since h carries the learned changes of the weights
before it. µP keeps that term short by n^-1/2 (skip-swiglu-adam and skip-swiglu-sgd name it as short, the
gated product mul#2 among its origins), because the initial readout and the initial W_2 meet a trained h
incoherently, so under the narrower reading no exponents would rank µP first. What gives way first is the
network's initial weights read at whatever the earlier layers compute, trained or not.

Q15 (resolved for noise added to what the network computes, open for noise added to the parameters). Noise drawn
afresh at each step along a growing axis is an origin of its own, and where a sum over that axis meets it with a
learned change their product is no term (item 5): an MLP with noise on its hidden layers solves to µP, whose
learning rates training confirms, with the noise at n^0, however the noise is written. Its own term reaches the
next nonlinear instruction through the initial weights, so noise added just before the readout, with no nonlinear
instruction after it but the loss, is held at the loss's scale, n^1/2 under µP's readout (where training overfits, µP's learning rates with
each width's best strength placed it near n^1/2, while in online training µP with the noise at n^0 trained better). Noise the training loop adds to the parameters is the open part: stochastic gradient Langevin dynamics
adds a fresh draw times a noise scale to each step, and the calculus reads a trained parameter as two terms, its
initial value and its learned change, one term whatever computation made it (MATH.md §6), so the noise joins the
learned change. The noise alone then meets the learned change's requirements, and every learning rate is left free,
its interval the whole line (a three-layer MLP under SGLD over the width), while a random matrix added to a
matrix parameter (weight noise, a full-rank perturbation as SPSA and evolution strategies draw) is refused, as a
sum of two initial matrices at one scale is (MATH.md §10), and a rank-one perturbation u v^T is read (a zeroth-order training, whose
learning rates training confirms). Item 5 gives the learned change one
origin per objective, and the noise belongs to no objective. Giving it an origin of its own, a draw's, would
compare it beside the gradient's change, where one expects it at an initialization's scale and the learning rates
at µP. The change is not a relabelling alone, since the parts of a step that carry no objective's mark include
Adam's normalized step, a fresh term made from the gradient, which only the fresh term's inputs tell apart from
noise, as the gauge already reads them (Terms.made_from). The same keying merges each objective's change from an
earlier step into the first objective's (loops.two_terms reads a part's objective from its gradient mark, which a
change carried from an earlier step no longer has), so only the last step's change keeps an objective's own origin,
of the same scale at a fixed number of steps, and a resolution of Q15 would key earlier steps' changes by their
labels too.

Limits. A Kronecker-factored layer is refused: a factor's gradient sums over the other factor's index,
which needs dependences bound to value axes (MATH.md §10). Over a loop of growing length (the training loop
over the batch size, a stack over the depth), a carry that each iteration replaces in another way than
the two of item 4 is refused (a running minimum, which shrinks with the number of values it has seen, a
post-norm stack's stream), and the same programs solve over the width, where the loop has a fixed length.
A constant computed when the program is traced has the growth its values show between the two
sizes, so a table drawn at random there (a graph's adjacency) reads one draw's fluctuation as growth
unless the base size lets its statistics settle, a limit of tracing at two sizes that passing the table in
the data avoids. A maximum over many draws is read at their typical scale, which holds for the Gaussian
sources the calculus assumes and fails for heavy tails, as Adamax's maximum over its window shows over the
batch size (RESULTS.md). The records hold one scale per entry, so a value that is nonzero in a fixed number of
entries along a growing axis (the gradient of the k experts a top-k router chose out of E) reads as dense, and such
a scatter is refused, as are an elementwise map of outer products against an initial matrix, a sum of two
different initial matrices at one scale or of one matrix and its transpose, where the reading would drop a term, and
a band of fixed width along a growing axis (sliding-window attention over the context), whose holding fraction the
records do not size, and a one-hot over a growing axis times a value that varies (a cross-entropy over a growing number
of classes), whose gradient's spikes over a background of 1/n one scale per entry cannot tell apart (MATH.md §10). Any
instruction without a rule is refused by name. Measuring how about four hundred small programs grow found four
readings that stay approximations, a re-indexing along a growing axis (a roll, a reversal, a permutation) read as
pairing with the original entry by entry, a prefix sum summed again along its own axis read without its shared
increments, centering over a growing axis read as keeping the mean, and the derivatives of tanh and the logistic as
autodiff writes them read through the larger of two pairings that cancel (MATH.md §10, RESULTS.md).
