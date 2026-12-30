# AutoP: mathematical description

This file specifies the calculus that AutoP runs (`autop/calculus/`) and how `program.site_requirements` turns what it
computes into requirements on the exponents. The principle these requirements state, what its words mean and the
conventions beside it are in [FORMULATION.md](FORMULATION.md), the overview is in the README, and what the runs find is
in [RESULTS.md](RESULTS.md). Each rule names the function that implements it, and the rule tests
(`python -m autop.rule_tests`) and suite cases (`python -m autop.suite`) named beside a rule pin it.

- [1. Setting and notation](#1-setting-and-notation)
- [2. Records](#2-records)
- [3. Sums and products](#3-sums-and-products)
- [4. Nonlinear instructions](#4-nonlinear-instructions)
- [5. Terms and sites](#5-terms-and-sites)
- [6. Loops](#6-loops)
- [7. Constants, literals and numerical safeguards](#7-constants-literals-and-numerical-safeguards)
- [8. Eigendecompositions](#8-eigendecompositions)
- [9. Library constructs](#9-library-constructs)
- [10. Limits](#10-limits)

## 1. Setting and notation

**The size.** A training program is a JAX function `fn(params, data, hp)` that trains from the initial parameters and
returns a loss of the trained parameters. Let $n$ be the size that grows, which is the width, the depth, the number of
heads, the context length, the number of loop iterations, experts or nodes, or $b = 1/B$ for the batch size $B$ at a
fixed number of samples. We write $a \asymp n^{s}$ when $a$ is of order $n^{s}$ and call $s$ the scale of $a$, and an
exact zero has the scale `NEG` $= -10^{9}$, which stands for $-\infty$ (`records.NEG`).

**The two traces** (`trace.trace_pair`). The program is traced at the base sizes and at sizes where the symbol is
$r = 2$ times larger, or at the sizes that `scaled` gives (for the batch size, $B$ halves while the number of steps $T$
doubles, so that $b$ doubles). Code that does not reach the loss is removed (`trace.dce`), and `trace.Pair` zips the
two jaxprs instruction by instruction, raising `trace.StructureError` where the structure changes with the size. A
body that JAX traces once for two calls whose arguments agree in shape at the base size only (a norm of a vector over a
fixed axis of 64 and one over the width, 64 at the base) is copied for each call, which reads it with its own axes
(rule tests `shared-body`, `shared-body-width-first`). Every
axis of every variable gets the exponent $e = \log_r$ of its size ratio, to the nearest integer within $0.3$ (an axis
of $n + c$ entries, a fixed block of tokens beside $n$ others, reads $\log_2((2n_0 + c)/(n_0 + c))$ at the base $n_0$:
rule test `block-beside`), and so do the length of every scan ($e_L$),
every literal whose value changes between the traces, the root mean square of every constant the program closes over,
and the group counts of every convolution. A literal that is zero at one traced size and not at the other, or that
changes sign ($S /\!/ 64$ at a base of 32), has no exponent and is refused (rule test `carry-size-literal`), except
as the threshold an integer is compared with, a step against $S /\!/ 64$, which only moves which few steps take a case
and reads as the constant it is at the base size (rule test `carry-warmup-threshold`). A weight that the program cuts into blocks along a growing axis is traced
again as one weight per block (`unfuse.py`, §9).

**The unknowns** (`program.Program`). The hyperparameters are the initialization scale `init:<leaf>` of every parameter
leaf that `trace.classify` reads as random around zero (`gauss`), random around a mean that dominates its spread or
of one sign, whose mean however small adds up (`mean`, a gain started near one, a table $r^2$, $e^r$ or
$\mathrm{relu}(r)$ of a random $r$: rule tests `const-positive-square`, `const-positive-exp`, `const-positive-relu`), or
constant (`const`), and every scalar leaf `hp:<path>` of `hp`, a leaf that no
instruction reads getting no exponent. Their exponents as written are measured from the two traces (how a leaf's root
mean square grows, or for a draw that begins with the same entries at both sizes the factor between them, snapped to
the nearest quarter: `program._as_written`), and `Program.run(theta)` moves every exponent by
`theta` from them. An exponent that depends on the hyperparameters is a `records.D`, a float that carries its gradient:
scales are max-plus expressions in the exponents, so that forward-mode differentiation through them gives the active
affine piece, the `program.Lin` that the search's local model reads.

**What a record stands for.** Each value of the program becomes a record (§2), Tensor Programs' limit variable
power-counted: the entries of a vector along a growing axis are read as draws of one variable $Z$, and the record holds
the scale of an entry, the scale of the mean $\mathbb E[Z]$, and the scales at which $Z$ depends on the program's
independent Gaussian sources. Nothing is expanded into monomials of the sources, since a product's mean is its factors'
covariance, which Wick's rule computes when a sum needs it (§3). An instruction that repeats an earlier one on the
same values (the same primitive and the same parameters in both traces, or a call of a jaxpr that prints the same in
both, so that an arange of a fixed length is not one of the size that it equals at the base: rule tests
`cse-iota-twin`, `cse-call-literal`) is that value and gets its
record (`Interp.eval`), so that $\mathrm{relu}(a)$ written twice is one ReLU (rule tests `select-repeated-*`).

**The inputs** (`program.interpret`). A parameter leaf read as `zero` is an exact zero (LoRA's $B$ has no initial term).
A `gauss` or `mean` leaf with one growing axis is a vector with a fresh Gaussian of its own, centered for `gauss` and
with a mean at its scale for `mean`, a leaf with two or more growing axes is an initial matrix whose value axes are its
last two growing axes (a third, the block axis of a block-diagonal factor, is a batch axis of its products), and any
other parameter leaf, like every hyperparameter, is a deterministic scalar at its exponent. Every data leaf is the
program's one sample source, a record of scale 0 with a mean of scale 0 and a dependence of scale 0 on the data
Gaussian, so that the inputs and targets of one sample pair.

## 2. Records

`records.R` holds what the calculus knows about one value, by kind:
- `sca`, a value with no growing axis: `s`, the scale of the value, `m`, the scale of its mean (`NEG` where the mean is
  zero), and `dep`, which maps each fresh Gaussian $z$ to a pair $(d, \bar d)$, with $d$ the scale of the part of the
  value that depends on $z$ and $\bar d$ the scale of the mean derivative $\mathbb E[\partial x/\partial z]$ times
  $z$'s own size, Stein's coefficient, which covariances and the Z-dot term read,
- `vec`, a value with one growing axis `wax` (or `'slot'`, the slots of a scan, §6), with `s`, `m` and `dep` per entry,
- `pred`, a comparison's output, an indicator of order one with the compared value's dependences, which keeps that
  value in `outer[0][0]` and is named where it is decided (`true`, `false`), at a typical step or by whether the value
  it guards is an exact zero, §4,
- `mat`, a value with two growing axes: an initial matrix (`name`, its entry scale `sig` $= \sigma$, and `src`, the
  source axis each value axis was drawn along), its learned outer products `outer` $= [(u, v)]$ with $u$ along value
  axis 0, its outer maps `oms` (§3), an entrywise scaling `nsc` of the initial matrix along a value axis (weight
  normalization's $\mathrm{diag}(g/|V_i|)\,V$), and `flat` where the matrix is raveled into one axis,
- `had`, an entrywise product $M_1 \odot M_2$ of two matrices of which one is initial, kept whole until a sum reads it,
- `stack`, the per-step outputs `items` of an unrolled scan, which any instruction other than a scan reads joined,
- `spec`, `eigb`, `smat`, `eblk`, `halfL` and `halfR`, the records of an eigendecomposition (§8).

The scale of a record (`R.top`) is `s` for a vector or a scalar, and for a matrix the largest of its initial matrix's
scale (times its scalings), its outer terms' $s_u + s_v$ and its outer maps' entry scales. Any record may also carry
its terms (`terms`, §5), a sum's two operands (`ops`, which a carry's increment reads, §6), $d$ where the value is
known to be $1 + d$ (`one`, with the site of the exponential that made it, §6), parity components (`par`, §6), what is
known exactly of the value (a scalar literal's value `val`, a numerical safeguard `safe` and `small`, §7, a value that
cannot be negative `nonneg`, §4, and `neg_of`, the record a negation negates, a negation being a record of its own
with the scales of what it negates, or the comparison a `not` or an inequality negates, §4), which a layout carries, and
a permanent
identity `uid` for memo keys. A product keeps its factors, at most `MAX_FACTORS` $= 3$ of them, with a
deterministic scale `c`, and a sum keeps its summands, at most `MAX_SUMMANDS` $= 4$, so that a moment can pair a factor
that two values share (§3).

**Fresh Gaussians** (`records.Z`, hashed by creation order). A fresh Gaussian is a Gaussian parameter vector, the data
source, a random array the program closes over or a random draw read from bits (§7), or the Z-hat of an initial matrix
applied to a vector, which keeps the matrix's name and the source axis it contracts, its input record, the matrix's
scale and the exponent $E$ of the contracted axis. Two fresh Gaussians covary (`Products.zcov`) only where they are one
Gaussian $z$, at $2s_z$, or two Z-hats of one matrix $W$ in one orientation, applied to vectors $x$ and $y$, as in
Tensor Programs' $\mathrm{Cov}(\hat Z^{Wx}, \hat Z^{Wy}) = \sigma^2\, x \cdot y$,
$$\mathrm{Cov}(\hat Z^{Wx}, \hat Z^{Wy}) \asymp n^{\sigma_1 + \sigma_2 + \max(E + c_{xy},\ \frac12 E + s_x + s_y)},$$
with $c_{xy}$ the covariance of $x$ and $y$ (§3) and each use at its own scale $\sigma_1$, $\sigma_2$, since a copy of
a matrix scaled by a decay or a step size ($\lambda W$) keeps the matrix's name at a scale of its own. In a scan over
slots a slot-indexed Gaussian is also seen through views of the slots (`records.Rel`, §6).

**Sums, scalings and layouts.** A sum (`records.joined`) takes each scale at the larger of its operands' (the scale,
the mean, and both scales of each dependence), keeps the summands with a scalar broadcast along a vector's axis (a
matrix's too), and collects the terms. A difference $a - b$ is read as the sum $a + (-b)$, the negation a record of
its own with $b$'s scales (`Interp.negated`), and a summand and its own negation cancel exactly, so that a parameter's
distance from where it started, $x_T - x_0$, is its learned change (rule tests `dist-from-start`,
`dist-trained-matrix`, `dist-l2sp-grad`), while a start decayed by a factor is another record and stays
(`dist-decayed-matrix`).

**One array, one record.** The cancellation rests on a record being one array of the program. Only arithmetic shares
a record (a sum's summands, a product with exactly one, which is the same value, a select's summand common to its
cases, a scatter-add's table), and so does a layout that keeps the array's size (a reshape, a squeeze, a broadcast
that adds axes of length one, a type conversion). Any other instruction whose rule would return an input's record, or
keep its summands, makes another array (a broadcast that repeats entries, a transpose, a re-indexing, a sum, prefix
sum or maximum over a fixed axis, a contraction with ones, updates placed in a table), and `Interp.apply` gives that
output a copy (`records.copied`): a record linked to the input by `copy_of`, whose summands and terms are copies too,
which negates nothing, and whose alternatives' cases, which no sum cancels, stay its source's. `Interp.apply` also
copies an operand that an instruction itself broadcasts along axes of length one ($h_{:,\mathrm{None}} -
h_{\mathrm{None},:}$), and an output that would keep negating what an input negates (a branch whose one live case is
$-x$, a select that takes $-x$ by a comparison it reads as decided, $-x$ transposed so that its growing axis moves:
rule tests `either-lone-negation`, `decided-select-negation`, `transpose-negation-axis`). So $M - M^\top$,
$\mathrm{cumsum}(h) - h$, $x - \max x$ over a fixed axis and the pairwise differences of a sum read their scales, where
they would otherwise cancel to an exact zero (rule tests `one-array-*`). A copy that keeps the growing axis's entries
in place (a broadcast, a transpose, a sum or maximum over a fixed axis) is still its source's random variable, so a
moment pairs it with its source as with itself (`records._variable`, `Products.leafcov`), while a re-indexed copy (a
reversal, a slice, a lookup: `moved`) is another variable. Where each of a copy's entries comes from in its source is
its index map (`R.imap`), read off the program's own instruction run on the source's entry numbers (`Interp.index_maps`:
a reversal, a slice, a split, a transpose, a broadcast, a lookup by indices the program fixes, the case a select takes
in place), and where each entry of a placement comes from in its operands is its layout (`R.place`, `Interp.placed`: a
concatenation, a padding, a slice or entries updated at indices the program fixes), integer arithmetic on fixed
values folding as it goes (`Interp.fold`: jnp's normalization of a table's negative indices), each kept on the traced
pair across evaluations (`Interp.bound`). A lookup's fill is no entry of its source, whatever value the program fills
with (rule test `carry-fill-one`). Indices the program computes (a step counter's) leave the map unknown. So which of
a loop's carries' entries a value holds, entry by entry, is a computation (`records.entries`, §6): the carries' own
numbers, numbered across them, moved by the maps, negated by negations, combined by sums (two at one place: the carry
twice), and unknown through a sum or maximum over a fixed axis.

A join of alternatives (`records.either`: a branch's outputs, a select by a table of flags or of matrices, a
maximum's bound, the two sides of a comparison, a concatenation, a padding, a slice updated, a scatter that replaces
entries) takes the same scales but is no sum: it keeps its cases and no summands and is a record of its own, so
$\mathrm{cond}(p, x, 0) - x$ cancels nothing (rule test `cond-minus-branch`), concatenating $x$ and $-x$ (CReLU's
input) is no zero (`one-array-concat`), and a comparison's complement is no negation of a value ($\mathbf 1(p) +
\mathbf 1(\neg p) = 1$, rule test `complement-sum`). Its terms, and the parts of each, join as alternatives too
(`records._summed`), so that a later sum cancels none of them, and a moment distributes over its cases as over a sum's
summands (`products._distributed`: $\sum_i \mathrm{cond}(p, x_i y_i, 2 x_i y_i)\, x_i y_i$ reads $n$, rule test
`alternatives-moment`). Beyond these, the calculus never subtracts:
a sum is negated summand by summand, $-(a + b) = (-a) + (-b)$, so
that a moment still pairs each summand (rule test `neg-sum-pairs`) and a carry's decay $-r\,(h - x)$ is still found
(rule test `ema-minus-sum`), and the one cancellation it makes is that of two values near one (§6). Past `MAX_SUMMANDS` a sum keeps its largest summands and the carries of a running scan
(§6) and joins the rest into one summand that pairs through its dependences, as every variable does (rule test
`muon-pairing`). A sum of matrices keeps the initial matrix of the largest scale with the scalings of its copies
summed, at most eight outer terms, the largest for each pair of row and column signatures (their kinds and Gaussians,
`records.merged_outer`), and its outer maps merged by the axes along which they depend on a Gaussian (none, rows,
columns, both: `OM.grouped`), each group keeping its own mean (maps of one group merge, their mean the largest of
theirs: §10). A vector joined to a matrix along one of its value axes, which the instruction tells (added, selected or
concatenated), is the outer product of it and a constant along the other, its mean and dependences kept (a softmax's
row sums subtracted in its backward: rule tests `vector-plus-matrix`, `vector-plus-matrix-matvec`,
`vector-select-matrix`, `vector-concat-matrix`), also where it was spread over the matrix's shape and laid out again
(`spread-vector-again`), and in a long sum's capped tail (`capped-tail-vector`), and a scalar a constant outer map at
its scale. A vector that fills a fixed number of entries along the other axis (a column concatenated beside a matrix
or written into one, an attention sink's logit beside the scores) is spread over that axis as well: its entries keep
their scale, which the instructions that read them compare, and a sum over that axis counts it once per column (§10).
A product with a deterministic scalar of scale $c$ (`records.shifted`) adds $c$ to every scale of the record,
and a layout instruction (`records.relaid`) moves the record's axes and keeps everything else, a matrix keeping its two
value axes through any layout of its other axes. An instruction that keeps its operands' values (`prims.SAME`: a
conversion of type, a copy, `device_put`, `stop_gradient`, an optimization barrier) passes each of several operands
through as its own output, a comparison as a comparison (rule tests `barrier-two-steps`, `device-put-two`).

## 3. Sums and products

**Sums over a growing axis** (`Products.reduce_width`). The sum of the $n^{E}$ entries of a vector $u$ is coherent
where its mean leads and grows as the square root of the axis otherwise,
$$s = \max\big(E + m_u,\ \tfrac12 E + s_u\big),$$
and the result is a scalar with its mean at its scale and no dependences, the number that a sum over a width converges
to, or the size of its fluctuation. A contraction of two vectors over $n^E$ entries (`Products.dot`) is the sum of
$u_i v_i$, whose mean is the covariance of $u$ and $v$,
$$s = \max\big(E + \mathrm{cov}(u, v),\ \tfrac12 E + s_u + s_v\big),$$
and so is a contraction of a vector with a record that does not vary along the summed axis (a table, an adjacency or a
mask the program closes over, `Interp._rule_dot_general`), while a sum over axes that do not grow keeps the record. A
contraction with an exact zero, of any kind, is zero (D-Adaptation's raveled gradient against its accumulator at the
first step, rule test `vdot-zero-flat`).

**Covariances** (`Products.cov`, `Products.leafcov`). $\mathrm{cov}(u, v)$ is the scale of $\mathbb E[Z^u Z^v]$ at
leading order. Where $u$ or $v$ is a product or a sum it is a moment of their factors, it is at least the sum of their
matched parity components (§6), and otherwise it is the larger of $m_u + m_v$ and, over every
pair of a dependence $z_1$ of $u$ and $z_2$ of $v$ on one Gaussian or on two Z-hats of one matrix,
$$(e_1 - s_{z_1}) + (e_2 - s_{z_2}) + \mathrm{Cov}(z_1, z_2),$$
where $e_1$ and $e_2$ are the scales at which the two dependences enter (`Products.pair_sizes`): the mean slopes
$\bar d$, the first Hermite term, which leads for an aggregate of many Gaussians (a growing axis, the slots of a scan),
and for one slot's own weights in a scan over slots, a random variable of fixed size whose Hermite orders are all of
one size, the full scale $d$, provided the other value depends on every slot Gaussian this one does.

**Moments** (`Products.moment`). $\mathbb E[\prod_{r \in S} Z^r]$ at leading order follows Wick's rule: a sum among the
factors is distributed over its summands, largest first, through at most `MOMENT_DEPTH` $= 2$ nested sums, below which
a record pairs as one variable through its dependences, a product is replaced by its factors and its deterministic
scale, and the first factor either contributes its mean times the moment of the rest or pairs with another factor
through their covariance, times the moment of what remains. The parity components (§6) do not replace it: they pair
one entry's own Gaussians, while two products of aggregates of matrices whose factors correlate across them,
$\sum_i (Wx)_i (Vx)_i (Wy)_i (Vy)_i$ for $y = x + z$, pair through $\mathbb E[(Wx)(Wy)]\,\mathbb E[(Vx)(Vy)]$, which
only the moment reads ($n$, measured $1.00$, where mean slopes and parity alone read $n^{1/2}$: rule test
`wick-aggregates`).

**Elementwise products** (`Products.mul`). A product with a deterministic factor (a scalar with no dependence, or a
vector with none and a mean at its scale) shifts the other factor by its scale. Otherwise $uv$ has the scale
$s_u + s_v$ and the mean $\mathrm{cov}(u, v)$, keeps its factors, and depends on each Gaussian $z$ through
$$d = \max\big(d^{u} + s_v,\ s_u + d^{v}\big), \qquad \bar d = \max\big(\bar d^{u} + m_v,\ m_u + \bar d^{v}\big),$$
writing $(d^u, \bar d^u)$ for $u$'s dependence on $z$ and $(d^v, \bar d^v)$ for $v$'s.

**Initial matrices** (`Products.atom_matvec`). An initial matrix $W$ of entry scale $\sigma$ applied to $x$ along an
axis of $n^E$ entries gives a fresh Gaussian, the Z-hat,
$$\hat Z^{Wx}:\quad s = \sigma + s_x + \tfrac12 E,$$
centered and keyed by the matrix and the source axis it contracts. Where $x$ depends with mean slope $\bar d$ on a
Z-hat $z$ of the same matrix in the other orientation (so that $x$ is built from $W^\top y$), the Z-dot term adds $y$'s
record at
$$\dot Z^{Wx}:\quad s = \sigma + \sigma_z + E + \bar d - s_z + s_y,$$
which for $x = W^\top y$ is Tensor Programs' correction $2\sigma + s_y + E$ (rule tests `pair`, `zdot`, `zdot-sum`,
`zdot-mean-partner`, `zdot-other-centered`, `two-directions`). A scaling of the initial matrix along a value axis
multiplies $x$ where it lies along the contracted axis and the result where it lies along the kept one.

**Outer products** (`Products.matvec_parts`, `Products.matmat`). Two vectors contracted over an axis that does not grow
into two growing axes, a gradient $\sum_i g_i x_i^\top$ over samples $i$ (per block of a block-diagonal factor), are an
outer term $(u, v)$ of a matrix, and so are the kernel gradient of a convolution and an outer product written with
broadcasts (§9). An outer term acts on a vector as $(uv^\top)x = u\,(v \cdot x)$, the far factor shifted by the scale
of the dot product. A product of two matrices over one axis passes each outer term of either factor through the other
matrix $M$, $(uv^\top)M = u\,(M^\top v)^\top$, ranking the candidate terms by their scales and Gaussians and building
only those it keeps (`records._Sum`, `records.merged_outer`: building every candidate first made the paper's Muon
transformer's check take 168 s where it takes 108 s), and a product of two initial matrices over one axis is
refused. Over both axes (a
`vdot`, or two raveled matrices, which keep their scalings along an axis and stay raveled times a scalar, an F-order
ravel being the ravel of the transpose and a raveled matrix laid out on two axes again unraveled) the product is a
scalar, entry $(i, j)$ against entry $(i, j)$, the second matrix transposed first where the contraction crosses their
axes (einsum `ij,ji`), the largest of its pairings: an outer term against the other matrix, $u \cdot (Mv)$, two initial matrices
that are one matrix aligned at $\sigma_1 + \sigma_2$ plus, along each axis, the dot product of the two sides' scalings
along it (a constant one where a side has none, so $\sum_{ij} W_{ij}^2$ is at $2\sigma + E$ and $\sum_{ij} a_i b_i
W_{ij}^2$ at $2\sigma + E_1 + \mathrm{dot}(a, b)$, as `Products.had_rowsum` reads its rows), two other initial matrices at
$\sigma_1 + \sigma_2 + \frac12 E$ with $\sigma$ an initial matrix's scale times its scalings (`R.init_scale`), an
outer map (below) of entry scale $s$ against an initial matrix at $s + \sigma + \frac12 E$, and two outer maps whose
product has the entry scale $s$ at $s + E$ where both of its conditional means lead, $s + \frac34 E$ where one exists
without both leading, and $s + \frac12 E$ where neither does (rule tests `same-matrix-scalar`,
`same-matrix-two-scalings`, `rows-scaled-square-sum`, `scaled-matrix-other`, `crossed-outer-maps`, `raveled-reshaped`,
`raveled-F-order`).

**Outer maps** (`records.OM`). An elementwise function of an outer-product matrix, Tensor Programs' outer nonlinearity
(Adam's $m/(\sqrt v + \epsilon)$, the polynomials of Newton-Schulz), is an outer map: entry $(i, j)$ is a function of
row $i$'s and column $j$'s factors, recorded by its entry scale $s$, the scale $m_r$ of an entry's mean over rows with
the column held fixed and $m_c$ over columns with the row held fixed, and dependences along rows and along columns,
each with its mean slope taken with the other index held fixed, so that a column sum holds row $i$'s factors fixed and
$\mathrm{sign}(\delta_i x_j)$, for a layer's backward signal $\delta$ and input $x$, still sums coherently against $x$.
For $uv^\top$ (`OM.of_outer`), $s = s_u + s_v$, $m_r = m_u + s_v$ and $m_c = s_u + m_v$, and the row dependences are
$u$'s shifted by $s_v$. A function acts on an outer map by the rules of §4 (`OM.func`), a product of outer maps
multiplies their entries with conditional means from the covariances along each axis (`Products.om_mul`), a quotient of
two matrices is the numerator's outer map shifted by the denominator's scale (`Interp._div`), and an initial
matrix's own entries are an outer map with no mean and no slope (`Products.as_om`). Applied to a vector $x$ along its
columns, $n^E$ entries (`Products.om_matvec`), an outer map sums coherently where its column mean meets $x$'s mean, or
where its column dependences covary with $x$'s at the scale $\mathrm{cov}_c$ (`Products.axis_cov`), and as the square
root otherwise,
$$s' = \max\big(E + \max(m_c + m_x,\ \mathrm{cov}_c),\ \tfrac12 E + s + s_x\big),$$
keeping the mean and dependences of its rows (and the same with rows and columns exchanged).

**Matrices entrywise.** A matrix times a scalar or a deterministic vector is shifted by that factor's scale, times a
test is the matrix or zero at the matrix's scale, and times a vector along one of its axes (`Products.times`) is an
outer map whose other factor is a constant, the vector being kept, for an initial matrix, as its scaling along that
axis, while any other product of a matrix and a vector with dependences is refused. An entrywise product of two matrices
of which one is initial ($W \odot W$, Adam's square of a gradient that holds the parameter, weight normalization's row
norms) stays `had` until a sum reads it, through a scaling by a deterministic scalar too (rule tests `init-entrywise`,
`init-entrywise-scaled`). Over both axes it is the `vdot` above, over one axis `Products.had_rowsum` sums it term by
term (the initial matrices' own part at $E + \sigma_1 + \sigma_2$ with a mean where they are one matrix in one
orientation and at $\frac12 E + \sigma_1 + \sigma_2$ where they differ, a matrix against its own transpose, $\sum_j
W_{ij} W_{ji}$, being such a fresh sum: rule test `row-dot-transpose`), an initial matrix against an outer term as $u_i
(Wv)_i$, two outer terms as $u_i u'_i (v \cdot v')$), and any other instruction reads it entrywise as an outer map
(`Products.had_mat`). A matrix summed over its axes (`Products.mat_sum`) factors an outer term into its vectors' sums,
sums an outer map coherently along an axis where its conditional mean leads, and sums an initial matrix to $\sigma +
\frac12 E$ over both axes, $\sigma$ its scale times its scalings (a fresh sum of the entries, rule test
`matrix-sum-scaled`) and, over one axis, to the matrix applied to the constant vector $\mathbf 1$, a fresh Z-hat at
$\sigma + \frac12 E$. A raveled matrix summed over its one axis is summed over both of its axes (rule test
`raveled-sum`).

**Convolutions, lookups and slices** (`Interp._rule_conv_general_dilated`, `_rule_scatter`, `_rule_slice`). A
convolution over a window of fixed size is, for scales, a product over the channel axis: a kernel against an activation
is a matrix-vector product that contracts the input channels, and two activations contracted over the batch and the
window are an outer product, the kernel's gradient. A fixed number of groups contracts each group's channels, whose
count grows as all of them do, so that a grouped convolution reads as a dense one, and a number of groups that grows is
refused. A lookup reads rows with the table's record, and the scatter-add that transposes it sums the update's growing
axes that the table lacks (an embedding's gradient over the context, rule test `scatter-add`) and its shrinking ones
(below), while each position lands in its own row where the update's growing axes match the table's (rule test
`take-along-axis`). A slice, a pad, a concatenation, a dynamic update or a split is the join of its live operands, so
that a slice reads as the vector it was cut from (§9, fused projections), and the start indices of a dynamic slice or a
dynamic update (a step counter, a data index) are no operand of the value it moves (rule tests `dslice-index`,
`fori-stacked`).

**A shrinking axis.** Over the batch size the symbol is $b = 1/B$, and the batch axis has the exponent $E = -1$. A sum
over a shrinking axis (`Products.shrink_sum`) and a contraction over one (`Interp._rule_dot_general`) keep the mean
part at $E + m$, with $m$ the mean or the two operands' covariance, and the fluctuation at $\frac12 E + s$, which leads
since $E < 0$, and the result stays centered in the samples, each dependence at its scale plus $\frac12 E$ and its
slope plus $E$ (each times the other operand's scale or mean). With parity components on (§6), the mean is even and the
fluctuation odd in the data source, drawn afresh at every step, so that a loop over steps sums it incoherently. A value
the program fixes (a constant mask of floats, bools or integers, a literal) is the same in every sample, so its sum over
the batch is the mean part alone (`Products.shrink_sum`), and a mask of 0s and 1s with as many 1s at both traced sizes
has its mean at its rms squared (`Interp.constant`): a mask of ones sums to $B$, a one-hot mask to 1, and a mean under a
mask of ones, $\sum_i m_i \ell_i / \sum_i m_i$, divides by $B$ as `jnp.mean` does (rule tests `mask-count`,
`mask-onehot`, `mask-count-bool`, `mask-onehot-bool`, suite case `batch-ce-adam-mask-only`). An integer sum of such
values is their count, no bookkeeping, and a bool mask converted to count it keeps its record. A value
the program computes keeps its fluctuation even where it depends on no Gaussian: integer data (token ids, labels)
differ from sample to sample, and a language model's batch noise comes from them, and so does a count of a class's
samples, however it is written (a scatter-add of ones at the tokens' positions, rule test `scatter-count`).

## 4. Nonlinear instructions

**Functions of one value** (`Products.func`). A homogeneous function $\phi(u)$ of degree $y$ has the scale $y\,s_u$ and
shifts every dependence by $(y - 1)\,s_u$, the slope $\phi'(u)$ times the part of $u$ that depends on $z$. A
transcendental is read by its linear term at the scale $s_u$, and one with $\phi(0) \neq 0$ (`prims.UNIT_AT_ZERO`: exp,
exp2, the logistic, erfc, cos) adds the constant $\phi(0)$, a mean of order one, so that $s = \max(s_u, 0)$ (rule test
`exp-small-mean`), while an input above order one fails its site's requirement (§5), so that the reading there decides
no answer. An odd function keeps its input's mean, none for a centered input, an even one (cos) passes the mean slope
its odd derivative takes on its input, none for a centered input (rule test `cos-even`), one with $\phi(0) = 0$ that is
not odd (expm1, log1p) has its input's mean
and that of its quadratic term $\phi''(0)\,u^2/2$, at twice the input's scale for a small input (`Interp.vanishing`,
rule test `exp-minus-linear`), any other function has a mean at its scale, and a function whose derivative is odd (an
even one) passes the mean slope that derivative takes on its input, none for a centered input, so that a covariance
through it vanishes at first order (rule tests `odd-mean`, `adam-like`, `relu-mean`), while one of an input with a
mean passes its slope's mean, shifted by $m_u - s_u$ for a homogeneous one, the scale of $E[\mathrm{sign}(u)]$, and
by $\min(m_u, 0)$ for cos, the scale of $E[\sin u] \approx E[u]$ while the input is small (rule tests
`square-uncentered`, `abs-uncentered`, `cos-uncentered`, `cos-small-mean`: the square of a ReLU's output, $|1 + x|$,
$\cos(1 + x)$ and $\cos(a x + a)$ for $a$ of $n^{-1/4}$ have slopes with a mean). The
instructions (`Interp._rule_*`) read as follows:
- odd transcendentals: tanh, erf, erf_inv, atan, sinh, asinh, sin and tan, and atan2, the arctangent of the quotient,
- transcendentals with a mean: the logistic, exp, exp2, log1p, expm1, erfc, cos, cosh, and a power with a traced
  exponent that is no compounding (§6),
- the logarithm, which is scale-free, $\log(n^s c) = s \log n + \log c$: of order one with its slope $1/u$, so that a
  log of a sum over $n$ entries is of order one up to a log (rule test `log-scale-free`), except that $\log(1 + d)$ of
  a value known to be $1 + d$ with a small $d$ (§7's ones) is $\mathrm{log1p}(d)$ (rule test `log-near-one`). Its
  $s \log n$ is kept beside (`R.logn`), as the range of $s$ over the entries: added by sums (a sum of $k$ entries over
  a fixed axis, $k$ times), flipped by a negation, carried by a layout, a fixed-length loop and a constant coefficient
  (a literal that follows the size, $\log S / n$, leaves a value the log no longer leads, and a literal that is $c \log
  n$ at both traced sizes, $\log n$ folded into the program, holds $c$: `trace.Pair.logs`), spread over a select's or a
  concatenation's cases (a case of $-\infty$ excluded) and over a prefix sum's $1$ to $k$ terms, and none through a
  loop over a growing length, whose logarithms add up to a count that follows the size (rule tests
  `exp-cumsum-negative`, `exp-negated-select`, `exp-masked-inf`, `literal-log-n`, with $\log 2$ in `jnp.log2` folded to
  its value as arithmetic of literals is: `exp2-log2`). A transcendental turns it back into a factor of the size by
  how fast it grows at either end of its range (`prims.LOG_RATES`), at the end of the range of $s$ where that factor is
  largest: $\phi(x + s \log n)$ is
  $n^{a s}$ or $n^{b s}$ times $\phi$'s value at order one where $\phi(t) \sim e^{a t}$ as $t$ grows and $e^{b t}$ as it
  falls, $e^{x + s \log n} = n^s e^x$, $\mathrm{expm1}$ and $\cosh$ alike where $s > 0$, the logistic $n^s$ where $s <
  0$ and one where $s > 0$: $e^{x - \mathrm{logsumexp}(x)}$ is a softmax, each entry $1/n$, and $e^{\log(1 + x^2) / n}$
  is of order one (rule tests `exp-minus-logsumexp`, `exp-of-log`, `exp-small-log`, `exp-select-logs`,
  `exp-mean-logs`, `expm1-log`, `cosh-log`, `sigmoid-log`),
- homogeneous functions: sqrt ($y = \frac12$), rsqrt ($-\frac12$), cbrt ($\frac13$, odd: MADGRAD's cube root, rule
  test `cbrt-odd`), abs ($1$, even), sign ($0$, odd), square and
  integer powers (odd or even as the power is, an initial matrix squared being
  $W \odot W$, and a float literal that is an integer, `x ** 3.0`, read as that integer: rule test `pow-float-odd`),
  the first power `x ** 1` that autodiff writes for the derivative of a square (a squared loss's residual, a penalty's
  $\lambda w$) being $x$ itself, whose input is compared as that square's input is, since the program may have dropped
  the square's value (the loss at SAM's perturbed point, differentiated and never evaluated: rule test `sam-readout`),
  a power with any other literal exponent $y$, and a power with a traced exponent $x^p$ (a learned one) read at degree
  one, with no Taylor series at 0, where it vanishes (rule test `traced-power`),
- a function of a matrix is an outer map (§3), the same rules applied to its entries: $\phi(0)$ of a transcendental
  joins it as a constant matrix (rule test `exp-of-outer`), which sums and products keep apart from the matrix's
  varying part, as they keep every outer map apart by the axes along which it depends, a product multiplying each part
  by the other operand's ($\sum_{ij} e^{M_{ij}} M_{ij}$ keeps $M$'s coherent sum, and so do $(e^M + 1) M$, a softmax of
  $M$ times $M$ and $e^M$ times a vector along each axis: rule tests `exp-outer-times`, `sigmoid-outer-times`,
  `exp-outer-grad`, `exp-plus-one-outer`, `softmax-outer-times`, `exp-outer-by-vectors`), and an even function's slope
  keeps the mean it takes on an input with a mean, through a row's mean or a column's.

**A power by a table of exponents** (`Interp._rule_pow`): $x^{p}$ with $x$ a scalar or a vector and $p$ a table the
program fixes (RoPE's frequencies $b^{-2i/d}$, written `base ** (-arange(0, d, 2) / d)`, polynomial features) moves each
entry by its own power of $x$, of which the smallest and the largest exponent of each kind, even, odd and neither, give
every entry's scale and mean between them (a power of 0 the literal 1: rule tests `pow-table`, `pow-table-int`,
`pow-table-interior`, and a matrix's entries raised to an array of one exponent are its power, `pow-matrix-fixed`). It
is a table of $x$'s powers (`records.table`), a family of values, one in each entry: an instruction entry by entry
(`prims.ENTRYWISE`: a function, a quotient, a sum or a product, a negation, a maximum against a floor, a layout) on a
table and values that are no table is each member's (`Interp.apply`), and tables placed side by side hold every member
of each: LLaMA's `1 / base ** (arange(0, d, 2) / d)` reads its entry of power 0, 1, as `jnp.reciprocal`, `**
-1.0`, YaRN's `1 / (factor * base ** e)`, `exp(-f)` and `1 / maximum(f, c)` do (rule tests `pow-table-recip`,
`pow-table-reciprocal`, `pow-table-scaled`, `pow-table-neg-exp`, `pow-table-floor`), Gemma's `positions / base ** (2
arange(0, d / 2) / d)` reads its first entries, the positions (`pow-table-positions`), and an activation's quotient by a
table or the reciprocal of its powers each member's (`pow-table-activation`, `pow-table-poly-recip`). Any other
instruction (a sum over the table's entries, a prefix sum, a contraction) reads a table as one of its members,
the largest, which is no table any more (rule tests `pow-table-cumsum`, `pow-table-excl-cumsum`). A select's, a branch's, a padding's or a maximum's cases are no table: one case may be taken
only where the program discards it, as the 1 that JAX's safe division `where(m, a / where(m, d, 1), 0)` divides by,
so a quotient by them reads by their larger case (rule test `safe-div-mask`). Arithmetic on values the program fixes
is folded to their values, integers and floats alike (`Interp.fold`), and a value's values are read in its own dtype
and shape, through a copy that repeats its entries (`Interp.value_of`), so that such a table's values are known
through a conversion, a reshape or a broadcast (rule test `pow-table-reshape`), while a reshape that reorders first (an
F-order ravel) is another array, whose values the fold gives (`pow-table-ravel-f`). Over the context length the first
frequency is 1 whatever the base is, so RoPE's angles grow as the positions do and no base alone meets, in every
spelling tried (float and integer aranges, numpy, linspace, reshapes, the
reciprocal's spellings, HF Flax LLaMA's sincos table, Gemma's `apply_rope`, GPT-NeoX's partial rotary).

`prims.OWN_SCALE` lists the instructions with a scale of their own (§5): exp, exp2, expm1, log1p, tanh, the logistic,
erf, erfc, erf_inv, atan, sinh, asinh, sin, cos and tan. The logarithm has no scale of its own, being homogeneous of
degree zero, and every other nonlinear instruction is homogeneous.

**Division** (`Interp._div`). A quotient $x/q$ by an exact zero, or of one, is zero. A quotient by a scalar, or by a
vector with no dependence, shifts the numerator by the denominator's scale and keeps its dependences, so that a norm,
whose sum over the width has no dependences (§3), acts as a size (rule test `norm-division`). A quotient by a vector
$q$ with dependences is the product with $q^{-1}$, homogeneous of degree $-1$, whose mean is then
$\mathrm{cov}(x, q^{-1})$, and a quotient of matrices is an outer map (§3).

**Maxima, minima and clamps** (`Products.apply_max`, `Interp.symmetric_clamp`). A maximum or a minimum is read through
one operand $x$: against a bound $c$, a scalar with no dependence, the other operand wherever the bound stands
(`jnp.clip` writes $\max(\text{lower}, x)$ with the bound first), of an exact zero and a value the value, and of two
values that both vary their join, the maximum depending on both (AMSGrad's $\max(\hat v, v)$, rule test `maximum-both`).
The output reads $x$ as a ReLU does, at its scale with a mean at that scale and its dependences and slopes kept,
since $\max(x, c) = c + \mathrm{relu}(x - c)$ and $\min(x, c) = c - \mathrm{relu}(c - x)$, except where one of the two
leads, by scale or by sign, and the output is that one. A bound above $x$'s scale is the output on the side the operation
takes it, a floor above zero or a ceiling below zero ($\max(w/\sqrt n, 1)$ is 1, rule tests `tanh-max-floor`,
`tanh-min-ceiling`, `floor-centered-small`), with the literal's exact facts, and leaves $x$ on the other. A value with
a mean at its scale is taken positive, so it is the maximum and the bound the minimum against a bound below zero or
below its scale: $\min(x, 1)$ of a large $x$ is 1 and keeps none of $x$'s dependences (rule tests
`min-negceil-nonneg`, `negceil-clip`, `negceil-relu`, `cap-large`), without the literal's exact facts, since the value
may not pass the bound in every entry (a ReLU's output is zero in half of them, so $\sum (1 - \mathrm{clip}(\sqrt n w,
0, 1))$ is $n$, not zero: rule test `one-minus-clip`). A value or a bound whose sign the program fixes (a
literal) has that sign, so $\min(-1, c/n)$ is $-1$ (rule test `bound-literal-first`), a bound written as the negation
of one taken positive is below zero ($\max(x, -c)$ of a small $x$ is $x$: rule test `hp-negfloor`), any other bound
whose sign the program does not fix is taken positive, and a small safeguard is taken in its limit, zero, so $\max(x, 10^{-8})$ is the ReLU of $x$ however small $x$ is (rule test `eps-floor-unflagged`). `lax.clamp` takes each bound
in turn, a sentinel or safeguard in its limit as a maximum or minimum does (`lax.clamp(0, x, \infty)` is $\mathrm{relu}(x)$:
rule test `clamp-inf`). A symmetric clamp $\min(\max(x, -c), c)$, recognized where the bound is the negation of the other (`neg_of`) or
literals of opposite value and the bound has no dependences (a per-step schedule included), is odd in $x$: it keeps
$x$'s dependences, adds no mean of its own and saturates at $c$, $s = \min(s_x, s_c)$ (rule tests `clip-centered`,
`clamp-keeps-input`), and so is `lax.clamp` with such a bound and its negation, a hyperparameter $c$ and $-c$ included
(rule test `clamp-hp-symmetric`). A reduction to the maximum
(`Interp.maximum`: `reduce_max`, `reduce_min`, the values of `top_k`, a max pool's window, and over a fixed axis a
running maximum or minimum) is at its input's scale with a mean there, the maximum of several values of one scale being
of that scale and positive for centered ones (rule tests `max-fixed-axis`, `top-half`, `cummax-fixed`,
`max-pool-centered`), in a depth analysis an even component beside the record's parity (§6, rule test
`depth-max-fixed`), while the maximum of one entry is the entry (rule test `max-over-one`) and a matrix's is at its top,
its largest entry's scale (rule test `max-matrix`). The positions of the $k$ largest where $k$ grows select values that
an integer tag does not carry, so their use is refused (rule test `top-half-positions`), and a sort, or `top_k` taking
every entry, is refused, since an entry's mean depends on its position among the sorted values (the largest ones' is
positive and the median's zero), which one record per value cannot hold (rule test `sort-refused`). A running logsumexp
over a fixed axis is of order one at least with a mean, a rounding keeps a value of order one or more (odd for `round`,
with a mean of order one for `floor` and `ceil`, rule test `floor-large-mean`) and makes a small one zero (`round`) or a
step at zero with a step's dependences (`floor`, `ceil`, rule test `floor-times-small`), a remainder by a divisor of
fixed size ($t \bmod m$, a periodic schedule of a step counter or a position) is a deterministic value of order one that
no counter outgrows, so that a comparison with it is a step taken at a fraction of the steps (rule test
`rem-schedule`), and a cumulative product of values that are not near one is refused (rule tests
`cumprod-fixed-refused`, `clamp-floor`).

**Comparisons** (`Interp._rule_compare`). A comparison is a `pred` record of order one, a step in the compared value
$v$, the operand that varies (has dependences or an axis) against a constant on either side (`jnp.less(1.0, x)` is $x >
1$: rule test `constant-left`), or in $x - y$ where both compared values vary (rule test `compare-both`). The step is
the unit step of $v$, a function homogeneous of degree zero as $\mathrm{sign}(v)$ is, read as every such function is
(`Products.func` with $y = 0$): its dependences are $v$'s over $v$'s scale, $(d - s_v, d_b - s_v)$, since a change of
$v$ by its own size moves it by order one (rule tests `mask-times-small`, `mask-times-large`), and in a depth analysis
its parity is that of $\frac12 + \frac12 \mathrm{sign}(v)$ (§6), so that a mask times its value keeps the mean of each
layer's increment (rule test `depth-mask-times`). It remembers its threshold, which is zero against an exact zero,
against a small safeguard taken in its limit (§7) and for $x - y > 0$. A value compared with itself (`jnp.isnan`'s $x
\ne x$, which `logaddexp` and so softplus write) is decided wherever the value is a number (rule test `softplus-grad`).
Used as a number, summed or contracted (`Interp._as_number`), it is the indicator of where it holds, of order one with a
mean there, except an equality with positions along a growing axis of exponent $e$ (`one_hot(tok, V)` over a growing
$V$), which holds at one position in $n^e$, an indicator of scale $-e/2$ and mean $-e$, and a count of indicators over
integers, a running count among them, is the same sum (rule tests `indicator-sum`, `indicator-count`, `masked-mean`,
`masked-loss-context`, `running-count`). Such a one-hot times a value that varies, or selecting one, is refused
(`Interp._sparse`): in a training program its product's gradient puts spikes of order one over a background of $1/n$, as
a cross-entropy's $p - \mathrm{onehot}(y)$ over a growing number of classes does, which one scale per entry cannot tell
apart (rule test `one-hot-pick`). The $k$ largest of a growing number of entries, for a $k$ the program fixes
(`jax.lax.top_k` along a scaled axis), are refused, whatever reads them: compared with the entries they come from (a
top-k mask, `x >= top_k(x, k)[..., -1:]`, a TopK autoencoder's activation, top-k sampling) they hold at $k$ of $n^e$
entries only where those are distinct (a 0/1 mask's or a ReLU's zeros tie), which the records cannot tell, a product or
a select by that puts its gradient on those $k$, and every way of writing the comparison (its other orientation, a
difference from them, a split, a sum that cancels) is another (rule tests `topk-mask-count`, `topk-mask-min`,
`topk-mask-ties`, `topk-mask-select`, `topk-below`, `topk-mask-split`, `topk-mask-cancel`, `topk-sum-threshold`,
`topk-mask-negated`). A $k$ that grows with the axis (the top half of the entries) is read as their largest values, and
$k$ taking every entry is a sort. A comparison is a guard against an exact zero where it compares a float value $x$ with
an exact zero or a small safeguard (§7), as $x = 0$ and $x \neq 0$ do, and so do $x \le 0$ and $x > 0$ for a value that
cannot be negative, and a guard is decided where it is made, by whether $x$ is an exact zero: its branch for $x = 0$
counts only where $x$ is one (§7). `Interp._nonneg` marks those values, which are roots, absolute values, exponentials,
the logistic, squares and even powers, and sums, products, quotients, contractions, maxima, minima and layouts of such
values with nonnegative literals and exact zeros (a norm clipped at zero, as `jnp.clip` and `jax.nn.relu` write it: rule
tests `clip-norm-guard`, `relu-abs-guard`), a ReLU of a value that can be negative left out since its entries are
exactly zero half the time, and a minimum with an exact zero, literal or broadcast, left out since it is zero everywhere
(rule tests `min-zero-not-guard`, `min-zeros-like-guard`), and a negation of one is a record of its own without the mark
($-y^2 \le 0$ always holds: rule test `neg-square-le-zero`), and so are a positive literal, a positive constant the
program closes over and a hyperparameter positive at both traced sizes. A comparison is decided at a typical step
(`true` or `false`, read as if the value were far above the literal) where a value with no dependence outgrows a literal
that is no safeguard: an integer stepped through a loop of growing length (a step counter) against a literal that does
not grow, or a float that cannot be negative or that such a loop steps through, whose scale exceeds the literal's (a
norm against zero, a schedule of the count, a hyperparameter or a width multiplier guarding a quotient,
$\mathrm{where}(h > 0, x/h, x)$: rule tests `guard-hp-decided`, `guard-const-decided`). So is a comparison against a
sentinel, taken in its limit (§7: optax's safe count's `count < max_int32`), a finiteness flag (`jnp.isfinite`, as $x
\ne x$ is), all or any of decided comparisons and decided comparisons placed side by side (optax's `apply_if_finite`:
rule test `guard-all-finite-carry`). A centered value's sign, $\sum_i u_i > 0$, is no such comparison (rule test
`decided-select-negation`), and a select by a decided comparison or by a guard is the case it takes, the same array of
values, so it shares that case's record: $\mathrm{where}(|x|^2 = 0, 0, \pm x) \mp x$ cancels exactly and a loop's carry
guarded against NaN passes through (rule tests `guard-negation`, `guard-positive-case`, `guard-isnan-carry`,
`guard-nan-to-num-carry`, `guard-first-step-carry`), and a growing scan's stacked comparisons stay comparisons, so that
its backward reads the guards the forward decided (rule test `guarded-stack-grad`).

**Guards and selects** (`Interp.decided_case`, `Interp._rule_select_n`). A comparison keeps its step and a decided one its
name through layouts, a broadcast (`mask[:, None]`), a pad, a gather, a dynamic update or a concatenation, which joins
the steps of the comparisons it concatenates and keeps a zero threshold that all of them have, signs concatenated being
signs (`interp._combined`, rule tests `where-broadcast`, `mask-concat-where`, `sign-concatenated`). In `and`, `or`,
`xor` and `not` a decided operand settles the result or leaves the others (rule test `decided-beside`), and `not` flips
one, so guards combine by logic as their values do (rule tests `guard-not`, `guard-or`, `guard-not-and`, `guard-not-or`,
and `guard-any` for all and any). Comparisons that are not decided combine into a step in all the values compared, an
`and` holding as often as its sparsest operand and an `or` or `xor` as its densest, as does a comparison picked by
another ($\mathrm{where}(z > 0, x > 0, y > 0)$, rule test `mask-of-masks`), while a `not` is the same step with its
threshold, holding where the comparison it negates fails, almost everywhere unless that one holds almost everywhere
(rule tests `and-where`, `not-where`, `sign-not`), and an `and` of two comparisons that each hold densely and bound one
value from either side along a growing axis, which can be a band of fixed width holding at a fraction the calculus does
not size, is refused: positions (sliding-window attention's $(j \le i) \wedge (i - j < w)$ or
$(j \le i) \wedge (j > i - w)$, also with both sides broadcast to an attention mask's shape first, since a comparison
keeps its side through a layout that keeps its axes, and a transposed one, a record of its own, counts from either
side, which leaves the comparison it transposes as it was: rule tests `band-refused`, `band-same-value-refused`,
`band-moved-refused`, `band-transposed-refused`, `mask-transposed-elsewhere`), or a value against two
tables of thresholds the program fixes, each strictly monotone along its growing axis over two entries or more (a
B-spline's knot interval over its grid, rule tests `knot-interval-refused`, `knots-tight-refused`; `Interp.steps`).
Bounds that do not step (a box with bounds
`jnp.full` writes, `lax.clamp`'s derivative), thresholds that step along a fixed axis (a one-hot over 8 fixed bins,
AlphaFold's distogram), bounds from one side (a causal mask and a padding mask $j < \mathrm{len}_i$) and a mask by data
($\mathrm{len}_i > j$) combine as steps do (rule tests `box-array-bounds`, `bins-fixed`, `causal-padding`). The test
sees the two comparisons of one `and`, so a band whose sides meet otherwise reads as dense, and it refuses two
comparisons of positions on different values whether they make a band or not (§10). A decided comparison takes
one branch, so that `select_n` on it is the taken branch as a record of its own and `lax.cond` on it evaluates that
branch alone, the other being a
safeguard (§7).

Any other `select_n` by a comparison, over floats or integers, is what its cases share plus the rest of each case times
its step, exactly:
$$\mathrm{where}(p, c + a, c + b) = c + a\,\mathbf 1(p) + b\,(1 - \mathbf 1(p)).$$

*The shared part* $c$ is the summands every case holds, as often as the case that holds it least ($\mathrm{where}(x >
0, x + x, x) = x + x\,\mathbf 1(x > 0)$, rule test `select-dup-summand`), each one value (a part computed in each case
being one value, §1, and a copy, $h$ reversed, sliced, split, gathered or transposed, a value of its own and the
negation of nothing, §2: rule tests `where-rev-shared`, `split-select`, `rev-neg-select`), and the 1 of cases that are all exactly $1 + d$ (§6: $\mathrm{where}(x > 0, e^{-x}, 1)$ and
$\mathrm{where}(x > 0, 1 + x, 1 - x)$, rule tests `select-ones`, `select-one-minus-x`, while $y - 1$ is no $1 + d$,
rule test `select-sub-one`). A skipped update $\mathrm{where}(m, w - \eta u, w)$ and a masked recurrence
$\mathrm{where}(t < \ell, h + x, h)$ so pass their carry through (rule tests `select-shared-part`, `select-carry`),
and since a negation is a value of its own (§2), $\mathrm{where}(x > 0, x, -x)$ and $\mathrm{where}(p, h - v, h + v)$
share nothing (rule test `select-signed-parts`).

*The rest* is multiplied summand by summand by its step (§3), counting where its case is taken with the step's
dependences times its size, and a decay that a case adds to a carry, $(1 - r)\,m = m - r\,m$, so stays a decay where
it is taken (rule test `select-carry-decay`). So $\mathrm{select}(u > 0, u, 0)$, a ReLU, keeps the mean and the mean
slope of $u$'s component along its own step, while $\mathrm{select}(u > 0, g, 0)$ with $g$ centered and independent of
$u$, a ReLU's backward, keeps neither (rule test `relu-backward`).

*A step that depends on no Gaussian* (a counter's, a causal or length mask's) leaves its case at its scales, a copy of
it (§2: the case where it is taken is another array, so $\mathrm{where}(m, x + a, b) - x$ keeps $x$). Where a case beyond what every case holds is a running loop's carry and nothing else (`Loops.pure`: the carry, its
negation or a re-indexing of it),
the select is a join of alternatives of its cases (`records.either`), as a branch and a select by a table of flags
are, and the loop reads it case by case (§6): a case that keeps the carry beside one that replaces it by a value or by
an exact zero, $\mathrm{where}(l < L/2, z, c)$, $\mathrm{where}(l < L/2, c + z, 0)$ or $\mathrm{cond}(l < L/2, c + z,
z)$, is refused there, since how many iterations each case holds decides the carry, which a step with no Gaussian does
not size (rule tests `switch-carry-refused`, `switch-zero-refused`, `switch-flags-refused`, `switch-carry-add`,
`carry-reset-cond`, `carry-replace-cond`), and so is a select by a table of flags or of integers whose case is an exact
zero or a safeguard-sized literal (rule tests `reset-zero-flags`, `reset-zero-int-table`, `reset-eps-schedule`), while
optax's safe increment, `where(count < max, count + 1, max)`, compares the count with a sentinel and so is decided,
the carry plus one (rule test `switch-carry-sentinel`). A select or a branch whose
output is no loop's carry is no such switch, so autodiff's backward branch, which routes an exact zero to an operand
that one branch skips, is read as any other (rule test `cond-grad-stack`). Selects by one predicate added are the
select of the case-wise sums, $\mathrm{where}(p, a, b) + \mathrm{where}(p, c, d) = \mathrm{where}(p, a + c, b + d)$
exactly (`Interp.select_of_sums`), and where every case sums to one value the sum is that value: autodiff writes the
backward of $\mathrm{where}(p, x, y)$ as one select of the cotangent per case, $\mathrm{where}(p, g, 0) +
\mathrm{where}(p, 0, g)$, which is $g$, so a loop's cotangent passes through a stack switched by $\mathrm{where}$ as it
does through one switched by $\mathrm{cond}$ (rule test `where-grad-stack`).

*Two cases need no products.* $\mathrm{where}(p, c, 0)$ for a literal $c$ is $c$ times $p$'s indicator, the comparison
used as a number as `p.astype(float)` is (a one-hot written with `where` is refused as `one_hot`'s is: rule test
`onehot-where-refused`). A value and its negation about a zero threshold, $\mathrm{where}(u > 0, v, -v)$ with $v$ a value
(a sum among them, whose negation is negated summand by summand: rule test `abs-of-sum`) or a literal $c$, are $v\,\mathrm{sign}(u)$, odd in $u$, and $|u|$ where $v$ is $u$, whose two parts' means cancel
exactly where the steps' products would read them apart: $c\,\mathrm{sign}(u)$ has no mean for a centered $u$ but the
mean slope of its jump, so that $\mathrm{sign}(x)\,x = |x|$ has one (rule tests `int-sign`, `sign-times-x`,
`sign-difference`, `sign-epsilon`, `where-abs-times-x`).

*Joins and refusals.* A select of matrices, or by an integer, joins its cases. A comparison of integer positions along
an array's growing axis below a bound of lower scale (`arange(n) < 4`, the first $k$ keys) holds at density
$n^{c - e}$, its negation (positions above the bound, an inequality of positions) fails there, and a select that takes a
value that varies where such an indicator or a one-hot over a growing axis holds is refused (rule tests
`prefix-mask-refused`, `select-ne-position-refused`). Any other `lax.cond` evaluates every branch, each as a call (§5),
and joins their outputs, and other boolean and integer instructions are bookkeeping (§7).

## 5. Terms and sites

**Directions and degree vectors.** With terms on (`records.MODE.terms`, which `program.interpret` sets for a solve), every
record carries its terms $[(v, p)]$, where $p$ is a record evaluated by the same rules as the whole value and $v$ its
degree vector, a map from directions to degrees. The directions are the hyperparameters of the inputs (`init:W`,
`hp:lr/W`), each of which starts with one term of degree 1 in its own direction, each parameter's learned change
(`dW:W`, §6), the label of each nonlinear instruction's output (`tanh#3`, with `/span` or `/bulk` for an eigenvalue
block), and the objectives' marks (`grad:k`, and `grad:*` where the gradients of several objectives meet), while the
data carries none. A degree is a number (the product $x^2$ has degree 2 in $x$'s direction) or generic (`records.Gen`)
for a part that is not homogeneous in that direction, with its level $o \le 0$ below the part's scale, the part
depending on the direction at its scale plus $o$. The directions `init:`, `dW:` and the labels name factors of a term
(`records._factor`), and every other direction is a coefficient.

**How terms move** (`Terms.degrees`, `Terms._degrees`). An output that is one of the inputs (a product with exactly
one, a layout that returns its input) is the same value and keeps the terms it has, so that a parameter's part is one
record wherever the parameter is read, and a trained matrix less its start cancels in its terms as in its record (rule
test `dist-trained-matrix`). A product multiplies its operands' parts pairwise and adds their
degree vectors, a generic entry absorbing a number and keeping the higher of two levels (`records._dv_add`), each
product evaluated by the instruction itself. A linear instruction acts on each part, and a sum collects its operands'
parts, each evaluated with the other operands at zero, a safeguard contributing none. A select collects its cases' parts
the same way, and a part of the same directions in every case (the parameter itself in a masked update
$\mathrm{where}(m, w - \eta u, w)$) passes through it untouched, since which case is taken changes it by a factor of
order one at most, while the parts of one case alone carry the comparison's directions (rule tests `select-shared-part`,
`select-signed-parts`). A select that is a function of one value $u$ alone, its predicate comparing $u$ with a constant
and every case an exact zero or a piecewise polynomial of $u$ with coefficients ($u$, $-u$ or $0 - u$, $a u$, $u / c$,
$u - 0.99\,u$, $u^2$, $|u|$, $\max(u, 0)$, of vectors and matrices alike, read as each instruction is:
`Interp.function_of_one`, `prims.PIECEWISE`, a sum with a nonzero coefficient being none, a join of alternatives none
either, and a transcendental's output an instruction of its own), as a leaky ReLU
$\mathrm{where}(u \ge 0, u, u / 100)$, a ReLU or $|u|$ written with `where` and a squared ReLU are, is $u$ times a step of $u$, one nonlinear instruction of $u$ as a maximum is, whose output is one fresh term
(`Terms._self_select`, rule tests `leaky-relu-one-term`, `where-relu-one-term`, `abs-where-one-term`, `leaky-div-one-term`,
`leaky-sum-one-term`, `neg-sub-one-term`, `leaky-matrix-one-term`), and so is a sum of $u$ (or $a u$) and such
functions of $u$ one of which is a nonlinear instruction's output, $(u + |u|)/2$ or $0.01\,u + 0.99\,\mathrm{relu}(u)$
(`Terms._one_value_sum`, a running loop's carry and the backward pass's sums left as they are, rule test
`relu-as-sum-one-term`), and a sum of one transcendental's single term and constants of order one with no
hyperparameter on it, $(1 + \tanh(z/2))/2$ or $e^z - 1$, is that transcendental's term, as a library function's own
constant is (the logistic's $1/2$ inside its one output: `Terms.absorbed`, rule tests `sigmoid-tanh-one-term`,
`elu-where-one-term`), where a homogeneous output's constant ($1 + |u|$, which pins $u$'s scale) and a
hyperparameter coefficient stay terms of their own: passed through,
$u$'s parts would part the network's initial output from the initial readout's product with the trained hidden layer,
which a maximum keeps as one term. A division expands around the denominator's dominant part $q_M$, $x/q = x\,q_M^{-1} -
x\,q_r\,q_M^{-2} + \dots$ over its other parts $q_r$, and a power around its input's, $x^y = x_M^y + y\,x_M^{y-1}x_r +
\dots$, the logarithm as the power of degree zero, $\log x = \log x_M + x_r/x_M + \dots$, its leading part
scale-free (it keeps none of $x_M$'s scaled directions, only its generic ones) and each other part its ratio to the
leading one, so that the log of a weight's norm whose initial value leads keeps its learned change's term (rule test
`log-gain-lr`), each product of parts with the degree vector its factors give. A comparison or an index carries, generic at
their levels, the directions in which its dominant parts differ, and an instruction with no rule for terms that is no
site, like a call or a loop whose outputs lose their terms, is generic in every direction its inputs carry, each at its
highest level (`records._carried`).

**The cap on parts** (`records._pnorm`). Parts with one degree vector are summed, and so are all the parts that carry
one objective's mark, so that the gradient is one part whatever paths autodiff took. A record keeps at most
`DMAX_PARTS` $= 24$ parts: past that, parts of one scale and one structure class (`records._pclass`: the kind, the
initial matrix or outer terms, whether a mean carries them, and their Gaussians) are summed first, and then the
smallest part into the part nearest its size within `DMERGE` $= \frac14$, one of its class first, or else into the next
smallest. A sum of parts keeps each direction at the level of the largest part that carried it (`records._dv_merge`),
so that a small part summed into a large one keeps its directions at its own level, and no part is dropped for being
small (an exact zero is no part).

**Origins** (`records._origin`). A part belongs to the term of its origin, which is `const` with the hyperparameter for
a part that is one hyperparameter added on its own with no dependence (Adam's $\epsilon$, a clipping bound), the
objective's mark for a part of a gradient, and otherwise its factor directions with their degrees (a generic one as
`*`), the coefficients left out, and a part with none of these (the data, a closed-over constant, a literal) has the
origin `rest`. A term is thus known by its factors whatever path computed it.

**Sites** (`Terms.nonlinear`, `Terms._nonlinear`, `Terms.site`, `Terms.fresh`). At a nonlinear instruction the calculus
records the input as a site under the key (call path, instruction, input, eigenvalue block), whose last evaluation
stands, and gives each output one fresh term labelled by the instruction, which remembers the directions its input's
terms carry (`Interp.direct`), so that the parts at a site are the terms of the linear stretch that feeds it. A call
(`trace.CALLS`) is evaluated inline with its identity added to the path, so that a function called twice on different
values is two layers, the branches of a `lax.cond` and the steps of a fixed stack (§6) adding theirs too, while the
steps of the training loop share one path and the last stands. The sites are
- every instruction with an input that has terms, other than a layout op, a sum, a product and a comparison
  (`prims.LINEAR`, `SUM`, `PRODUCT`, and an instruction that makes no float), which covers every transcendental, power,
  absolute value, sign, reduction to the maximum and max pool, and a transcendental of a value without terms (RoPE's
  angles at a fixed scale), which still meets its scale 1,
- a division, in its denominator, where the denominator has two or more origins and is no function of the parameters
  alone,
- a value times or over a function of that value alone ($x\,\mathrm{rsqrt}(\overline{x^2})$, a normalization, GELU's
  $x\,\Phi(x)$), and a square $x \cdot x$, as one instruction whose input is the value (`Terms.function_of`: the
  factor's fresh terms, unwound through the terms they were made from, end at exactly the value's factor directions),
  whose inner sites made of the value's terms alone, its constant term included, are dropped (`Terms.drop_inner`),
  except a transcendental's (GELU's tanh, SiLU's logistic), while one that also holds something else stays (a
  hyperparameter $\epsilon$ against the variance), and so is a homogeneous site elsewhere whose terms are all made of
  the inner values, autodiff's residual $\mathrm{rsqrt}(v)/v$ for the derivative of the normalization's
  $\mathrm{rsqrt}$, which with the variance written $\overline{x^2} - \bar x^2$ would compare the two terms that
  `jnp.var`'s one term holds together (rule test `ln-var-two-terms`). Where the normalizing factor carries a gain,
  $x\,(f(x)\,g)$ (`Terms.gained`), the output's terms are the gain's, each at its level below the gain's scale as an
  exponent with its gradient (rule test `gain-slope`),
- a maximum, a minimum or atan2, with one input made of both operands and safeguards left out, so that $\min(1, c/|g|)$
  compares the clipping threshold with the gradient's norm while a ReLU's $\max(x, 0)$ holds $x$'s terms alone,
- a comparison that decides a branch, as a step in the difference of what it compares whose input is its live operands
  joined, an exact zero and a safeguard left out as in a maximum, so that $\mathrm{where}(z > 0, z, 0)$ holds $z$'s
  terms as $\max(z, 0)$ does (in a residual stack over depth both pin one answer: rule test `where-relu-site`), its
  output staying a test with no fresh term, while a comparison decided at a typical step is no site.

A compounding, $(1 + d)^t$ by a deterministic count (a step counter, or a literal or integer exponent that grows with
the size) or a cumulative product of values near one along a growing axis, is a fresh term with no site (rule test
`compound-site`), whose $|d|\,t$ the loop rule holds (§6).

**Functions of the parameters alone.** An instruction with no scale of its own (a homogeneous one, or the logarithm)
whose floating inputs are all computed from the parameters alone (`Interp.ponly`, with constants and hyperparameters),
at least one of them, is no site (rule tests `sqrt-params-alone`, `log-params-alone`). Its output is part of a
reparametrized parameter (a weight's norm, its reciprocal, a gain times a direction, a norm's logarithm), and from there
on every value computed from parameters alone has its terms regrouped as a parameter's are (`records._reparam_terms`): its
initial value, the parts made of initial values alone, and its learned change, one term for each set of parameters whose
change it carries. An instruction with a scale of its own is a site wherever it is ($\exp(A_{\log})$ still meets its
scale 1).

**Functions of coefficients alone.** A nonlinear instruction with no scale of its own whose floating inputs have no
dependence and are neither data nor computed from parameters (hyperparameters, literals and step counts: a warmup's
$\min(1, t/W)$, schedule-free AdamW's running maximum of the learning rate) is a site that compares its input's terms,
and its output is a coefficient with the directions of the coefficients it is made of and no fresh label. One with a
scale of its own is a site with a fresh label as anywhere ($\exp(-t/\tau)$, whose input meets its scale 1, pins $\tau$
to the steps $t$ counts).

**Objectives and the gradient.** While the program is traced, `trace.marked_gradients` multiplies each objective of
every loss that `jax.grad` or `jax.value_and_grad` differentiates by a constant 1.0 of its own, its seed (eight
seeds, a ninth objective and any later sharing the eighth's). The
objectives are the summands of the linear stretch that ends at the loss, grouped by the hyperparameters that scale them
on the way, values that the loss function's other inputs reach (a scalar of the program's that it closes over or takes
and does not differentiate) and that its parameters, data and constants do not (`trace._loss_terms`), so that
cross-entropy's two summands are one objective and a z-loss times its weight is another (rule test
`aux-weight-argument`). The loss is traced on the arguments the program traces, and a constant it takes (a Python or
numpy value: a size, a flag, a fixed weight, a mask) stays the constant it is, as `jax.grad` leaves it and as where the
loss closes over it (rule tests `static-arg`, `static-arg-numpy`). A constant is data to the loss, so a fixed weight
or a mask sets no objective apart, passed or closed over (suite case `batch-ce-adam-masked`, a mean under a mask
beside a z-loss), while a jax array that the program computes, even from constants alone, is a value of the
program's like a hyperparameter and can. The loss's calls that run a jaxpr and nothing more (a loss or a summand under
`jax.jit` or `jax.checkpoint`) are inlined first (`trace.marked_gradients`), so that such a loss is read summand by summand and
the arrays a call closes over are the loss's constants, while jax.random's samplers stay calls, which the calculus
reads by name (§7). A summand made of the differentiated arguments (named by `argnums`, given by position or by name,
a negative one counted from the end) and scalars alone, a penalty such as $\frac{\lambda}{2}|w|^2$, is no objective
and has no seed: its gradient $\lambda w$ is the decay it couples into the update (§6), and a parameter's learned
change is what the objectives move (rule tests `penalty-shared`, where reading the penalty's gradient as the learned
change met a table whose input layer decays away, `penalty-positional`, `penalty-npint`, `penalty-negative`,
`penalty-jit` and `penalty-checkpoint`). A summand
that reads data, the data a call closes over among them, is an objective. The calculus reads a seed as a scalar of
order one with the generic direction `grad:k` (`Interp.const`), so that every backward path carries the mark, `_pnorm`
keeps the marked parts as one, and a nonlinear instruction whose input is all marked keeps the mark (the gradient's
square, its norm, a moment).
Every site in the training loop is compared, so that the backward pass compares nothing of its own and the update
compares its constants and other terms with the gradient (Adam's $\epsilon$ against $\sqrt v$, a clipping threshold
against the gradient's norm, rule test `global-norm-one-term`).

**Requirements** (`program.site_requirements`). At each site the term of origin $o$ is the largest part of that origin,
at the scale $u_o$, and $s_{\rm in}$ is the scale of the input. At a homogeneous instruction each term must be at the
input's order: `term:<instruction>:<origin>` asks $u_o \ge u_{o'}$ for every other term $o'$ and $u_o \ge s_{\rm in}$,
one affine piece per comparison, so that the search's local model holds every piece of the input's maximum, and a site
with fewer than two terms asks nothing. A learned change and a draw made afresh at each training step are no term
where a sum over a growing axis pairs them (§7). At an instruction with a scale of its own each
term must be at 1 both ways, `term:` asking $u_o \ge 0$ and `scale:` asking $u_o \le 0$, and so must the input itself
where it has no terms. A part that holds terms merged past the cap adds its lowest direction level as a term of its own,
`term:<instruction>:<origin>~merged` (except the gradient's, which is one term whatever its merged parts' levels), held
to the other terms and the input (to 1 at a transcendental), so that merging never hides a term below its input (rule
test `merged-term`), and each decay of §6 adds `term:decay` and `scale:decay`. A requirement holds where the least of
its affine pieces is at least 0, `check()` reports the deficit by which one fails, and `api.py`, `search.py` and
`symmetry.py` solve them (FORMULATION.md, README).

**The gauge** (`Interp.track_gauge`). The interpreter also reads each parameter's output at its first use, the first
`dot_general`, `mul`, `gather` or convolution that applies it to the data or an activation, which `Program.run` returns
with every hyperparameter other than the initializations at exponent 0, and the hyperparameters at sites that no
gradient reaches, the ones the network itself reads (`Ctx.forward`), a gradient reaching a site where one of its terms
holds a gradient's key or was made, through fresh terms unwound (`Terms.made_from`), from one (Adam's $\sqrt v$ is a
fresh term made from the gradient's square, so its epsilon is the optimizer's). A first use that applies a value made
from several parameters (a gain times a direction, an interpolation of two copies of the weights) is the first use of
each, and one that sees only zeros (a recurrent weight on a state started at zero) is read again wherever that
instruction is evaluated, the last reading standing.

## 6. Loops

**Scans of fixed length** (`Loops.scan` with $e_L = 0$, `Loops.unrolled`). The body runs once per step in order, each
step reading its slice of a stacked input, and a fixed stack's steps are its layers, each with sites of its own. An
input that holds one record for every step (the data of a training loop, rows along a fixed axis) gives each step a
copy of it (`Loops.slice_of`, §2), since consecutive slices are other arrays, so $x_t - x_{t-1}$ is no exact zero
(rule test `one-array-scan-rows`). The
training loop, the scan of fixed length whose carries include the parameters, is one program whose last step's sites
stand, and after each step a parameter's carry has two kinds of terms (`Loops.two_terms`). The first is its initial
value, into which the parts made of the initial value and hyperparameters alone are joined: a weight decay $\lambda$ on
a parameter $p$, whatever its hyperparameter is called, independent ($p - \eta u - \lambda p$ with $\eta$ the learning
rate and $u$ the update) or coupled to the gradient $g$ ($g + \lambda p$). The second is its learned change, all the
rest, one term per objective (`dW:W`, and `dW:W@k` for an objective $k$ other than the first). A trained parameter is
computed from parameters alone, and a carry that starts from a parameter's value without being that parameter (a moving
average of the weights) gets a label of its own (`W~1`), so that its increment is no decay.

**The steady state.** At the verdict (`Interp(steady=True)`, which `api._violations` uses) the training step repeats
until no carry's levels (`loops._levels`) change, at most `STEADY_MAX` $= 12$ more times, and training that never
settles has no answer (`unsettled`), while the search reads the traced steps. Either way the steady state forgets its
transients: the last step is evaluated once with every carry other than a parameter or a key at its initial value (a
moment's zeros, each then holding the level of its fixed point at a rate of order one) and once more from the carries
so made, so that a moment holds its fixed point whatever its first steps were while a parameter keeps every step, and
so does a key, which has no fixed point (one reset to its first value would draw the first steps' draws again, and
hand a loop after this one a key these steps split: rule test `train-loops-draw-apart`). The rate per
step of each carry $c$ (`Loops.loop_rate`) is a decay of a loop with $e_L = 0$ (the loop rule, below). It is read
first from the new carry's variable as a linear function of the carry, $u\,c + d\,c$ beside what does not hold $c$,
with $u$ an exact number and $d$ a part set by coefficients (`Interp.hold`), where $d$ moves with a hyperparameter:
$(1 - r)\,c$, $c - rc$, $g + (1 - r)\,c$ (optax's momentum, where the gradient's one term holds the carry and the rate
together), $c + r(g - c)$ (PyTorch's `lerp_`), $g + c/(1 + r)$, a weight decay's $p - \eta\lambda p$, $g + \lambda p$
or $(p - \eta g)/(1 + \eta\lambda)$, a penalty's $\lambda p$ in the gradient, and $h\,c$ for a bare hyperparameter
$h$ ($u = 0$). A coefficient is made of hyperparameters, literals and step counts, as `Terms._alone` reads them, and not
of the data or the parameters, even where those concentrate or start at a constant (a weight-normalized layer's $v$
times its gradient's scalars is no decay, rule test `weightnorm-no-decay`), while a factor $1 + e$ near one whose $e$
depends on nothing counts even where $e$ is a hyperparameter times a statistic of the data, $1 - r\,\overline{x^2}$
(`decay-rate-statistic`). Sums, differences, negations, copies, layouts, splits and calls pass it on, a value that is
one of several entry by entry (a select's cases, a cond's branches, a concatenation's pieces, a mask's kept entries, a
scatter's operand and updates) holds what each holds alike, a literal scales $u$ by its value and $d$ by its exponent
($1/n$ after the product scales the rate, `decay-literal-after`, and $(1 - r)\,t\,B/B$ reads as $(1 - r)\,t$,
`decay-literal-cancel`), a factor $1 + e$ near one adds $e$ to $d$, and any other coefficient $f$ leaves $u = 0$ and
its $d$ the larger of $d$ and $u$ times $f$, each at $f$'s exponent (a quotient by its inverse, a product by a scalar
that autodiff writes as a `dot_general` alike). Every evaluation of an instruction sets or clears its outputs' $u$ and
$d$, so a function called twice in a step, one jaxpr whose variables the second call reuses, keeps nothing of the
first call's (rule test `carry-factor-jit-twice`). The step multiplies the carry by $u + d$, which compounds over the
loop to $\exp(L \log(u + d))$. A moving average of the weights, $e \leftarrow (1 - r)\,e + r\,w$, so decays at its
own rate $r$ whether it starts at zero or at the weights, where the parts it shares with the weights show their weight
decay (rule test `decay-ema-from-zero`). Where the new carry holds the carry with no such factor, the rate is the
largest $r$ by which a part of the new value is a part of $c$ times hyperparameters alone, a part that $c$ shares with
another carry among them: schedule-free's base sequence $z \leftarrow z - \eta(g + \lambda y)$ decays through the
parameters $y$ it starts at (rule test `decay-through-carry`). Either reading gives a rate only where it moves
with a hyperparameter (a quotient by
$1 + \eta\lambda$ of order one tags every part of the carry with $\eta$ and $\lambda$ at the carry's own scale, which
the parts would read as the rate 0: rule test `decay-quotient-wd`). The decay is read also where the new carry passes
through optax's `apply_if_finite` (a select), NovoGrad's first-step `cond`, a transpose and a reshape, a mask of the
data, a scatter, a mean of replicas or the first piece of a split state (rule tests `momentum-fixed-steps`,
`carry-decay-sub`, `carry-decay-lerp`, `carry-decay-quotient`, `l2-decay-pow`, `l2-decay-vdot`, `carry-decay-select`,
`carry-decay-cond`, `carry-decay-layout`, `carry-decay-mask`, `decay-scatter`, `decay-replicas`,
`decay-packed-first`), and of two nested factors the larger sets it (`carry-factor-double`). A variable, not a
record: $g + (1 - r)\,c$ is read as $g$'s record where $g$ leads, and the carry times a factor anywhere else in the
step (Lion's $\beta_1 m$ inside its sign, a running sum's scaled copy in the update) sets no decay (rule tests
`lion-momentum-rate`, `carry-factor-elsewhere`).

**Scans of growing length** (`Loops.slotted`). The body runs once on every slot at once: its stacked inputs are the
current slot's members, whose Gaussians are slot-indexed (`Z.slot`), and every value is per slot. Each carry is its
initial value plus the increments of the slots it holds, a fixed point that the iterates join (each new carry joins the
initial value where it is remembered, the aggregated increments and the previous iterate), iterated while it settles. A
carry started at zero shows no decay at the first iterate, which sums it over the whole loop: once it holds something
its decay is read, and where that decay remembers fewer slots than the loop runs the iteration starts again with it
known (`Loops.fixed_point`), since the iterates join upward and a weight's step taken from a moment summed over too many
slots would stay in every later one. An iterate whose increments fall below the carry as it grows (SGD on a weight that
a norm makes scale-free), or that still holds an initial value its loop forgets, moves halfway back, so that a carry
started at a parameter settles at its increments' level (an RNN run from a learned initial state and read at every step:
rule test `start-forgotten`, also beside a carry that stays at zero, `start-forgotten-dead`), and a carry that keeps
growing diverges: `Interp.outcome` is `growing`
where a carry passes $n^{50}$ or every carry rises again by the same step as on the pass before (a copy or an average
that lags the value it follows rises by equal steps only while it catches up), and `no fixed point` where the carries
stop settling otherwise, 40 passes going by without the largest move of a carry's scale falling below half the last move
recorded (they cycle, or rise by unequal steps), which the user is told is `unsettled`. A rise by unequal steps (1, 0,
1, 0) is not called growing, since a reading's passes can rise so where the program holds a power of the size: of six
random loops whose passes rose so, three grew geometrically and three measured $S^0$, $S^1$ and $S^2$. Carries that
settle slowly iterate on: schedule-free AdamW's moments and averaged weights settle in a damped oscillation over some
250 passes, their largest move halving every 10 to 20. The reading is the least fixed point: where a carry rose above
the fixed point found and came back on the way (an optimizer's second moment that overshoots), the iteration runs again
from the start with every carry's scale held at or below that fixed point (its start too, which a carry whose loop
forgets it may hold above), and the fixed point it reaches is the reading, unless the last pass of that run met the
bound or it stops settling, where the first stands. The bound is on scales: the run's fixed point can hold a dependence
above the first one's, and it is least in scale only. Carries that feed each other with a gain
of one ($c_1 = \max(2 c_2, v)$ and $c_2 = c_1 / 2$ in exponents, every level above $v$ a fixed point) would otherwise
keep the overshoot's level: latch programs fed by Yogi's second moment that reads $S^1$ for a
few passes before it settles at $S^0$, read $S^0$, as they measure, where the first fixed point found reads $S^{1/2}$ to
$S^1$. A carry computed from the data stays data in the body (`Interp._slot_data`), and over the batch size the training
loop is such a scan, of $T \propto 1/B$ steps.

**Increments** (`Loops.increment`). The increment is what the new value adds to the carry passed through. Which of the
carry's entries a value takes is computed entry by entry (`records.entries`, §2), and the new value is read in four
steps.

- *The carry passes once* (`Loops.passes_once`). The new value takes the carry's entries once (`Loops.holding`),
  negated or not (below, aggregation): each of them at one place, so that its entries are a permutation of the carry's
  (the carry, a reversal, a transpose, a lookup by a permutation, a rotation's pieces, halves updated in place, pieces
  of an additive coupling, a permutation scattered over every entry of a fresh buffer: rule tests `carry-roll`,
  `carry-permuted`, `carry-halves-added`, `carry-half-set`, `carry-set-second`, `carry-revnet`,
  `carry-coupling-contracted`, `carry-scatter-whole`), or as alternatives each of which does, the carry's negation
  among them (rule tests `flip-cond-carry`, `flip-flags-carry`, `carry-flip-position`, `carry-position-reversal`,
  `carry-rotation-cond`). A carry started at zero is all increment.
- *What is refused.* Two of the carry's entries at one place, $c + c$, $c + \mathrm{roll}(c, 1)$, $c - \mathrm{rev}(c)$,
  or a multiple of the carry's entries out of the places they pass, $c - \mathrm{rev}(c)/2$, grows geometrically over
  the loop (rule tests `carry-added-twice`, `carry-minus-reversal`, `carry-half-reversal`, `carry-reversed-plus-half`).
  Some entries repeated beside others dropped, a piece moved over another or a lookup that fills, leaves which entries
  accumulate to where the increments land, even where, as for a piece duplicated, each entry still sums them (rule tests
  `carry-piece-moved-over`, `carry-piece-duplicated`, `carry-gather-fill`, `carry-fill-one`). A carry made from a sum,
  prefix sum or maximum of itself over a fixed axis, or by a lookup at an index the program computes, takes entries that
  no index map tells (rule test `carry-fixed-axis-sum`). A coupling flow over its depth is read written with masks,
  $x\,e^{(1 - m)\,s(m x)} + (1 - m)\,t(m x)$, the carry times an exponential plus an increment, and in RevNet's additive
  form as a tuple of halves or an indexed addition (`.at[].add`), and the other spellings
  are refused: a carry rebuilt from its halves by a concatenation or an indexed update,
  swapped or in place, passes the carry twice as its entries are read (a function of one half added to the other) or,
  with a gate on a slice, takes entries no index map tells, which of the two depending on the conditioner, and a tuple
  carry whose halves are swapped, or both gated in one step, is no sum with the carry passed through. A new value that is no such sum with the carry passed through is refused too: a
  post-norm or plain stack replaces its carry at every layer, as do a select between the carry and a value that does not
  add to it, a running maximum written with `where`, and a select between the carry and its negation by a comparison,
  $\mathrm{where}(z > 0, -c, c)$, which keeps $|c|$ exactly but reads as two decays (rule test `flip-select-refused`),
  unless each step replaces the carry (below). Carries that each step replaces and that read one another in a cycle
  (`Loops.exchanged`, from the data flow `replaced_carries` follows), $(a, b) \leftarrow (b + x, a + x)$, $(a, b, c)
  \leftarrow (c + x, a + x, b + x)$, $(a, b) \leftarrow (2b, a)$, circulate values among them that accumulate or grow,
  which the reading of a replaced carry as fresh misses, unless their new values only pass one another's entries on,
  $(a, b) \leftarrow (b, a)$ (rule tests `carries-exchanged`, `carries-cycle3`, `carries-cycle-product`,
  `carries-swap`). A value nested deeper than the interpreter reads (hundreds of selects or placements inside one
  another in one step) is refused by name, while a chain of re-indexed sums, each passing the carry through its lead, is
  read however deep it goes (`Loops.split` walks it without recursing). Short of that, the walks that read how a value
  holds the carry stop at a depth (eight
  alternatives or sums inside one another for `Loops.holding` and `loops._added`, twelve for `Loops.only_entries` and
  `Loops.flips`) and take the answer that reads no less: unknown, not the carry alone, a sign that flips.
- *What the value adds* (`Loops.split`, read once per value in one call, rule test `carry-select-chain`). The carry's
  entries alone add nothing. A re-indexing reads as its source at the positions it takes, and a negation as what it
  negates, so $\mathrm{rev}(c + x)$ adds $\mathrm{rev}(x)$ and a re-indexed placement reads its pieces (rule test
  `carry-placement-reversed`). Placed pieces are each read where they land, a buffer the placement overwrites left out,
  and alternatives case by case, even where every case takes the same entries ($\mathrm{where}(l < S/4, c + 1 + z,
  \mathrm{rev}(c) - 1 + z)$, $\mathrm{cond}(l < S/2, c + z, c) + 1/S$: rule tests `carry-uneven-reversal`,
  `carry-cond-summand`), the increments joining as alternatives. A sum passes the carry through its one summand that
  takes carry entries, read in turn (rule tests `carry-pieces-decay-summand`, `carry-roll-decay-summand`), and its
  other summands are decays (below) or what it adds, with the terms of the operands that the chain of sums adds to the
  carry (`loops._added`, a select adding what each of its cases adds). A join of alternatives as the whole new value is
  read the same way (`Loops.split`), and a case that does not take the carry's entries once replaces the carry there,
  which beside a case that keeps it is refused (a reset, a cache or buffer written along the loop, a shift register
  $\mathrm{concat}(c_{2:}, x_{:1})$: rule tests `cache-rows-refused`, `carry-shift-register`, `carry-reset-sign`,
  `reset-zero-flags`, and `carry-cache-rmw` for a row read and written back at an index the program computes), while
  alternatives inside a case are read in turn (rule test `carry-nested-cases`). A loop nested in the body steps its
  alternatives, its history shared (rule test `carry-nested-flags`).
- *Decays.* A summand that is the carry's entries in the places they pass times a factor (a deterministic rate, or the
  carry as an operand of an elementwise product or of one that such a product multiplies, a select's step times a
  decay, the carry's negation counting as the carry, $c + r\,(g - c)$) is the carry's decay, whose rate $r$ is the
  largest such factor's scale. Each summand is read through its negations and re-indexings, in the places of what they
  negate or re-index (`Loops.unwrapped`), so a decay survives reversals and transposes written inside or outside it
  ($((1 - r)\,c)^\top$, $\mathrm{rev}(c - g\,c)$, $\mathrm{rev}(c) - \mathrm{rev}(g\,c)$,
  $((1 - r)\,c)[{::}{-1}][\pi]$: rule tests `carry-decay-reversed`, `carry-decay-transposed`, `carry-gated-reversed`,
  `carry-rev-gated-decay`, `carry-decay-reversed-twice`), and a multiple of the summand that passes the carry, a join
  of alternatives among them, is its decay ($s - s/2$ with $s = \mathrm{where}(f, c, \mathrm{rev}(c))$: rule test
  `carry-alt-decay`). A matrix acting on the carry is no decay, nor is a product of the carry moved out of the places
  it passes, which takes the carry's entries twice (rule tests `carry-gated-reversal`, `carry-transposed-gated`). A
  decay subtracts: beside the carry passed through, a multiple of the carry by a factor known to be positive whose size
  no rate of the program sets (a positive literal, a nonnegative value such as a gate's sigmoid, or the carry over a
  positive value, $c/q$) is $(1 + f)\,c$, which grows geometrically over the loop and is refused, a negation counting
  once per sign it changes (rule tests `carry-plus-half`, `carry-plus-gated`, `carry-plus-gated-quotient`,
  `carry-double-negation`), where $c - c/2$ and $c - c\,\sigma(z)$ decay (rule tests `carry-minus-half`,
  `carry-minus-gated-quotient`). A factor of unknown sign ($e^g - 1$) or set by a rate is read as a decay, its loop
  rule holding $rL$ at order one. Alternatives decay the carry at the largest rate any case has, while placed pieces
  each decay as they do (`Increment.parts`, one per piece): each piece sums its increments over its own memory
  (`Loops.held`), what the summands beside a placement add lands in every piece, and the initial value stays where some
  piece keeps it (rule tests `carry-pieces-decay-uneven`, `carry-pieces-two-rates`, `carry-piece-keeps-decay`,
  `carry-set-decay`, `carry-piece-keeps-initial`).

**Aggregation over slots** (`Loops.aggregated`). The sum of the increments $\delta$ of $n^{e}$ slots ($e = e_L$, or the
memory of a decaying carry, below) is coherent where the slot mean leads, as a sum over a width axis is, at
$s = \max(e + m_\delta,\ \tfrac12 e + s_\delta)$ with the mean $e + m_\delta$. A dependence on a slot's own member
becomes one on the slots the carry holds, at the same scale per slot: `past` for a forward carry at a slot (mode
`prefix`), `future` for a reverse scan's (`suffix`), and `all` for the carry after the scan (`total`), each view
holding the $n^{e}$ slots its carry remembers (`Loops.view`). A dependence on other slots, through the carry, is summed
over the slots between that both the carry and the view hold, $n^{e'}$ with $e'$ the smaller of their memories, at
$\max(e' + \bar d,\ \tfrac12 e' + d)$, coherent where its mean slope leads, on a view of the slots either holds, and the
sum is at least the random walk of those $n^{e_v}$ independent slots at that scale, $\tfrac12 e_v + d'$ for the summed
$d'$: a weight's steps from SGD's momentum of noise drawn afresh at each step hold every step's draw at the momentum's
whole memory, where the increments' own scale sees it one step at a time (rule tests `loop-draws-momentum`,
`loop-draws-momentum-fast`: DP-SGD's noise under SGD's momentum read $B^{-1/2}$ short before). Past slots seen from a reverse carry, or future ones from a forward carry, become
`all`, since they include the current slot (a later slot's use of the stream depends on this slot's weights). Views of
one slot Gaussian covary where they overlap (`Products.zcov`): the current slot's member overlaps `all` at one slot,
two views overlap extensively, at $2s_z + e$ with $e$ the shorter of their memories, where one is `all` or both are
one view, and `past` and `future` do not overlap. A prefix sum along a growing axis (`cumsum`) is the same aggregation
(rule tests `scan-iid`, `scan-shared`, `slot-*`). A carry whose sign flips at some steps (`Loops.flips`: the value
takes the carry's entries negated, alone, $c \leftarrow x - c$, or in some of its alternatives, $\mathrm{where}(f, -c,
c) + x$, $\mathrm{where}(f, -c + x, c + x)$) sums its increments with signs set by where the flips fall. Their
fluctuations add up as they would anyway, since a sum of independent terms has the same size whatever their signs,
while their mean across the slots, or a mean slope, adds up to anything between one slot's and all of them, so the loop
is refused where that mean leads (rule tests `carry-negated-alone`, `carry-flip-mean`, `carry-flip-case-mean`) and read
as it is where it does not (rule tests `carry-negated-centered`, `carry-flip-case-centered`, `flip-flags-carry`,
`carry-flip-position`).

**The loop rule.** A carry that decays at the rate $r$ per step, $c_{t+1} = (1 - r)\,c_t + \delta_t$, unrolls over $L$
steps to
$$c_L = (1 - r)^L c_0 + \sum_{t < L} (1 - r)^{L - 1 - t}\,\delta_t, \qquad (1 - r)^t = e^{t\log(1 - r)} \approx e^{-rt},$$
so that the recurrence weighs its increments by an exponential that no instruction writes, whose input runs up to $rL$.
The principle holds that input at the exponential's own scale, $rL \asymp 1$, which is the pair of requirements
`term:decay`, $r + e_L \ge 0$ (the run outlasts the memory), and `scale:decay`, $r + e_L \le 0$ (the memory holds a
part of the run), recorded for each decaying carry of a growing loop (`Loops.memory` given the loop) and for each carry
with a rate in a loop of fixed length, where it holds the rate at order one (`Interp.decays`). In a loop of growing
length the calculus reads such a carry as remembering $\min(L, 1/r)$ steps: its increments aggregate over
$n^{e_{\rm eff}}$ slots with $e_{\rm eff} = \min(e_L, -r)$, its initial value is forgotten where $r + e_L > 0$, and its
terms are generic in the rate's directions (`Loops.decayed`), since with $rL$ of order one its value depends on $r$
through the exponential (rule tests `ema-slow`, `ema-fast`). Where $r + e_L > 0$ its fluctuation is renewed within
the loop, so that in the loop only its mean is a mean: its parity is even in its mean alone (`Loops.renewed`), and its
dependence on a slot's own member enters later covariances by the increment's part odd in that member
(`Loops.aggregated` with `short`, rule test `adam-fixed-rates`). Adam at fixed rates, whose moments remember $O(1)$
steps, so reads
$\mathbb E[m/\sqrt v]$ as the gradient's signal over its noise, the noise of $g$ in $m$ pairing with $v$ only through
the part of $g^2$ odd in the samples. A recurrence that writes its factor, $(1 - r)\,c$ or
$e^{g}c$, compounds the same exponential with the input $\sum_t (-r)$ or $\sum_t g$, so that the requirement is on that
sum and never on one step's $g$: on a running carry the calculus reads $(1 + d)\,c$ as $c + d\,c$ (`Terms.near_one`)
where the product reaches that carry's new value (`loops._feeding`, the instructions of the loop's body that the new
value depends on, through calls, conds and inner loops: two micro-steps by an inner `lax.scan` of length 2, rule test
`decay-inner-scan`), so that the carry passes through, $d\,c$ is its decay, and the factor's own exponential loses its
site (rule tests `ema-slow-factor`, `ema-fast-factor`, `decay-rate-grad`). So does an exponential of the same step's
decay that the
program takes elsewhere, its input the same terms at the same levels a literal apart and depending on the same Gaussians
(a gate $e^{-r\lambda z}$ of a datum $z$ beside the decay $e^{-r\lambda}$ keeps its site, rule test `decay-data-gate`,
though not beside a decay that depends on the data, §10), or its expm1 (RG-LRU's input
gain $\sqrt{1 - a^2}$ written $\sqrt{1 - e^{2 \log a}}$ or $\sqrt{-\mathrm{expm1}(2 \log a)}$ beside a scan that takes
its own $e^{\log a}$, before the scan or after it: `Interp.step_decays`, rule tests `decay-twin`, `decay-twin-after`,
`decay-twin-expm1`), while an exponential of the same parameter at another level keeps its site (`decay-twin-other`).
A product that makes no new value of the carry is no decay: the cotangent autodiff sends to a loop's input,
$e^{s}(\bar c + \bar y)$ for a gain $e^{s}$ on that input, keeps the gain's site (rule test `gain-on-input`).
A factor near one times the carry and what is added to it,
$(1 + d)(c + y)$, is $(1 + d)\,c + (1 + d)\,y$ read so, written forward ($h \leftarrow a\,(h + x)$) or by autodiff,
which writes a scan's cotangent carry this way where every step's output is read, $f\,(c + \bar y_t)$ for
$h \leftarrow f h + u$ (rule tests `every-step`, `every-step-tanh`, suite case `ssm-every-adam`), unless $y$ reads
the carry at its own order: $(1 + d)(c + c/2)$ grows as $1.5^L$ and is refused, as
$c + c/2$ is (rule test `growing-sum-refused`, `Terms.reads_carry`). A decay term $d'c$ in $y$ is no such reading, so
a decay taken in two half steps, $a\,(a\,h + x)$, compounds as $a^2$ (rule test `decay-twice`), at any rate (three
times at a rate of order one, rule test `decay-thrice-order-one`), and so do the steps of nested inner scans (rule test
`decay-nested-scans`), nor is another carry $m$, $a\,(h + m)$ or $a\,(h + m/2)$ (rule tests `decay-other-plain`,
`decay-other-carry`). A product a sum distributes over its summands keeps no operands, so a contraction
$a\,(h - (a\,h)/2)$ and a training step $(1 - \eta\lambda)(w - \eta g)$ read as their expanded spellings do (rule
tests `decay-contraction`, `decay-weight-decay-product`), and so does a growth spelled that way (§10). A power $(1 +
d)^t$ of a value near one by a
deterministic
count (a step counter, or a literal exponent that grows with the size), and a cumulative product of values near one
along a growing axis, compound to $e^{td}$, a factor of order one with its mean (rule test `compound-varying`) and no
site, whose requirement is $s_d + e_t = 0$ (none where $d$ is an exact zero, $1^n$ or a cumulative product of ones:
rule test `undiscounted`, and an integer exponent's growth
read to the nearest quarter as a literal's is),
with $e_t$ the count's scale or, for a step counter, the length of the growing loop that steps it, and which varies with
$d$ as an exponential of $td$ does ($(1 - w/n)^n$ is $e^{-w}$, its slope in $w$ of order one: rule tests
`pow-size-slope`, `int-pow-size-slope`; `Interp.compounded`, `Interp._rule_cumulative`, suite cases
`decay-weights-*`).

**Values near one** (`Terms.ones`, `Terms.cancel_ones`). A value is known to be $1 + d$ where it is a literal or a
constant equal to 1 ($d = 0$), an exponential ($d = e^u - 1$, its input's part with the mean of $u^2/2$ that
`Interp.vanishing` adds, so that $e^l - 1 - l$ keeps it: rule test `exp-minus-linear`, with $u$ read as the rule reads
it, a stack's steps at once and an entrywise product with an initial matrix a matrix: rule tests `exp-stack-slice`,
`exp-square-minus-one`), a layout of a value near one, a sum $(1 + d) + x$ (with the deviation $d + x$), a difference
$(1 + d) - x$ (with $d + (-x)$, while $x - (1 + d)$ is near $-1$), a product of two values near one ($d_1 + d_2 + d_1
d_2$, exactly: rule test `ones-product-cross`), a quotient of two with a small $d_2$, $d_1 - d_2$ (a literal 1 is $1
+ 0$: rule test `reciprocal-near-one`), a power of a value near one by a literal exponent with $y d$ small, $(1 + d)^y
= 1 + y d + \dots$ (RG-LRU's $1 - a^2$ of a gate near one: rule test `near-one-power`, while $(1 + d)^y$ with a $d$
that grows is $d^y$, as the power's own rule reads it: `pseudo-huber`, $(1 - a/n)^n$, whose exponent grows with the
size, is $e^{-a}$: `power-size`, and $(1 + a/n)^{1/n}$, whose exponent shrinks, is $1 + a/n^2$: `power-shrinking`, as
$(1 + \sqrt n z^2)^{1/n}$ is $1 + \log(\sqrt n z^2)/n$, its deviation the exponent times a $\log d$ of order one:
`grow-dev-shrink`), a literal power $c^y$ with a small literal $y$,
$e^{y \log c}$ (a decay written $0.01^{1/T}$: `power-decay`), or a select of cases that are all near
one, its deviation what their
deviations share plus the rest of each times its step (§4). A select whose cases are not all near one is not, since a
branch counts only where it is taken ($\mathrm{where}(x > 0, 1, 0)$ is zero half the time: rule test `one-minus-mask`). A difference of two values near one
is the difference of their deviations, $(1 + d_1) - (1 + d_2) = d_1 - d_2$, the ones cancelling exactly, which gives
optax's moment update $(1 - \beta)\,g + \beta\,m$ with $\beta = 1 - r$ the weight $r$ (rule test `ones-cancel`). Such a
difference keeps the exponentials that made its operands near one (`one_site`), so that $r = 1 - e^{-\Delta}$ computed
before a loop and $(1 - r)\,h$ inside it is the decay $e^{-\Delta}\,h$ as written inside the loop.

**Carries that each step replaces** (`loops.replaced_carries`, `Loops.replacement`) are read from the body's data flow
(through calls, conservatively through nested loops and branches, a product by a literal zero cutting it). A carry
whose new value does not read it (Adam's first moment at $\beta_1 = 0$) remembers one slot, and a running maximum, the
maximum of an operand that reads the carry and an operand $x$ that does not (AMSGrad's $\max(\hat v, v)$, Adamax's
$\max(\beta_2 u, |g|)$), is at $x$'s scale and depends on each slot's $x$ as their average does, over as many slots as
the carry's decay inside the maximum remembers, while a running minimum, which shrinks with the slots it remembers,
stays refused.

**Typical slots and the carry through a slot** (`Loops.typical_parts`). After the scales converge, the carry's terms
are the least fixed point at the converged scale, started from the initial value's parts and an unlabelled rest that
keeps the gradient marks its carry has (a moment started at zero is the gradient's term too), a parameter's rest being
its learned change at the scale of the increments the converged carry sums. The iterates before convergence are no
slots, since an early one would label the fixed point with what only the first slots see. What the body reads after a
slot's update (a recurrent model's output from its state) is the carry through the slot, the sum over the slots so far,
of which the slot's own increment is one summand (`Interp.eval` with `through`), and the final carry is the total
aggregate plus the initial value where it is remembered, a parameter's with its two terms (`Loops.two_terms`).

**Parity components.** Records carry parity components (`par`), a map from the set of Gaussians a part is odd in to
its scale (`records._par`): an entry's own Gaussians over the width (a parameter vector's, a matrix product's Z-hat, one
Gaussian for one matrix applied again to one input as `Products.zcov` reads it, rule test `coherent-matrix-twice`, a
drawn constant's) and one slot's weights in a depth analysis are random variables of a fixed number whose odd functions
have no mean. A product combines odd sets by symmetric difference and adds scales (`records._pmul`), its fully even part
being a mean, an odd function keeps odd numbers of its input's components, an even one even numbers and any other up to
three (`records._pfunc`, a transcendental of a small input by its Taylor series, each power of the input's parts at
their own sizes against its scale of 1), a sum joins the components, and a covariance adds those that match. A record
keeps its fully even part and its 24 largest odd components (`records.PAR_KEEP`), since every step of a training loop
draws Z-hats of its own, the fewest Gaussians first among equal sizes (rule tests `tied-coherent-pair`,
`tied-coherent-pair-13`, `crowded-pair`). Its fully even part is its mean (`records._mean_part`: a product's mean that
its covariance finds, two Z-hats of one matrix pairing there, stays in its components), and a record that carries no
components is even at its scale where it holds no Gaussian (a literal, a hyperparameter), where it is a scalar, common
to every entry, or in an analysis where a loop's length grows (depth, context: its components are one slot's), and a
vector is otherwise odd in a Gaussian of its own beside its mean (`records._par`: a sum over a fixed axis), so that its
product with an even value has no mean (rule tests `centered-draw`, `centered-fixed-sum`, `mean-two-zhats`,
`mean-own-fixed-sum`, and `glu-call-coherent`, where reading the scalars so crowded a gate's coherent pair out of a
function's inputs). A sum over a fixed axis keeps none of its input's components (§10), so where a loop's length grows
it reads as even. Over the width this is what pairs a slope with no mean against the backward pass's copy of it: $\sum_i
w_i\,\phi(z_i + \eta\, w_i\,\phi'(z_i))$ for an even $\phi$ ($z^2$, $|z|$, $\cos z$), whose $\phi'$ is odd in $z_i$,
holds $\eta \sum_i w_i^2\, \phi'(z_i)^2$, a mean, which mean slopes alone (the first Hermite term, which leads for an
aggregate) read as centered (rule tests `coherent-square`, `coherent-abs`, `coherent-cos`, `coherent-sqrt-square`), and
a gated unit's $\mathrm{silu}(a)\,b$ trained by SGD pairs the forward's $b$ with the backward's. When some scan's length
grows (`records.MODE.parity`, set in `program.interpret`), a slot's own dependences pair through the components alone,
and the samples drawn afresh at every step are odd in their source (`Products.shrink_sum`).

## 7. Constants, literals and numerical safeguards

**Constants the program closes over** (`Interp.constant`) are read once per variable, their scale the exponent of their
root mean square between the two traces, snapped to the nearest quarter (`trace.snap`: the root mean square of
$0, \dots, n - 1$ at $n = 8$ and $16$ gives 1.07, which snaps to 1). A constant along one or two growing axes whose
values look like independent draws from a continuous distribution (`trace.drawn`: random around zero, finite and below
$10^6$, every value distinct, none of magnitude exactly 0 or 1, and neighbours along every growing axis of at least
eight entries that differ on average by at least half the spread) is a centered Gaussian source, a vector with a fresh
Gaussian or an initial matrix named `const:k`, computed from parameters alone, a parameter that does not learn (a power
iteration's start, a fixed random projection), one source per array of values however many variables hold it, and
so is one whose axes are permuted (`R.T` of a numpy array, a new array at each use, with one growing axis or two:
rule tests `const-transposed`, `const-transposed-rows`) or a vector with axes of size one added or removed
(`r.reshape(1, n)`, rule test `const-reshaped`). Any other constant is deterministic, a scalar at its scale with
a mean there, laid along its axis where it has one growing axis (positions, a mask, an adjacency, a rotary table), while
an
array of zeros is an exact zero, an integer array is bookkeeping, and an array of ones at both traced sizes is near one with $d = 0$ (rule
tests `positions-folded`, `rope-table`, `table-sum`).

**Literals** (`Interp.lit`). A literal of value 0 is an exact zero, and one that is not finite (the $-\infty$
identity of a max-reduction) is a sentinel (Safeguards below). Any other is a deterministic scalar whose scale is the exponent its value shows
between the traces, snapped to the nearest quarter (a $1/\sqrt{d_{\rm head}}$ computed in Python is
$d_{\rm head}^{-1/2}$, and $L - 1$, at $L^{1.10}$ between depths $L = 8$ and $16$, is $L$), so that a literal that does
not change with the size is of order one, a term where it is added or compared, and a literal that is 1 at both
traced sizes is near one with $d = 0$ (one that is 1 at the base size only, $(n/32)^{0.1}$, grows: rule test
`literal-one-at-base`). A sum, difference, product or quotient of literals, or a power, root, logarithm or exponential of them, has a
literal's value (`prims.FOLD`, integer powers and squares among them: rule test `eps-square`), so that the exponent
autodiff writes in the derivative of $x^{3.0}$, $\mathrm{pow}(x,
3.0 - 1.0)$, is the literal 2 (rule test `pow-float-grad`), and one of a safeguard's magnitude is a safeguard as that
literal is ($e^{-20}$ computed as `jnp.exp(-20.0)`: rule test `folded-eps`) unless it is made of a literal that holds a
$\log n$ ($e^{-2 \log n}$ is $n^{-2}$: rule test `fold-log-eps`). A fold with no real value (a negative number to the
power $1/3$, $\infty - \infty$) has none (rule test `fold-complex`).

**Safeguards** (`prims.is_safeguard`). A literal that does not change with the size and whose magnitude is at most
$1.0001 \times 10^{-3}$ (float32's 0.001 is $1.00000005 \times 10^{-3}$) or at least $10^6$ is a numerical safeguard (a
normalization's $\epsilon$, a floor, a mask's sentinel, $\pm\infty$), and so are a constant that holds one such nonzero value in
every entry, read as that literal (`Interp.constant`), a safeguard laid out, a fold of literals of a safeguard's magnitude ($2^{100}$ by `integer_pow`:
rule test `int-pow-sentinel`), and a safeguard times or over a constant, a value with no
dependence, no data, no terms and an exponent that no hyperparameter moves (`Interp.note`). A hyperparameter times a
safeguard (picodo's $\epsilon = 10^{-8}\,\epsilon_{\rm mult}$, suite case `adam-eps-mult`) is a term. A safeguard is
taken in its limit, $\epsilon \to 0$ and the sentinel $\to \infty$: an addition drops a small one wherever another operand is
not exactly zero, and is a sentinel wherever an operand is one whose value the program fixes ($-\infty + 1$ is
$-\infty$: rule test `sentinel-sum`), so that a
small one counts only where what it guards is zero ($0/\epsilon = 0$, rule test `norm-of-small`), it
adds no terms to a sum and no operand to the site of a maximum or a comparison, a comparison with a small one is a
comparison with zero, and a sentinel whose value the program fixes (a literal, a constant array of one value, a
sentinel times such a constant, $-10^9$ `jnp.ones(n)`, never a mask's bias $\mathrm{where}(m, 0, -10^9)$, which holds two
values, a select's value being a literal's only where every case is that literal) is an infinity of its sign
(`Interp.sentinel_bound`): a bound never reached leaves the value itself, the same array, which the terms read as no
instruction, an exact zero kept (a safeguard floor under a value that cannot be negative and is no exact zero,
$\max(\mathrm{rms}(p), 10^{-3})$, a floor of $-\infty$, $\max(x, -10^9)$, and a ceiling of $+\infty$, $\min(x, 10^9)$
or `jnp.clip(v, 0, 1e9)`), a bound always reached is the bound, $\max(x, 10^9)$, and no value, a matrix's entries
included, equals a sentinel (rule
tests `clip-sentinel-guard`, `min-array-sentinel`, `max-neg-sentinel`, `max-neg-array-sentinel`, `max-pos-sentinel`,
`sentinel-clip-no-site`, `max-mask-bias`, `max-neg-ones`, `eq-sentinel`, `eq-sentinel-matrix`, `zero-sentinel-floor`),
and a safeguard times a constant is small as its value is, $10^{-8}$ `jnp.ones(n)` an epsilon and no sentinel (rule
test `min-small-array`). The branch that a guard against an exact zero, or a comparison decided at a typical
step, does not take is a safeguard too (§4), and the exact-symmetry finder lets a literal safeguard, an array of
zeros the program closes over, a sum or select of zeros alone and a zero a call returns pin no scale
(`symmetry._literal`, `symmetry._const_units`, rule tests `zero-sum-symmetry`, `zero-call-symmetry`).

**Integers, positions and draws.** Integer bookkeeping (a step counter, token ids) is a record of order one (rule test
`finite-flag`), a float of any width being a float (bfloat16 included: rule test `bf16-roundtrip`), while positions,
integers computed from integers that have a size, keep their size, and `iota` along a growing axis of $n^e$ entries is a
deterministic vector of scale $e$ (RoPE's angles, ALiBi's distances, rule test `positions-iota`). Random bits read as
floats (`bitcast_convert_type`: dropout's mask) are a draw of order one with a mean of order one, independent of
everything but its key, as the data are. jax.random's draws from a distribution symmetric about zero (normal,
Rademacher, Laplace, logistic, and a uniform over an interval symmetric about zero) are centered draws, read by the name
of the function that draws (`Interp.draw`), since their instructions write $2u - 1$ from bits whose mean no rule
subtracts (rule tests `normal-draw-sum`, `uniform-symmetric-sum`, and `normal-draw-in-loss` and
`uniform-symmetric-draw-in-loss` for a draw inside a differentiated loss, whose calls are inlined but for the samplers),
and a uniform over $[-b, b]$ is $b$ times one (a Kaiming uniform at $n^{-1/2}$), its interval read as symmetric from the
values the program fixes or from a bound written as the other's negation ($b$ a hyperparameter or a datum: rule test
`uniform-param-bound`), and from the width $2b$ that partial evaluation hands the sampler in place of the upper bound
where jax.grad differentiates a scan that draws (`interp._width_given`, rule test `uniform-split-scan`). A draw is a
function of its key: one array wherever the same sampler reads keys of one value number (`Interp.number`: a key the
program fixes is numbered by its values, any other by the instruction that computes it from numbered values), so a draw
from `PRNGKey(0)` in the training step and again in the final loss, inside a loop and after it, or in a jitted helper
and outside it, is one array (rule tests `draw-after-loop-same-key`, `draw-helper-same-key`, `matrix-draw-after-loop`).
In a loop, a key that reads a stacked input's slice or a carry the body changes (`fold_in(key, t)`, a key split off the
carried one) changes from step to step, and one the body hands back, through a call too, or replaces by a value that
reads nothing changing does not (`loops.changing`, `loops.moving`, rule tests `loop-draws-jit-key`,
`loop-draws-const-key`), and a sampler draws afresh where its key changes, whatever else it reads (bounds a learned
scalar sets, rule test `noise-uniform-param-same`). The steps of a loop of fixed length number their keys apart by
themselves, so its draws need nothing more, but for the steady state's repeats of the training loop's last step, which
stand for later steps and draw afresh where the key changes (`Loops.steady_state`), so that noise drawn afresh at each
step meets the next layer's learned change incoherently, $n^{-1/2}$ below it under µP, and the same noise at every step
meets it at its scale. A centered draw along a growing axis is an origin of its own, one per array: its terms carry a
label `draw#k` made as a nonlinear instruction's output's is (`Terms.fresh`), so that $h + \sigma\xi$ holds two terms,
the draw's held to the scale of the next instruction it reaches through the initial weights, and its Gaussian is one of
the program's draws (`Interp.draws`). Whether a learned change covaries with a draw is read off the records at no level
of either (`Products.covaries`), by the covariance every product's mean is read with (§3): through a Gaussian both
depend on with a slope, a parity component they share or their own means, two Z-hats of one matrix covarying only
through their inputs (their overlap on inputs that do not covary is a fluctuation, whose conditional covariance zcov
otherwise reads). A matrix covaries with a value through what it is made of: a Z-hat of the matrix itself the value
depends on, a scaling along either axis (weight normalization's $\mathrm{diag}(g/|V_i|)\,V$), either factor of its outer
products and either axis of its outer maps, as an entrywise product of matrices does through either factor and a stack
through its items, while two matrices are taken to covary (rule tests `noise-wn-fresh`, `noise-masked-matrix`). A sum
over a growing axis that pairs the learned change of a parameter along a growing axis with a centered value made with a
draw (one that depends on a draw's Gaussian, through any view of it, or on the Z-hat of a matrix applied to such a
value, `Terms.from_draw`), beside the change or multiplied into it (the change's part then holds the draw's label, which
a change merely trained on noise does not), pairs the two incoherently where they do not covary, and its part is then no
term (`Terms._degrees`, `Terms.incoherent`). With one operand (a reduction of a product) the product's own two operands
are the pair, through any linear image of the product (a scaling, a division by a constant, a select's case, a layout:
`Terms._degrees`), so a readout written as a sum or as a contraction, halved, masked, transposed or reversed before the
sum, and a draw beside the change or in its operand, read alike (rule tests `noise-weight-dot`, `noise-weight-sum`,
`noise-readout-sum-div`, `noise-readout-sum-where`, `noise-readout-sum-T`, `noise-readout-sum-rev`). A pairing whose
operands covary is a term at every level, its coherent part leading its fluctuation or not: the same noise at every step
with its strength written $n^{-1}$ holds the readout's term $n^{-3/2}$ short (`noise-same-low`), so the requirements do
not change with the exponents. The change covaries with what a step whose change it holds read: a draw the loop closes
over, makes from one key at every step, takes broadcast along the steps, carries, or reads at one step only, what the
step computes from it ($\tanh\xi$, a clip, random features $\sin(x W_r^\top)$ of the data), features that a matrix the
steps do not train makes of the data at every step, whose Z-hats at the steps are Gaussians of their own that covary
through the input they share (`Products.zcov`, rule test `rf-frozen-matrix`), and random Maclaurin features $(x
W_1^\top)(x W_2^\top)$, a product of centered draws that the change meets through its square, which no mean slope
carries and its parity does (`rf-maclaurin`). So noise new at each step, noise that reaches the change only through an
initial matrix, a Z-hat of the matrix on the noise (`noise-through-matrix`), a draw no gradient read (made before or
after training and read only by the loss evaluated with noise, in an evaluation loop, a helper called twice or a metric
summed in the loop: rule tests `noise-eval`, `noise-eval-loop`, `noise-eval-jit-twice`, `noise-eval-before`,
`noise-metric`), a centered function of such draws (noise clipped to $[-2, 2]$ or to $[-c, c]$ with $c$ a
hyperparameter, NoisyNet's $\mathrm{sgn}(\xi) |\xi|^{1/2}$) and random features of a fresh draw meet the change only
incoherently, while $\sigma^2\xi^2$ has a mean that the change meets coherently (rule test `noise-quad`) and
$\tanh(\xi_t + r)$, with $r$ a random array the program closes over, shares $r$'s Gaussian with a change learned on it
(`noise-plus-random`). A parameter has no growing axis along the batch, so over the batch size the rule never applies.
The steady state's levels read a draw's label without its number, as each repeat's draw is a new array, so a carry that
holds the steps' draws (noise carried to the next step, an Ornstein-Uhlenbeck process, noise added to the gradient
before a momentum) settles (`loops._levels`, rule test `noise-carried`). These spellings read alike, $h + \sigma\xi$,
Gaussian dropout as $h + \sigma h \xi$ or $h (1 + \sigma\xi)$, a learned scale $s\xi$, whose own change times the draw,
met by the next layer's initial weights, stays a term, a readout written as a sum, a second phase of training, whose
loop trains the parameters the first returns, a gradient taken unmarked, noise clipped or bent by a centered function,
and noise in a scanned stack of layers, whose sampler JAX's partial evaluation splits under jax.grad into a call with no
inputs, its constants, beside the call that reads the key (rule tests `noise-fresh-steps`, `noise-same-steps`,
`noise-dropout-sum`, `noise-learned-scale`, `noise-learned-scale-own`, `noise-readout-sum`, `noise-two-phases`,
`noise-vjp`, `noise-pre`, `noise-clip`, `noise-cliphp`, `noise-nnet`, `noise-scan`, `draw-input-data`), and a draw a
step whose change the parameter holds read is data to it: noise drawn between two phases of training and read at every
step of the second, one draw broadcast along the steps, $\tanh$ of one key's draw computed in every step, random
features of one draw, and the first step's draw read again after training (`noise-between-phases`, `noise-xs-same`,
`noise-fn-same-steps`, `rf-same-features`, `noise-first-step`, `rf-first-step`). A draw along fixed axes alone is data,
which a learned change meets as it meets any input (`draw-fixed-axis`: a batch of inputs drawn at each step pins the
first layer's rate). A loop over a growing length reads its body once for every slot, so there a draw whose key changes
is each slot's own, by its instruction, a Gaussian indexed by the slots and odd in itself where it is centered, and a
new one at each step of a training loop around it whose key changes, traced or a repeat of the steady state's, as other
draws are (rule tests `slot-noise-fresh` and `ctx-noise-same`, against `slot-noise-same`), and a centered draw is odd in
its own Gaussian in every analysis, so that beside a loop whose length grows it pairs only with what holds it
(`draw-beside-scan`), so that $T$ fresh draws, and the step's data times its draw, sum to $T^{1/2}$ (rule tests
`loop-draws`, `loop-draws-split`, `loop-draws-data`, and `loop-draws-two-scans` for two loops of one body), where one
key at every step sums to $T$ (`loop-draws-same`, `loop-draws-fold-const`). A centered draw along two growing axes is an
initial matrix of its own, as a random constant is (`Interp.constant`): $\sum D$ reads $n$ and $\sum D x$ reads $n$
(rule tests `normal-matrix-draw-sum`, `normal-matrix-draw-product`), one matrix at every step of a loop whose key does
not change and a new one at each step where it does (`matrix-draw-steps-same`, `matrix-draw-steps-fresh`), and a weight
perturbed by noise at its own scale, $W + \sigma \varepsilon$, is refused as a sum of two initial matrices at one scale
is (§10). A draw with a mean along two growing axes (an attention dropout's mask over the context) is one value of order
one with its mean, the independence of its entries unread. A centered draw along three growing axes, one along two drawn
afresh at each step of a loop over a growing length, and one drawn afresh in one such loop and the same in another
around or inside it are refused, as no record holds them (rule tests `normal-cube-draw`, `loop-draws-nested-refused`).

## 8. Eigendecompositions

A preconditioner of a matrix optimizer is a moving average of the outer products of its gradients $G$,
$H = \sum G G^\top$, so that at a fixed number of steps and examples it has a fixed number of nonzero eigenvalues, on
the span of its outer products, and a bulk of zeros (`calculus/spectral.py`). `Spectral.eigh` reads $\mathrm{eigh}(H)$
for a matrix record that is a sum of outer terms $uv^\top$, and refuses any other. Its eigenvectors $V$ (`eigb`) are
the span's unit vectors $u/|u|$, with $|u|$ at $\frac12 E + s_u$ since a sum of squares is coherent, each part losing
the dominant part's degree vector, and its eigenvalues $w$ (`spec`) have a span part, the eigenvalue $u \cdot v$ of
$uv^\top$ with $u$ along $v$, and a bulk part, an exact zero. A matrix of fixed size has orthonormal eigenvectors of
order one and its eigenvalues at its scale.

An elementwise function $c$ of the eigenvalues ($\max(w, 0)$, $+\,\epsilon$, $(\cdot)^{-1/4}$) acts on each part by the
scalar rules, each part with sites of its own (keyed `/span` and `/bulk`), so that the bulk's $0 + \epsilon$, one term,
compares nothing while the span compares $\epsilon$ with the eigenvalue. $V\,\mathrm{diag}(c)\,V^\top$ is a function of
the matrix (`smat`), $c_{\rm span} P + c_{\rm bulk}(I - P)$ with $P$ the projector on the span, which acts on a factor
$f$ of another matrix (`Spectral._smat_apply`) as $c_{\rm span}\,f$ exactly where $f$ lies in the span and as
$c_{\rm bulk}\,f$ elsewhere, since on a factor in the span the bulk term vanishes, which a sum of the two scales would
overcount by $c_{\rm bulk}/c_{\rm span}$. A factor lies in the span where it shares a Gaussian with the span's unit
vectors (`Spectral._in_span`), since the span holds the current gradient's factors and a factor of the gradient's
tangent lies in the span of the preconditioner perturbed along with it.

SOAP's rotations follow the same structure, with $Q_L$ and $Q_R$ the eigenvectors of the left and right preconditioners
and $X$ a sum of outer products: $Q_L^\top X$ gives each row factor's coordinates in the eigenbasis (`halfL`), of size
$|u|$ on the span (a factor outside the span is refused), $(Q_L^\top X)\,Q_R$ gives the span-by-span block $Y$
(`eblk`), every other block exactly zero, which Adam maps to $0/\epsilon = 0$, and the rotations back,
$Q_L\,Y\,Q_R^\top$, put the block onto the span's vectors (`halfR`, then outer terms), refusing a nonzero bulk block,
while a side of fixed size (a readout's $1 \times n$) rotates by an orthonormal matrix of order one. Products of terms
through spectral records are formed explicitly (`Terms._times`, a product whose parts multiply). The suite cases
`mlp3-relu-shampoo` and `mlp3-relu-soap`, a 3-layer ReLU MLP whose preconditioners are held fixed in derivatives (`stop_gradient`, since an
eigendecomposition's derivative divides by eigenvalue gaps, infinite on the degenerate bulk), pin these rules to the
answer of Qiu et al. (2025, Table 1, unblocked): learning rates $(\text{fan-out}/\text{fan-in})^{1/2}$, µP
initializations, and $\epsilon$ at the preconditioner's eigenvalue for Shampoo ($n^{-1}$, $1$, $n$ for the input,
hidden and readout matrices) and at the rotated gradient's entry for SOAP ($n^{-1/2}$, $1$, $n^{1/2}$).

## 9. Library constructs

Library code (optax, Flax, HuggingFace's Flax models, the paper's picodo programs) writes some operations in forms that
hand-written programs do not, and the rules of §§3-8 read each form below as described.
- **Outer products and initial matrices.** `jnp.outer(u, x)`, or `u[:, None] * x[None, :]`, is the outer product
  $ux^\top$ (`Products.outer_of`), so that $\sum (W \odot \mathrm{outer}(\tanh(Wx), x)) = \sum_i \tanh(z_i)\,z_i$ is of
  order $n$ (rule test `sum-of-product`), and a row sum of an initial matrix is $V\mathbf 1$, a fresh Z-hat (weight
  standardization's row mean, suite case `weightstd-adam`).
- **Closed-over arrays.** A random array the program closes over is a parameter that does not learn (§7, suite cases
  `spectralnorm-adam`, `spectralnorm-jit-adam`), and a contraction over a growing axis with a table, an adjacency or a
  mask sums as two vectors do (§3, rule tests `table-sum`, `table-contract`, suite cases `gnn-*-nodes`).
- **Comparisons used as numbers, and routers.** In `one_hot(tok, vocab) @ emb` over axes that do not grow, the
  predicate is an indicator of order one with the compared value's dependences, so the program reads as the lookup
  `emb[tok]` (`Interp._rule_dot_general`, rule test `onehot-contract`), and as a contraction over a growing axis it is
  refused, while a mask's mean (`sum(mask * l) / sum(mask)`) and a one-hot's sum read as §4's indicators and a
  one-hot over a growing axis times a value that varies is refused (§4). The
  values of `top_k` are sized as a maximum is and its indices are an integer tag (suite case `moe-topk-adam`).
- **Guards and safeguards in optax.** optax.lamb guards its trust ratio with
  `where(param_norm == 0 or update_norm == 0, 1, ratio)` and a safe norm, which read as guards against an exact zero,
  so that the ratio is taken (suite case `optax-lamb`), optax.adafactor floors the parameter's root mean square at
  $10^{-3}$, a floor that leaves the root mean square itself (`optax-adafactor`), and optax.yogi starts its moments at
  $10^{-6}$, a safeguard that stays one when the update multiplies it by $\beta_1$ (`optax-yogi`).
- **Clipping and accumulation.** optax.clip_by_global_norm writes `select(|g| < c, g, g c / |g|)`, a comparison of two
  values that decides a branch, whose site compares the threshold with the gradient's norm as a minimum's does (suite
  case `optax-clip-adam`), `jnp.clip(x, -c, c)` is the symmetric clamp of §4 (`mlp3-hardtanh-adam`), and
  optax.MultiSteps multiplies its accumulated update by its emit flag, a test converted to a float, which is the matrix
  or zero at the matrix's scale (`optax-multisteps`).
- **Branches on the step count.** ADOPT sets $v \leftarrow g^2$ at the first step, NovoGrad starts its moments under a
  `lax.cond` on the count, and RAdam rectifies once $\rho_t$, a schedule of the count, passes 5. Over the batch size
  each comparison is decided at a typical step and the first steps' branch is a safeguard (§4, rule tests `first-step`,
  `first-step-cond`, `schedule-decided`, suite cases `batch-optax-adopt`, `batch-optax-novograd`), while over the width
  `lax.cond` evaluates both branches (suite case `optax-novograd`).
- **Decays and state as optax writes them.** A moment's update $(1 - \beta)\,g + \beta\,m$ with $\beta = 1 - r$ taken
  from the program has the weight $r$ by the cancellation of ones (suite case `batch-optax-adam`), a bias correction
  $1 - \beta^t$ is a compounding (suite case `optax-muon-batch`), and AMSGrad's running maximum, Adamax's decaying
  maximum and schedule-free AdamW's iterate, which keeps no first moment, are replaced carries (§6, suite cases
  `batch-amsgrad`, `batch-adamax`, `batch-schedule-free`).
- **Data in a loop.** In a loop of growing length a carry or a slice that stands for data is data in the body, so that
  the gauge reads the first use of a weight first used there, a looped stack's branch weights among them (suite cases
  `looped-*-completep`, whose branches scale as $R^{-1}$).
- **Normalizations as libraries write them.** Flax's `nn.LayerNorm` writes its variance as
  $\max(\overline{x^2} - \bar x^2, 0)$ and multiplies its scale into the normalizing factor: the normalization is one
  instruction whose input is the stream, its inner sites made of the stream's terms are dropped, a constant term of the
  stream (XGLM's closed-over sinusoidal positions) counts among the stream's own terms, and the gain's terms keep their
  slope (§5, suite cases `flax-layernorm-adam`, `flax-layernorm-table-adam`, rule test `gain-slope`), while a floor
  $\max(v, \epsilon^2)$ made from a hyperparameter stays a site of its own (suite case `adam-floor`), and positions
  added after a normalization meet the first attention raw (suite case `positions-after-norm-adam`).
- **Lookups and objectives over the batch size.** The scatter-add that transposes a lookup sums the batch's positions
  as a sum over a shrinking axis (§3, suite case `batch-embedding-adam`), and optax's cross-entropy,
  $\mathrm{logsumexp}(x) - x_y$, is one objective, since no weight tells its summands apart, while a z-loss times its
  weight is another (§5, suite cases `batch-ce-adam`, `tied-capz-adam`, `tied-capz-aux-adam`).
- **Fused projections** (`unfuse.py`). One matrix that computes Q, K and V (or a gate and a value), cut into blocks
  along a growing axis, whether contiguous, strided head by head (GPT-NeoX), taken at an index along an axis of fixed
  size (BLOOM) or cut unequally (grouped-query attention), is traced again as one initial matrix per block with the
  leaf's one hyperparameter, since the rows of an initial matrix are independent while a slice would read as the vector
  it was cut from. Every value that carries the cut axis is held as its blocks, joined where the program contracts or
  reduces that axis, an operand of size one along that axis (a keepdims mean, a count per position) going to every
  block whole and one that the blocks do not divide joining them at that instruction alone, and the rewrite is an
  identity of the program's values (rule tests `split-*`, `index-bloom`, `slice-qk`, `fused-row-squeeze`, `fused-rev`,
  `fused-cumsum`, `fused-pad`, `fused-center-row`, `fused-cummean`, `fused-stack-row`, suite cases `fused-qkv-*`,
  `fused-swiglu-adam`). The pass follows a leaf's axis through reshapes as the factors it is split into, and an axis of
  size one is never part of a leaf's axis, the leaf's own or a reshape's: Flax's LayerNorm reshapes its scale to
  $(1, 1, n)$, and a product that broadcasts those axes over the batch and the frames does not make a dropped frame a
  cut of the features, nor does a row taken from a batch cut a $(1, n)$ token broadcast over it (rule tests
  `fused-gain-rows`, `fused-token-rows`). A weight that an instruction without a block rule takes whole (sorted along
  the cut axis) is refused, its blocks being two initial matrices. The rewritten program is pruned, and a block no output
  reads goes with all that only it feeds: the gradient of such rows is a block of exact zeros (the transpose of a slice
  pads them), which passes through the rewrite's instructions as one (a product with it is zero without reading the
  other operand, a sum with it the other summand: `Runner.bind`), so that ViT's LayerNorm of the patches, whose
  classifier reads the class token alone, goes with its statistics, and rows no output reads hold no hyperparameter,
  also where the LayerNorm is a jitted function (rule tests `ln-unread-rows`, `ln-unread-rows-jit`, `fused-dead-rows`). A leaf read position by position along an axis that does not grow (`X[0]` and `X[1]` of a $(2, n)$ leaf, a DenseGeneral kernel's $(n, 3, n)$ Q, K and V, RoPE's two halves of a
  head, stacked layers $W_l$) is cut the same way, each position read on its own being an independent draw (rule tests
  `rows-of-leaf`, `halves-pair`, `stacked-blocks`, `stacked-vmap`, `kernel-n3n`).
- **Pooling, groups and frozen statistics.** `reduce_window_max` over windows along axes of fixed size is at its
  input's order with its dependences and is a site, `reduce_window_sum` is linear, and a max pool's backward,
  `select_and_scatter_add`, is its first operand's record, the pooled output's cotangent routed to the selected entries
  (rule tests `max-pool`, `avg-pool`, `max-pool-backward`). A convolution with a fixed number of groups reads as a
  dense one (rule tests `grouped-conv`, `grouped-conv-grad`), and a BatchNorm by running statistics the program never
  updates subtracts a closed-over array of zeros, which pins no scale (rule test `frozen-norm-symmetry`).
- **Intervals.** `api._extend` moves the exponents from an answer along a line at distances that double from
  $\frac1{24}$ up to 8 units, places the end on the grid of $\frac1{24}$ by bisection between the last distance that
  met every requirement and the first that did not, and leaves an end that 8 units do not reach open (an extension
  that stopped after one unit called optax's momentum rate at a fixed number of steps free in both directions where it
  is unsettled above $B^0$, and COCOB's $\alpha$ with one instance for every parameter free above where it ends at
  $n^0$). The bisection takes the requirements to hold on a segment of the line, as they do where the program reads
  alike along it.

## 10. Limits

The calculus refuses by name every instruction it has no rule for (`records.Refused`), and such a program gets no
answer. The refusals that programs meet are
- a complex value (an FFT, $e^{i x}$, a rotation written with complex numbers: rule tests `complex-refused`,
  `fft-refused`), which the calculus does not read, where cos and sin write the same rotation,
- a Kronecker-factored layer, whose factor's gradient $\sum_l U_{il} V_{jl}$, two activations $U$ and $V$ contracted
  over the other factor's index $l$, a growing spectator axis, acts on later inputs through how the columns of $V$
  relate to theirs, which one record per vector cannot express (it needs dependences bound to value axes: rule test
  `projection-pairing`, open), and a product of two initial matrices over one axis,
- over a loop of growing length, a carry that is neither the carry plus an increment nor replaced by a new value or a
  running maximum (a post-norm or plain stack's stream, a running minimum, a select between the carry and a value that
  does not add to it or the carry's negation, and a select by a step with no Gaussian that keeps the carry where
  another case replaces it), although the same programs solve over the width, where the loop has a fixed length,
- a prefix sum of a matrix, a cumulative product of values that are not near one, or a window reduction along a growing
  axis, a growing number of convolution groups, a one-hot row contracted over a growing axis or a scatter of a fixed
  number of entries along one (a cache written one position at a time, the updates of $k$ of a growing number of experts
  at positions from the data or an argmax, a sparse vector that a record of entry scales reads as dense: rule test
  `sparse-scatter`), a matrix summed over an axis other than its two width axes (per-sample gradients taken under `vmap`
  and summed over the samples), a product of a matrix and a vector with dependences along neither of its axes, an
  eigendecomposition of a matrix that is not a sum of outer products, a rotation of a factor outside the
  preconditioner's span, a `while` loop, and a loop whose number of steps shrinks as the size grows (the training loop
  at a fixed number of samples as the batch grows: rule test `shrinking-loop`), which is read as it grows, over the
  reciprocal size,
- an initial matrix plus its own transpose (a symmetric parametrization), whose record keeps one orientation (rule test
  `matrix-plus-transpose`), a band of fixed width along a growing axis (sliding-window attention over the context, rule
  test `band-refused`, and a B-spline's knot interval $1[t_g \le x < t_{g+1}]$ over a grid of knots: rule test
  `knot-interval-refused`) whose two sides meet in one `&` or boolean product (§4), a carry of a loop over a growing
  length
  that an inner `lax.scan` or `lax.map` over a fixed axis rebuilds from its stacked outputs (rule test
  `carry-by-inner-map-refused`: `vmap` and a Python loop are read), a one-hot over a growing axis times or selecting a
  value that varies (a cross-entropy over a
  growing number of classes, a matrix's diagonal or trace: rule test `one-hot-pick`), a top-k mask over a growing axis
  (a top-k sparse autoencoder written with one: rule test `topk-mask-select`) and a select of one by positions below a
  bound of lower scale (attention to the first $k$ keys: rule test `prefix-mask-refused`), the positions of the $k$
  largest entries where $k$ grows (expert-choice routing over a growing number of tokens), a sort (rule test
  `sort-refused`), and a cumulative product over a fixed axis of values that are not near one.

The readings that are approximations are these (the first two found by measuring small programs' growth against
their readings, `docs/RESULTS.md`):
- A re-indexing along a growing axis (a roll, a reversal, a permutation, `tril` and `triu` of a matrix) keeps the record
  of what it moves, so that it pairs with the original as the same entries would: $x \cdot \mathrm{roll}(x)$ reads
  $n$ where it is $n^{1/2}$, only the fixed points pairing (a select still tells the copy from the original, §4: rule
  tests `rev-pair` and `roll-pair`, open).
- A prefix sum or a running maximum along a growing axis, summed again along that axis, is read as a sum of entries
  that share no part, $n$ for $\sum_i \sum_{j \le i} x_j$ where the shared increments make it $n^{3/2}$.
- Centering over a growing axis keeps the mean, a difference being read as a sum: $(r - \bar r)\cdot s$ for ReLU
  features $r$ and a vector $s$ with a mean reads $n$ where it is $n^{1/2}$, and so do a LayerNorm's or a group norm's
  output against such a vector (no exponent changes where the normalized stream meets weight matrices, as in a
  pre-norm transformer). Centering over any axis likewise keeps what it removes exactly, so a bias before a
  BatchNorm in training mode, which the batch mean cancels, still gets a learning rate where it changes nothing.
- The derivatives of tanh and of the logistic as autodiff writes them, $ct\,(1 - t) + ct\,(1 - t)\,t$ and $s\,(1 - s)$,
  pair with their input through terms of opposite signs that cancel exactly, which the calculus reads as the larger one,
  so $x \cdot \nabla_x \sum \tanh(x)$ reads $n$ where it is $n^{1/2}$ (written as $1 - \tanh^2$ it reads right). This
  changes an exponent only where the cotangent has a mean and meets the input in a sum. So does the derivative of a
  symmetric clamp, $\mathbf{1}(|x| < c)$, even in $x$, whose two one-sided steps each pair with $x$, so that $\sum_i
  x_i\,\partial\,\mathrm{clip}(x_i, -1, 1)/\partial x_i$ reads $n$ where it is $n^{1/2}$, and so does a symmetric clamp
  written with nested selects, `jax.nn.hard_tanh`'s $\mathrm{where}(x > 1, 1, \mathrm{where}(x < -1, -1, x))$, whose two
  one-sided means cancel exactly ($\sum_i \mathrm{hard\_tanh}(x_i)$ reads $n$ where it is $n^{1/2}$, and over depth its
  increments read a coherent sum). The derivative of $|x|$ as autodiff writes it, $\mathbf{1}(x \ge 0) - \mathbf{1}(x <
  0)$, two indicators whose means cancel exactly, likewise reads a mean, so $\sum_i \partial |x_i| / \partial x_i$ reads
  $n$ where it is $n^{1/2}$ (its product with $x$, $|x|$, and the derivatives of functions of $|x|$ paired with $x$ read
  right: rule test `abs-chain-grad`, as does $\mathrm{where}(x > 0, x, -x)$ written by hand, §4). A program that
  differentiates through $|x|$ (an L1 loss) gets a gradient with a mean it does not have.
- Cases of a select that agree at the threshold without sharing a part (a numerically stable sigmoid or softplus
  written with `where`) read a jump there: $\sum_i \sigma(x_i)\,x_i$ for $x$ of $n^{-1/2}$ reads $n^{1/2}$ where it is
  of order one.
- Parity components are kept for vectors and scalars, and a matrix's entries (an outer map, §2) carry none, so an even
  function of a matrix ($|Z|$, $Z^2$ for $Z = X W^\top$ over a batch of $n$ samples) passes no slope that follows its
  input's sign: the MLP of `scripts/form_check.py` at a batch of $n$ samples reads $z\,\mathrm{sign}(z)$, $\sqrt{z^2}$
  and $z^2$ (against $|z|^2$) with its initial readout term short by $1/2$, and a GLU's `jax.nn.glu` there, where a
  batch of 8 reads each like the library's form.
- A select of matrices joins its cases, and a matrix times its own comparison is read as the matrix, so a ReLU of a
  matrix written $\mathrm{where}(W > 0, W, 0)$ or $(W > 0) \odot W$ loses the mean that $\max(W, 0)$ keeps as an outer
  map ($|\mathrm{relu}(W)\,\mathbf 1|^2$ reads $n$ where it is $n^2$, and $\sum_{ij} \mathrm{where}(M > 0, M, 0)_{ij}$
  for $M = x y^\top / \sqrt n$ reads $n^{1/2}$ where it is $n^{3/2}$, rule test `where-relu-outer`, as do $\sum_{ij} (M
  > 0)_{ij} M_{ij}$ and ReLU's own backward pass $x \cdot \nabla_x \sum_{ij} \mathrm{relu}(M)_{ij}$), a comparison of
  a matrix times a vector broadcast along its other axis is read as the vector, the step's mean and that axis lost
  ($\sum_{ij} \mathrm{where}(W_{ij} > 0, v_i, 0)$ reads $n^{1/2}$ where it is $n$, rule test `step-matrix-broadcast`),
  and a squared
  ReLU of a matrix written $\mathrm{where}(z > 0, z^2, 0)$ takes its square's record, whose slope the even functions
  above lose: the form checker's MLP over a batch of $n$ samples written so reads its initial readout short by $1/2$ at
  µP, where $\mathrm{relu}(z)^2$ meets, and solves to an initial readout of $n^{-1/2}$ and a hidden learning rate of
  $n^{1/2}$, where $\mathrm{relu}(z)^2$ reads training that never settles, a confident answer of that spelling over two
  growing axes (a batch of 8 reads it as the library's form). Each case times its step, as a vector's select is read
  (§4), would read these outer maps right, but the product of an initial matrix with another matrix's step keeps none
  of the initial matrix's Gaussians, so a weight masked by another's sign, $\mathrm{where}(S > 0, W, 0)$, would stop
  pairing with $W$ (a supermask, solved away from µP with meets=True), and the select joins.
- The derivative of a maximum over a growing axis, which autodiff writes with $x = \max x$ over the count of its ties,
  is read dense: the equality holds at one position in $n$, which a comparison of floats does not size, so $\sum_i
  y_i\,\partial \max x / \partial x_i$ reads $n^{-1/2}$ where it is of order one (softmax and logsumexp stop the
  gradient through their maximum, and a max pool's derivative is read by its window). So does a program's own comparison
  with its maximum (`x == max(x)`): a maximum that remembered what it is the largest of would refuse every program that
  differentiates through one (a softmax written without stopping its maximum's gradient), while `top_k` with a fixed $k$
  and a sort along a growing axis are refused. A threshold the program finds by a loop of its own (a bisection for the
  $k$-th largest) is a loop's carry that no record ties to the entries it is compared with, so a top-k mask through it
  reads as dense ($n$ where it counts $k$), and the TopK autoencoder written with one presents meets=False (the
  bisection's count, compared with $k$, falls short).
- A 0/1 value is compared as any value is. A float mask against zero (`m != 0`, `jnp.where`'s test of a float mask) is a
  guard against an exact zero, decided as if the mask were never zero, so a float mask in a `where` reads as no mask:
  right for a dense mask that does not depend on the values it selects (padding, a causal mask), wrong for a sparse one
  or one made from them (`where((x > 0).astype(float), x, 0)` reads as $x$). `m == False` and $1 - m$ read dense, wrong
  where $m$ fails at a vanishing fraction (the first 4 positions written as `1 - (arange(n) >= 4)` read $n$), and
  `where(m, False, True)` reads as $m$ itself. An integer $1 - m$, and an integer sum of it, is integer bookkeeping of
  order one, so a masked mean weighted by an integer $1 - m$ reads its sum without its count (`1 - (x > 3)`: $n$ where
  it is of order one), while the mask as a comparison (`x <= 3`) or as a float $1 - m$ reads right.
- A comparison of positions with a bound of their own scale that holds at a vanishing fraction (`arange(n) >= n - 4`)
  reads dense, the bound's scale being all the calculus sees.
- Comparisons combined keep a threshold only where the combination is odd in the compared values (a `not`, signs
  concatenated), so an `xor` of two signs, $\mathrm{where}(\mathrm{xor}(x > 0, y > 0), 1, -1)$, centered for independent
  values, reads a mean, and a running maximum's first position, which is its input, reads a maximum's mean.
- A vector broadcast along a new growing axis keeps the axis it varies along, and a sum over both axes reads its $n^2$
  entries as independent ones, though along the new axis they are copies: $\sum_{ij} x_i$ over
  `broadcast_to(x[:, None], (n, n))` reads $n$ where it is $n^{3/2}$, a row sum over the copies reads $n^{1/2}$ of them
  where it is $n$, and so do $x_i + y_j$ and a `where` by a comparison broadcast over two growing axes
  ($\mathrm{where}((x > 0)_{:, \mathrm{None}}, y_{\mathrm{None}, :}, 0)$), which the same mask written as a product reads
  right (an outer product). Summing copies coherently alone is no fix, since the product of two such vectors along
  different axes keeps one of them as its axis. Reading such a vector as the outer product of it and a constant
  throughout would decide all of these. No suite program sums one over its copies (eight broadcast a vector onto two
  growing axes: positions over the context, weight normalization and standardization).
- An outer map keeps a row's mean and a column's and no mean over both indices, so a matrix whose every entry has a
  mean of one sign, $M^2$ for $M = x y^\top / \sqrt n$, sums incoherently: $\sum_{ij} |1 + M_{ij}| M_{ij}$ reads
  $n^{1/2}$ where it is $n$ (rule test `abs-outer-uncentered`, open). The same missing mean is why a function of a matrix
  with small entries that is not odd about $\phi(0)$ reads its deviation $\phi(M) - \phi(0)$ with a mean at the
  entries' scale, where the mean is its quadratic term's, of twice that scale and of one sign over both indices:
  $\sum_{ij} (e^{M_{ij}} - 1)$ reads $n$ where it is of order one for $M = x y^\top / n$, and $n^{3/2}$ where it is $n$
  for $M = x y^\top / \sqrt n$, and $\sum_{ij} \log e^{M_{ij}}$ reads $n^2$ where it is of order one (the
  logarithm's $\mathrm{log1p}$ reading of a value near one, §4, is for vectors). These read high, and the quadratic
  mean at twice the scale would read low until an outer map keeps a mean over both indices.
- Outer maps that depend along the same axes merge in a sum whatever their means, and a function or a quotient of a
  matrix merges all of its outer maps first, so a part with a mean at its own scale beside a centered part along the
  same axes reads as centered: $\sum_{ij} (e^{M} \odot M + M)_{ij}$ reads $n^{1/2}$ where it is $n$ (alone, $\sum_{ij}
  e^{M_{ij}} M_{ij}$ reads $n$), and so do $\sum_{ij} (e^{M_{ij}} + 1)^2 M_{ij}$, $\sum_{ij} M_{ij} / (e^{M_{ij}} + 1)$
  and $\sum_{ij} \max(e^{M_{ij}}, 1)\, M_{ij}$, for $M = x y^\top / \sqrt n$.
- The slope of an even function of a matrix keeps a row's mean and a column's, and loses the sign of the other factor
  that it carries: for $M = (1 + x) y^\top / \sqrt n$, whose slope $\mathrm{sign}(M_{ij})$ is $\mathrm{sign}(1 +
  x_i)\,\mathrm{sign}(y_j)$, $x \cdot \nabla_x \sum_{ij} |M_{ij}|$ reads $n^{1/2}$ where it is $n^{3/2}$ and $y \cdot
  \nabla_y \sum_{ij} |M_{ij}|$ reads $n$ where it is $n^{3/2}$.
- A vector placed beside a matrix as a fixed number of columns or rows (a concatenation, a padding, a slice updated:
  an attention sink's logit beside the scores, a column beside an activation) is spread over that axis, where its
  entries keep their scale for the instructions that compare them, so a sum over the axis counts it once per column,
  an overestimate where it leads the sum ($\sum [\tanh(x y^\top), z]$ reads $n^{3/2}$ where it is $n$: rule test
  `column-beside-matrix`, open), and a power or a ReLU of the spread matrix is refused or read at the spread entries'
  count. Carrying it as the indicator of its own entries counts a sum right and reads every entry at the matrix's rms,
  which moved an attention sink's initialization to $T^{1/2}$, so the spread reading stands.
- A stack of as many rows as a fused weight has equal blocks, beside that weight, is taken for the weight's blocks (the
  backward pass of BLOOM's layout gathers its q, k and v pieces that way), and where it meets the weight in a product
  the weight is joined from its blocks, which is refused as two initial matrices.
- At a fixed number of steps, a carry's decay is read from the new carry as a linear function of the carry through
  sums, products, quotients, layouts, selects, conds and scatters, and from its parts where no factor holds it (section
  6). A decay that passes through another function of the carry (a clipped momentum) or a select whose cases hold the
  carry differently (kept in some entries and doubled in others, or kept in one case and negated in another,
  $\mathrm{cond}(p, g - (1 - r)\,t, t)$) gives no decay requirement, so its rate comes back free with its range. Parts
  that cancel exactly, $t + rt - rt$ or $(1 - r)\,t/(1 - r)$, still read the rate $r$: optax's schedule-free with
  $b_1 = 1 - r$ recovers its average as $(y - (1 - b_1)\,z)/b_1$ and rebuilds $y$ as $b_1 x + (1 - b_1)\,z$, so that
  at a fixed number of steps $y$ reads the rate $r$, which holds $r$ at order one there. A state packed from pieces that
  decay at two rates ($[m; v]$ with $m$ at $r$ and $v$ at $s$) reads one of them, the other's rate coming back free, and
  one whose pieces update each other through a split ($[w; m]$ with $w \leftarrow w - \eta m$) reads a decay at $\eta$
  that no piece has. A scatter that replaces every entry of a decayed carry, $((1 - r)\,t)$`.at[:].set`$(g + t)$, keeps
  the operand's decay, which no entry holds any longer, and pins a rate that changes nothing. A factor that is a
  hyperparameter, multiplied in and divided back out ($g + ((1 - r)\,t\,a)/a$ for a hyperparameter $a$, the same
  carry as $g + (1 - r)\,t$), loses the carry's coefficient where the two exponents tie (`Interp._times` keeps a
  literal's value and only a hyperparameter's exponent), and so does a sum of halves decaying at two rates,
  $\frac12 (1 - r)\,t + \frac12 (1 - s)\,t$: they read no decay and $r$ comes back free.
- A decay coupled into Adam's update, an L2 penalty in the loss or optax's `add_decayed_weights` before `adam`, passes
  Adam's normalization as $\lambda w$, whose initial value and learned change are two terms there, compared with the
  gradient as every term of a nonlinear instruction's input is. Under µP a hidden matrix's learned change is
  $n^{-1/2}$ below its initial value entry by entry, so no exponents keep both $\lambda w_0$ and $\lambda\,\Delta w$
  at the gradient's scale while the hidden layer learns, and the principle's order lets the network at
  initialization give way (the hidden initialization at $n^{-1}$ and $\lambda$ at $n^0$). Training prefers the other
  compromise: with each layer's $\lambda$ at its gradient's scale (µP, the decay of the learned change vanishing),
  a tanh MLP's hidden features move alike from width 64 to 1024, where under the order's answer their movement falls
  from 0.33 to 0.14. Decoupled weight decay (`optax.adamw`) acts after the normalization
  and meets.
- A coefficient that enters a value linearly reads only where its terms reach a nonlinear instruction: label smoothing's
  $(1 - \alpha)\,y + \alpha / K$ over $K$ classes bounds $\alpha$ only through Adam's $\epsilon$ against the
  gradient, so $\alpha$ at $K^1$ with every $\epsilon$ raised alike meets every requirement while $1 - \alpha$ turns
  negative (trained at $K = 1024$, it reached chance accuracy). An exponent bounds an order, not a
  sign. The smoothed target also carries a one-hot over the growing class axis that a coefficient scales, which the
  refusal of a one-hot times a value that varies (§4, `Interp._sparse`) does not see, so cross-entropy over a growing
  number of classes is read when its target is smoothed and refused when it is not.
- A penalty whose coefficient is learned ($\mathrm{softplus}(s) \sum V^2$, with $s$ a parameter) is refused: its
  gradient $2\,\mathrm{softplus}(s)\,V$ is $V$'s initial matrix times a scalar made of a parameter, which `two_terms`
  puts in $V$'s learned change, and the penalty's square of $V$ then multiplies matrix parts (an elementwise function
  of a matrix). `sum(V * V)` is read.
- An inner loop of fixed length (a recurrent network's scan over its sequence) is read step by step, and its records'
  terms multiply over the steps, so its first reading costs about 16 times as much for each doubling of its length (an
  LSTM over its hidden size: 30 s at 4 steps, 8 minutes at 8, and an answer traced at 4 steps, µP, that training
  confirmed at 16).
- A mask drawn inside the program, $u < p$ for a uniform draw $u$ (`jax.random.bernoulli`, dropout), is read as a
  step of order-one density whatever $p$ is: $\sum_i \mathbb 1[u_i < p]$ reads $n$ where $p \sim 1/n$ makes it of
  order one. The comparison holds $p$ at the draw's scale, $n^0$, so no answer moves it there, and the draw's noise
  is read as data, no term of its own (FORMULATION.md, item 3): AutoP does not judge a dropout rate (a
  sweep puts the best keep probability before a µP readout near $n^{-0.8}$).
- A random key a loop carries and splits each step holds no scale and is replaced each step (rule test `key-carry`): a key array, or unsigned bits the loop reads
  only by wrapping them as a key or hashing them, through layouts and placements, calls, branches and loops, and where
  they hand it back unchanged (a legacy key split inside a cond or in an inner scan over micro-batches, a jitted helper
  returning a split of the key beside a counter: rule tests `key-cond`, `key-inner`, `key-jit-counter`). A uint32 counter, which arithmetic reads, is a counter, also where a cond resets it (rule tests
  `uint-counter`, `uint-counter-reset`), and a key read as data or a hash state
  updated by arithmetic (a linear congruential generator) is refused as a carry that each step replaces.
- Two tables of powers entry by entry, or a table beside a function of it that is not entry by entry (a prefix sum),
  lose the pairing of their entries, each read at its largest member: $f g$ with $f = b^{-E}$ and $g = b^{E}$, whose
  entries are all 1, reads $n^{3/4}$, and $1 / (g \cdot \mathrm{cumsum}(g))$, whose first entry is 1, reads $n^{-3/4}$
 .
- A quotient by a select of a flag table or of a data mask, or by a concatenation, reads by its larger case, where the
  smaller case's entries carry the larger quotient: $x / \mathrm{where}(t, |x|, 1)$ with $t$ a fixed table half true
  reads $n^0$ where it is $n^{1/2}$. Reading each case's quotient instead breaks
  JAX's safe division, whose guard case the program discards (above, §4).
- A mean under a mask passed in the data, $\sum_i m_i \ell_i / \sum_i m_i$, loses the gradient's batch noise: data
  carry a part centered in the samples (§1), so the mask's sum reads as a fluctuation $B^{1/2}$, which leads in the
  limit of a vanishing batch that the symbol $b$ reads, where at any batch of a few samples the sum is close to its
  mean. batch-ce-adam written so presents Adam's $\epsilon$ at $b^0$, where the plain mean presents $b^{1/2}$, and the
  SDE answer misses `term:div:grad:0` by $-1/2$ (the masked program). A mask the program fixes,
  passed as a numpy array or closed over, sums to $B$ (§3), and so does a division by the batch size, but a mask of
  more than $2^{16}$ entries, whose values the interpreter does not keep, and a mask times a hyperparameter, which the
  program does not fix, are read as data are, and a select by a sparse mask the program fixes (`where(m, x, 0)` with
  m a one-hot) reads the selected entries as dense. A count of a class's samples (a scatter-add of ones at data positions)
  keeps its fluctuation, and so does a sum of such counts over every class, though that total is $B$ exactly
  ($B^{1/2}$ read).
- A sum along an axis that shrinks as the size grows is read where the axis is short, its fluctuation leading its mean
  part (§3). Over the batch size that is the regime of the SDE rules, where the gradient's noise leads a small batch.
  Over the number of heads at a fixed width the head dimension shrinks, and that regime needs a head shorter than one
  entry: the learned query against its key along the head, $\sum_i \Delta q_i\, k_i$, is coherent at any head a program
  writes ($d_h$ times the covariance), and the calculus reads it at $d_h^{1/2}$ times its fluctuation, so the query and
  key learning rates read $H^0$ where training wants about $H^{1/2}$ (a sweep on an induction task, $H$
  from 2 to 16 at $d = 64$). The head dimension as the size reads the same contraction coherent (µP's $1/d_h$).
- A normalization of a value made of parameters alone, read by another parameter ($(c/\|c\|) \cdot w$ with no data
  between them), depends on its spelling. Such a value is no site and its terms are regrouped as a parameter's
  (section 5), and where its initial value and its learned change tie, a power's leading part joins them in one part
  that the regrouping counts as the learned change. $c\,\mathrm{rsqrt}(\overline{c^2})$ and Flax's LayerNorm meet,
  with different answers, while $c/\sqrt{\overline{c^2}}$ and $c/\|c\|$ miss a requirement, the initial readout read
  as a learned change that must reach the output. Normalizations of activations read alike in every spelling.
- The data are one sample source with a mean at full scale (`program.interpret`), as raw features are, so inputs
  centered by construction (standardized features, synthetic Gaussian draws) are read with a mean they lack: an
  average of $T$ centered rows over a scan reads $T^0$ where it is $T^{-1/2}$ (a moving
  average of i.i.d. inputs).
- A moving average of logarithms inside the training loop holds a weighted sum of their $\log n$ that one step of the
  steady state does not give, so an exponential of it reads off the grid of exponents and with the steady state's cap
  (Adam whose second moment averages $\log g^2$, restored by $e^{v/2}$).
- An identity over two growing axes (`jnp.eye(n)`) is an indicator holding at one position in $n$ along its rows, so a
  constant times it stays a constant (a preconditioner's $\epsilon I$), but its sum over both axes reads $n^{3/2}$ where
  it is $n$.
- A sparse code reads as dense: a ReLU whose pre-activation an L1 penalty and a learned bias hold below zero at all but
  a fixed number of the n latents (density n^-1 in training) is read as a step of order-one density at every latent,
  so an answer keeps the active fraction where training keeps the active count. A sparse
  autoencoder over its dictionary size solved to an encoder at n^-1 with meets=True, and at that answer the latents
  active per input grew from 47 to about 280 at n = 1024, where the program as written held them (the ninth and tenth
  tests found the same).
- A basis localized on a grid that grows with the size reads as dense where it is not refused. A B-spline's indicator of
  a knot interval, $1[t_g \le x < t_{g+1}]$ for a datum $x$ against knots $t_g$ spaced $1/G$, holds at one $g$ in $G$,
  and was read as holding at every $g$, so a cubic basis read $G^3$ where $\sum_g B_g = 1$ (an
  efficient-kan network over its grid size solved to a learning rate of $G^{-4}$ with meets=True, where training
  wants about $G^{-1.2}$): the intersection of its two comparisons is now refused, as a band. A radial basis whose width
  follows the spacing, $\exp(-((x - c_g)G)^2)$, has its exponential's input read at $G^2$, a miss no hyperparameter
  moves until the width is one (the conflict the result then names). An open rule test, `hat-basis`, pins the linear
  case: hats $\mathrm{relu}(1 - |xG - g|)$ at $G$ knots, read at $G^2$ where they sum to one.
- A constant computed when the program is traced has the growth its values show between the two sizes, so a table drawn
  at random there (a graph's adjacency) reads one draw's fluctuation as growth unless the base size lets its statistics
  settle, a limit of tracing at two sizes that passing the table in the data avoids.
- A literal of $\pm\infty$ is a sentinel taken in its limit, as $10^9$ is ($\sum_i \min(x_i, \infty)$ reads
  $n^{1/2}$), but a literal of $1000$ is a constant of order one, so $\min(x, 1000)$ of an $x$ of order one reads as a
  bound that the value reaches, with a mean ($n$ summed, where at any size short of $e^{10^6}$ it is $n^{1/2}$). A select
  of one value $u$ whose cases share a constant ($\mathrm{where}(u > 0, 1 + u, 1 - u)$) passes $u$'s parts through
  as a sum's, where $1 + |u|$ written with abs is one instruction of $u$ beside the constant: both reach the same
  verdict, with other terms named. An ELU written $\mathrm{where}(z > 0, z, e^z - 1)$, a sigmoid written $(1 +
  \tanh(z/2))/2$, a tanh written $2\sigma(2z) - 1$ and a variance written $\overline{z^2} - \bar z^2$ read as the
  library's forms do (§4, §5), and a GLU written $a / (1 + e^{-b})$ reads as $a\,\sigma(b)$, `jax.nn.glu`'s form,
  including its miss at a batch of $n$ samples (the item above on even functions of a matrix).
- A maximum over many draws is read at their typical scale, which holds for the Gaussian sources the calculus assumes
  and fails for heavy tails, as Adamax's maximum over its window shows over the batch size (RESULTS.md).
- The calculus cancels only a value against its own negation and the ones of values near one, so the exact
  cancellation of a coefficient against its inverse is outside it (optax's schedule-free AdamW over the batch size),
  as is the difference of two masks' means ($\sum_i \mathbf 1(x_i > 0) - \mathbf 1(y_i > 0)$ reads $n$ where it is
  $n^{1/2}$), and so are identities between functions, $e^{u} e^{-u} = 1$ and $\sigma(u)\sigma(-u) = \sigma'(u)$ (even)
  ($\sum_i e^{x_i} e^{-x_i} x_i$ reads $n$ where it is $n^{1/2}$, as its analog over a matrix does, and so does the
  sigmoid's derivative as autodiff writes it, $s (1 - s)$, whose odd parts cancel: $x \cdot \nabla_x \sum_{ij}
  \sigma(x_i y_j / \sqrt n)$ reads $n$ where it is $n^{1/2}$), while $e^{\log u}$ is $u$'s scale again (R.logn), and so
  is a finite difference of one function at two nearby points, the estimate of zeroth-order
  optimizers (MeZO's $(L(\theta + \sigma z) - L(\theta - \sigma z)) / 2\sigma$ reads at the loss's scale over
  $\sigma$), the two evaluations being two values. A fixed point that a recurrence reaches through the sign of a
  difference with no decay is not seen either (Yogi's second moment, RESULTS.md). A copy (§2) cancels nothing, so
  the same array made twice by different instructions, or a copied sum less a copy of one of its summands
  ($(a + b)^\top - a^\top$), reads the larger of what it holds, an overestimate. A sum over a growing loop's slots
  of consecutive differences, $\sum_t (x_t - x_{t-1}) \cdot y$, which telescopes to $(x_L - x_0) \cdot y$, reads as
  $L^{1/2}$ of them where it is of order one. Nor does the difference of two carries that follow each other cancel:
  coupled by $q\,(c_1 - c_0)$ and $q\,(c_0 - c_1)$, each reads the fast decay $q$ while the pair's mean keeps the slow
  one, and $c_0 \leftarrow (1 - r)\,c_0 + x + q\,(c_1 - c_0)$, $c_1 \leftarrow (1 - r)\,c_1 + a\,c_0 + q\,(c_0 - c_1)$
  with $r, a \propto S^{-1}$ and $q \propto S^{-1/2}$ reads $S^{3/2}$ where it is $S$.
- Over a loop of growing length, entries written into the carry that replace others (a cache written row by row
  along the loop, a ring buffer $c \leftarrow \mathrm{roll}(c, -1)\mathrm{.at}[-1]\mathrm{.set}(x_t)$ as Mamba's
  convolution state keeps it, a reset by a branch) are refused, although a cache's |c|^2 grows as L and a ring
  buffer's 8 entries are of order one, since which iterations each entry holds decides them, and a rotation of a
  carry that slicing splits into blocks (`where(l < L/2, roll(c, 1), c)`) moves entries between blocks and is refused
  too, as is a value that repeats some of the carry's entries and drops others, even where its growth would read
  right (`concatenate([c[:8] + x, c[:8]])`).
- A select by a table of flags between a value and its negation, paired with that value, reads the larger case's
  moment ($\sum_i \mathrm{where}(f_i, v_i, -v_i)\, v_i$ reads $n$ where a balanced table makes it $n^{1/2}$), as two
  masks' means do, and a stacked input's rows share its Gaussian source, so that products of two steps' rows read
  coherent ($\sum_t x_t \cdot x_{t-1}$ over independent rows reads $n$ where it is $n^{1/2}$).
- Each cap keeps the largest of what it bounds and reads the rest through dependences (three factors, four summands,
  two nested sums in a moment, eight outer terms, 24 odd parity components, `records.PAR_KEEP`), and a term merged
  past `DMAX_PARTS` all of whose directions a larger part also carries keeps no lower level, so it is not seen at a
  site. Where more odd components than the cap tie at one size, the cut keeps the fewest Gaussians first and then the
  first formed, and can drop the one a later value pairs with: an even function of a value with $K$ components of one
  size forms $K$ singletons (its mean times each component) and $K(K-1)/2$ pairs, more than the cap from $K = 7$ on,
  so $\sum_i u_i^2 y_{9,i} y_{10,i}$ for $u = 1 + z + y_0 + \dots + y_{10}$, a pair formed late, reads its coherent
  term $n^{1/2}$ short (rule test `crowded-late-pair`, open), while the pair formed first, $\{z, y_0\}$, is kept
  (`crowded-pair`).
- A sum of two different initial matrices keeps the one of larger scale (`records.joined`), so a later use of the
  smaller one does not pair with it, and at one scale, where the one kept would follow the operands' order, the sum is
  refused (rule test `two-matrices-tie`). A product of two matrices over one axis carries outer terms only: where outer
  maps meet an initial matrix and no outer term is left, as in $\mathrm{sign}(uv^\top)\,W$ or a merged low-rank update
  $BA$ whose $B$ learned under Adam, the product is refused (rule test `outer-map-matmat`), and two outer maps against
  each other are read as zero, as are outer maps beside kept outer terms. In Newton-Schulz's $XX^\top X$ on a sign-like
  update (AdaMuon, optax's Muon) that is the width limit's reading, the cubic terms falling $n^{-1}$ below the linear
  one at a fixed number of iterations, though a product of two outer maps is not zero in general.
- A scalar that jax.random draws from a distribution symmetric about zero is read as a constant of order one
  (`Interp.draw`), with a mean, where a vector drawn so is centered, outside a loop over a growing length (where each
  step's scalar draw is its own and centered, §7).
- In a loop over a growing length a draw whose key changes from step to step is each slot's own by its instruction, so
  two instructions that draw from one such key (a jitted helper and a direct call) read as two draws, $T^{1/2}$ where
  their product sums to $T$ (measured 0.95). Keys are numbered by the instructions that compute them, so equal keys
  computed in different ways draw different arrays in the reading where they draw one: `key(0)` beside `PRNGKey(0)`,
  a key rebuilt from its data, a closed-over key beside one made inside the function, a row of a vmapped draw beside a
  draw from that row's key (each product $n^{1/2}$ where it is $n$). A draw made after a loop from the key of one of
  its steps reads as that loop's draw (a product with another step's draw $n$ where it is $n^{1/2}$). A weight
  perturbed by noise drawn afresh at its own scale,
  $W + \sigma\varepsilon$, ties two initial matrices, which is refused, so the search answers beside the tie, off the
  quarter grid (an MLP whose hidden matrix is perturbed so at each SGD step answers its initialization at $n^{-0.514}$).
- Random features drawn afresh at each training step and drawn again at the end (a layer that does not learn, $D_t$
  from `fold_in(key, t)`, the final loss at $D_0$): the readout's learned change meets each later step's new features
  incoherently, $n^{-1/2}$ short under µP at every step's loss after the first, and the final features at its scale,
  so no exponents meet every requirement. AutoP says so, and its compromise, at which the target falls short where
  under µP a learned term does (the target counts with the learned terms in the principle's order), is one training
  does not prefer: the output grows as $n^{0.46}$ there and stays flat under µP.
- Noise drawn in the program at each step and added after both hidden layers of a student distilled from a teacher
  (a noisy student, $(1 - \alpha)$ CE $+ \alpha\tau^2$ KL): its products with learned
  changes are no terms (§7), but at µP with the noise at $n^0$ two terms of one objective's gradient at the student's
  softmax still fall short by $n^{-1/2}$, so no exponents meet, where the same noise passed in the data meets µP, whose
  learning rates training confirms.
- A sum over a growing axis drops the product of a learned change and a fresh draw whatever the draw does along that
  axis: noise constant along it (a row's $\xi_i$ scaling a weight's row, contracted along the row) factors out of the
  sum and meets the change coherently, a part the rule drops in the contraction and keeps in the same sum written as a
  reduction (the answers agree). Where every part of a sum is dropped (a zero-started readout of fresh noise), its
  terms come back as one part of no origin, held to the loss as data is. A literal epsilon times a draw (jitter,
  $s + 10^{-6}\xi$) is no safeguard: a draw is data, read at order one for one scalar as along the width, where at
  practical sizes the epsilon leaves it negligible.
- A drawn array that a loop scans over is one draw at every step, its fixed axes sharing its Gaussian, so noise drawn
  for every step at once and scanned over reads as the same noise at every step: the change meets it as data, a term
  more than training has (its answer at µP unchanged). And training written as a Python loop
  of jitted steps is read as written, step by step, with no steady state, each step's update staying the gradient's
  terms, which the rule cannot tell from the gradient being computed, so the next step's change meets that step's noise
  as data: an MLP with noise and a traced dropout rate so written answers with the noise at
  $n^{1/2}$ and meets nothing, where the same program as a lax.scan solves to µP (GUIDE.md).
- A uniform whose sampler partial evaluation splits under jax.grad (noise in a scanned stack of layers) is read as
  centered only where its bounds are values the program fixes: with a bound that is a hyperparameter or a datum, the
  width the split hands the sampler, $2b$, is no negation of the lower bound, and the draw keeps the mean of order one
  that random bits read as floats have, and so does one whose lower bound is the upper one times $-1$ ($-1.0\,b$), $b - 2b$,
  or a negation taken before one side's broadcast, which no negation links, where $-b$ and $0 - b$ read
  as symmetric. And the notice that the size is the number of training steps comes only where
  jax.grad marks the gradient: a loop over $T$ steps that takes it with jax.vjp, or with a jax.grad made before the
  trace, gets none, though it trains.
- A select whose predicate compares the step with a hyperparameter (a warmup length written as a fraction of the
  steps, $w = hT$) is read in both its cases (§4), so a warmup ramp $(t + 1)/w$ taken where $t < w$ reads at $T/w$
  over the training loop (a literal length is decided step by step and reads bounded), and with a warmup fraction
  below $T^0$ training reads as diverging: on a
  horizon program written so no start of the search settles, the corner of
  small initializations and updates among them, where the same program with its ramp written
  $\min(1, (t + 1)/w)$ solves.
- A vector along a loop's own growing length that every step adds whole, $m \leftarrow m + v$ with $v$ of $T$ entries,
  reads its sum over the entries at $T$ where it is $T^{3/2}$ (measured 1.56 over $T = 16$ to $256$), whether $v$ is a
  parameter or one draw from one key.
- A matrix's learned change that is a function of an outer product (Adam's $\mathrm{sign}(\delta x^\top)$, an outer
  map, §3) carries no parity components, so its product with a vector reads as centered: the coherent term by which
  Adam's step of a hidden layer meets the readout's initial weights through an even activation is missed, and an MLP
  with $z^2$ trained by Adam solves to a readout of $n^{-1/2}$ (meeting every requirement as read) where $|z|^2$, the
  same function, solves to µP. Under SGD the step is an outer product, which carries them, and $z^2$ solves to µP.
- A Z-hat's parity component is keyed by its matrix and its input, so one matrix applied to two inputs that overlap
  ($W x$ and $W (x + y/2)$, $W \tanh(x)$, $W (2x)$) gives two components, where `zcov` correlates the two Z-hats by
  their inputs' overlap: the coherent term that pairs them through an even function is missed where no moment sees
  it ($\sum_i v_i ((W - g x^\top) x_2)_i^2$ after a gradient step reads $n^{-1/2}$ where it is of order one).
- A sum over a fixed axis keeps no parity components, since a stack of different values along that axis (a
  concatenation, unfuse's column blocks) would pair blocks that no entry holds together ($\sum_i (a_i c_i + b_i d_i)
  a_i d_i$ is centered): one SGD step on a gain over a batch, whose gradient is such a sum, reads its coherent term
  $n^{1/2}$ short where the gain's slope has no mean (rule test `gain-batch-coherent`, open). Where a loop's length
  grows the sum reads as even: a draw summed over its fixed axis against a datum reads $S$ where it is $S^{1/2}$, and
  a context table read as `P.sum(-1)` and per-example gradients averaged over a fixed batch lose the coherent term
  their changes hold with the same noise at every step (rule tests `draw-fixed-sum-beside-scan`,
  `ctx-noise-same-fixed-sum`, `per-example-noise-same`, open). Keeping the input's components would fix all four and
  read the stack above as $n$.
- A bound whose value the calculus does not know (a hyperparameter, a computed scalar, an array of one value) is taken
  positive unless it is written as the negation of a value that cannot be negative ($-c$ of a hyperparameter, and
  $-(-(-c))$: rule tests `hp-negfloor`, `negneg-bound`, `negmin-bound`, `negneg-odd`), so the negation of a value
  whose sign the record does not keep reads as positive whatever it is: $\max(x, -\log p)$ for $p > 1$,
  $-(c - 2)$ for $c > 2$ and $-(1 - r)$ for $r < 1$ read as their bound where they are $x$ (and the same with $p < 1$,
  $c < 2$, $r > 1$ read right). A value with a mean at its scale is taken positive as well (§4), so a large
  value of the other sign reads as positive ($\max(-\sqrt n (1 + w^2), 1)$ at its own scale where it is the bound's,
  $\min(-\sqrt n (1 + w^2), -1)$ at the bound's where it is its own). A cap that a value taken positive passes is read
  as the cap in every entry, while a ReLU's output, zero in half of its entries, passes it only on its step: no field of
  a record tells a value positive in every entry from one that is zero in a fraction of them, so $\sum_i w_i
  \min(\mathrm{relu}(\sqrt n w_i), 1)$ reads $n^{1/2}$ where it is $n$ and $\sum \mathrm{hard\_swish}(\sqrt n w)$
  reads $n$ where it is $n^{3/2}$ (rule tests `relu-cap-pair`, `hard-swish`, open), where values are far past the cap
  (off an answer, or a hard gate). The cap's output there keeps none of the bound's exact facts, so where a value
  bounded away from zero passes it in every entry nothing cancels against it: $\sum_i v_i (1 - \min(\sqrt n (1 +
  w_i^2), 1))$, exactly zero, reads $n^{1/2}$, and a saturated hard gate $z = \mathrm{clip}(\sqrt n (1 + w^2), 0, 1)$
  in $\sum (z v + (1 - z) u) u$ reads $n$ where it is $n^{1/2}$.
- Over the number of training steps the calculus reads every step's gradient at its scale at initialization, as it
  does over every other size, so $T$ steps of SGD add up to $T$ times one step's change and a learning rate comes out
  as $1/T$, while training that converges, whose gradients shrink as the loss falls, can take a larger one (a small
  regressor's online SGD measured its best rate as $T^{-0.24}$). The same holds inside a loop over a growing length: a
  weight that a curvature of order one holds near a minimum but that a normalized or momentum step updates (Adan,
  AdEMAMix, Adam or Nesterov on $g = w/2 - x$) reads as the sum of its steps over the loop, $S^1$ where it measures
  $S^0$ (random optimizer loops), since the step is read at its own scale and not at the
  pull back toward the minimum. A recurrence over a context that grows by adding content reads alike: its decay's rate
  comes out as $L^{-1}$, its memory a fixed fraction of the context, where an RG-LRU character language model (two
  blocks, logits at every position) trains best with its rate as written, the best rate the same at $L = 32$, 128 and
  512 and AutoP's rule worse at every length above 32. The loop rule reads a growing loop as finer steps over fixed
  content, the regime of the SDE rules over the batch size, and not as more content.
- A pair of carries that feed each other with a gain of one beside a weight read as the sum of its steps (above) keeps
  that weight's level, $S^{1/2}$ where the pair measures $S^0$ (the latch programs whose learning rate is $S^{-1/2}$).
- Where the least fixed point's run meets its bound on its last pass, the first fixed point stands, so a carry that
  rises as a latched one falls keeps the latched reading: $f \leftarrow f + x / (S (1 + |d_1|))$ beside a pair $d_1, d_2$
  fed by a carry that halves its way down reads $S^{-1/2}$ where it measures $S^{-0.09}$, and the pair's own reading
  then depends on whether $f$ is used ($S^{1/2}$ with it, $S^{1/4}$ without, measured $S^{0.24}$ and $S^{0.31}$).
- A carry started at a parameter its loop forgets settles at its increments' level, and what the start adds before it
  is forgotten, $e_0$ over the $\min(1/r, L)$ steps that remember it, is not read: where the increments summed over
  the loop fall below it the reading is low. $e \leftarrow (1 - L^{-1/2})\,e + L^{-2} x$ from a parameter, read at
  every step, reads $L^{-1/2}$ where it measures $L^{0.59}$, and the same at $r = 1/2$ reads $L^{-1}$ where it
  measures $L^0$ (start cases with a small drive, which read $L^1$ while a forgotten start
  was held), while a carry with no increment at all keeps its start ($L^1$ where it measures $L^0$).
- A recurrence written in parallel form, $h_t = \sum_{s \le t} \exp(\sum_{s < u \le t} \log a_u)\, b_s x_s$ through a
  cumulative sum, compounds its decays without recording them, so an exponential of the same decay taken elsewhere
  (the RG-LRU's gain $\sqrt{1 - a^2}$) keeps its site, short by 1 where the scan form has none (the
  parallel form of `decay-twin`, and a cumulative product beside its scan form).
- A geometric growth written as two products of the decay, $a\,h + a\,(h/2)$ with $a = e^{-1/L}$, or with the half
  inside the decay's product, $a\,(a\,h + (a\,h)/2)$ or $a\,(a\,h + k\,(a\,h))$ for a $k$ of order one, reads as a
  decay with an input, $L^{-1}$ where it grows as $1.5^L$, since only a product with the carry itself as an operand is
  checked for a positive multiple: the same recurrence written $a\,(h + h/2)$ or $1.5\,a\,h$ is refused (open rule
  test `decay-growing-refused`). So does
  $a\,(h + y)$ where $y$ reads the carry deeper than three instructions or through a matrix product,
  $e^{-1/L}(h + h W) + x/L$ (bug: $L^{-1}$ where it grows geometrically).
- A band whose two sides do not meet in one `&` of comparisons reads as dense, $S^1$ where it is $S^{1/2}$ and
  $G^{-1/2}$ where a knot interval is $G^{-1}$: a product of float indicators (flax's `combine_masks` of its default
  float masks), nested `where`s, a difference of two steps, a side passed through a select, positions passed as data,
  or two sides in separate `&`s with another mask between them ($(j \le i) \wedge (\mathrm{len}_i > j) \wedge
  (i - j < w)$, a dropout mask in the middle). The band test also refuses masks that are no band: two comparisons of
  positions on different values from one side ($(j \le i) \wedge (i \ge 4)$, flax's causal and padding masks as
  booleans), a dense mask through a transpose ($(j \le i)^T \wedge (j > i - 4)$, counted from either side), a box
  between bounds that step (`linspace` tables, `box-graded`), and a document
  mask with $j$ on the left of both comparisons, $(j \le i) \wedge (j \ge s_i)$, which $(j \le i) \wedge (s_i \le j)$
  reads at $S^1$ (a comparison of two varying values compares its left operand).
- The data share one sample source, so an exponential of a loop's step decay taken again is matched by its terms and
  the Gaussians it depends on, which cannot tell one datum from another: beside a decay that depends on the data,
  $e^{-r\lambda x_t}$ (Mamba's selective decay), a gate $e^{-r\lambda z}$ of other data loses its site, where with no
  loop it is short by $S^{-1}$ (open rule test `decay-data-gate-selective`).
- An initialization whose scale grows as no power of the size is read at the nearest quarter power of its growth
  between the two traced sizes: S4D-real's $\log(1..N)$ grows as $N^{0.38}$ between 16 and 32 and as $N^{0.31}$
  between 32 and 64, read as $N^{1/2}$ and $N^{1/4}$, where its scale is $\log N$. Check such a leaf's part of the
  answer by a sweep.
- A power by a literal exponent that shrinks with the size keeps the record of a power at the base size's exponent,
  while its deviation from one is read right (`Terms.ones`): $\sum_i v_i (1 + n w_i^2)^{1/\sqrt n}$ reads $n^{0.68}$
  where it measures $n^{0.41}$. An initial matrix's entries are an outer map with no dependences (`Products.as_om`), so
  an elementwise function of the matrix meets the matrix as a fresh sum: $\sum W \odot \tanh(W)$ reads $n^0$ where it
  is $n$ (rule test `matrix-own-function`), as do $\sum W \odot \mathrm{sign}(W)$, $W \cdot \mathrm{relu}(W)$ and a power
  of a matrix near one by a count that grows, $\sum W \odot (1 + W/n)^n$, which reads $n^{1/2}$ where it measures $n$.
  In a sum of squares $|W + f(W)|^2$ the cross term never leads, and no training program in the suite or the probes
  meets it. A select or a branch is a record of its own (`records.either`), and no instruction distributes over its
  cases, so a stored copy of a trained weight that a select keeps, $x_0 = \mathrm{where}(p, w, x_0)$, or that a branch
  on a fixed-length loop's step count keeps (Mechanic's $x_0 = \mathrm{cond}(t = 0, w, x_0)$), meets $w$ as a fresh
  value: $|x_0 - w|^2$, a change of $w$ in fact, reads $|w|^2$ (rule tests `stored-copy-where`,
  `stored-copy-first-step`). A copy kept without either cancels as a sum's summand does. Mechanic's $h = \langle u,
  (x_0 - w)/s \rangle$ then pairs the weight with itself at two scales, though its answer meets with the pairing
  dropped. A copy of a parameter's initial values that the program closes over as a numpy array (an anchor for L2-SP)
  is a random constant of its own, another source than the parameter it copies: $\sum W \odot W_0$ reads $n^0$ where
  it is $n$, so such an anchor is better kept in the program's state, where it is the parameter's
  value. A literal or integer exponent that grows with the size is read to the nearest
  quarter, so $(1 - w/n)^{n + 8}$ grows as $n^{3/4}$ between 32 and 64 and its decay reads a quarter short. An array
  of one exponent the program fixes, $(1 + x/c)^{\mathrm{array}([3.0])}$, is no literal: a value near one raised to it
  reads as a compounding whose rate times its count is a requirement, short by $n^{-1}$ for $c$ at $n$, where the
  literal 3.0 is a cube that asks nothing of $x/c$. Only a literal, or arithmetic of literals, is a literal exponent:
  a loop's counter holds its first value in the calculus (optax's step count in Adam's bias correction $1 -
  \beta^t$), and an array of the values a program fixes would take it for one.
- The index maps that tell a loop's carry entries stop at sizes: a fold of the values a program fixes past $2^{16}$ of
  them (`Interp.fold`), and a placement past $2^{24}$ entries of an operand or 127 operands (`records.PLACED`). Past
  them no map is kept, and a loop that needs one is refused (`UNTRACED`).
- A record's $\log n$ is the range of its coefficient over the entries, so a sum over a fixed axis of logarithms that
  differ by position reads the range's end $k$ times: right where a random mask picks the logarithms (some row takes
  every one), and too large by the rest where the program fixes which positions hold one (a concatenation
  $[\log(n a), y, z, u]$ summed over its 4 columns reads $n^4$ in each row where it is $n$). And a maximum or an
  absolute value of a logarithm is read at order one, as the logarithm is: $\mathrm{softplus}(\log(u / n))$, which is
  $u / n$, reads as order one. A sum of two selects of a logarithm by complementary masks adds the ranges' ends though
  no entry holds both ($e^{\mathrm{where}(x > 0, L, 0) + \mathrm{where}(x > 0, 0, L)}$ reads $n^2$ where it is $n$),
  a mean over the growing axis keeps no $\log n$ (the geometric mean $e^{\overline{\log(n(1 + y^2))}}$ reads $n^0$
  where it is $n$), nor does a logarithm times a mask of floats, and a literal that is $c \log n$ plus a constant
  ($\log 2n$, $\log n + 1$) snaps to a quarter power as other literals do: tracing at two sizes cannot tell
  $c \log n + d$ from a power, and at a base size of 2, where $\log_2 n$ and $n / 2$ agree, $\tfrac12 \log n$ reads $n$.
