"""Trace a program at two sizes and zip the jaxprs (trace_pair).

The two traces must have identical structure. Every axis of every variable gets an exponent
log(size_scaled / size_base) / log(ratio), and so does every literal or constant whose value changes between the
traces (a 1/sqrt(d) computed in Python). While the program is traced, every gradient it takes is marked by
objective (marked_gradients: each summand of the loss times a seed of its own), what newer JAX writes in a form of its
own is written as older JAX writes it (older_forms), and a weight the program cuts into blocks along a growing axis is
traced again as its blocks (unfuse.py)."""
import contextlib
import math
import os
import sys
import threading
import warnings

import jax
import numpy as np
from jax._src.source_info_util import register_exclusion
from jax.extend.core import ClosedJaxpr, Var

from .prims import CENTERED_DRAWS, LINEAR


SEP = "#blk"         # a cut leaf's blocks are named <leaf>#blk0, <leaf>#blk1, ... (unfuse.py)
RATIO = 2            # the second trace's size over the first's
_HERE = os.path.dirname(os.path.abspath(__file__))
OWN = {_HERE, os.path.join(_HERE, "calculus")}     # AutoP's own modules, which are no program's (warn, program_file)
_WARNED = threading.local()                         # .said: what warn() said in this thread while autop() solves
# an instruction this module binds for a program (the derivative of a power, older_forms) is where the program wrote
# it: JAX looks for the program's line past this file's own
register_exclusion(__file__)



def scan_counts(params):
    """A scan's number of constants and of carried values. JAX 0.11 replaced the two counts in the primitive's
    parameters with ft_in, the tree of (constants, carry, scanned inputs)."""
    if "num_consts" in params:
        return params["num_consts"], params["num_carry"]
    consts, carry, _ = params["ft_in"].unpack()
    return len(list(consts)), len(list(carry))

def warn(message):
    """warnings.warn at the line that called into autop: the first frame outside the package and its calculus (its
    examples count as outside), or the program run as __main__ (python -m autop.suite), which a stacklevel counted by
    hand loses as calls nest (Python 3.10 has no skip_file_prefixes)."""
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_globals.get("__name__") != "__main__" \
            and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) in OWN:
        frame, level = frame.f_back, level + 1
    said = getattr(_WARNED, "said", None)
    if said is not None and message not in said:
        said.append(message)
    warnings.warn(message, stacklevel=level)


@contextlib.contextmanager
def warned():
    """The messages warn() gives in this thread while the block runs, each once (autop's Result.warnings)."""
    was, _WARNED.said = getattr(_WARNED, "said", None), []
    try:
        yield _WARNED.said
    finally:
        _WARNED.said = was


def leaf_name(path):
    """A pytree leaf's name in AutoP: its path joined by '/' ('W0', 'params/layer_0/kernel')."""
    return jax.tree_util.keystr(path).strip("[]'\"").replace("']['", "/")


def leaves(tree):
    """[(leaf_name, array)] of a pytree's leaves."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(leaf_name(p), np.asarray(x)) for p, x in flat]


def init_key(name):
    """A parameter leaf's initialization hyperparameter. A block of a leaf the program cuts into equal blocks (a fused
    projection, unfuse.py) is its own initial matrix with its leaf's hyperparameter."""
    return "init:" + name.split(SEP)[0]


class StructureError(Exception):
    """The two traces differ in structure (a size entered through a Python branch or loop rather than a shape or a
    scan's length)."""


CHANGES = ("the program changes with the size ({}): a Python branch or loop on a size (if S > 8:, for _ in range(S)) "
           "must take the same path at both traced sizes, a loop over a scaled count written as a lax.scan, and "
           "jax.lax.associative_scan along a scaled axis (a tree that deepens with it) as one too")


def _called(eqn):
    """(parameter name, position in it, the jaxpr, closed or not) of each jaxpr eqn calls."""
    return [(name, pos, it) for name, p in eqn.params.items()
            for pos, it in enumerate(p if isinstance(p, (tuple, list)) else [p])
            if (hasattr(it, "jaxpr") and hasattr(it, "consts")) or hasattr(it, "eqns")]


def sub_jaxprs(eqn):
    return [(name, it.jaxpr, list(it.consts)) if hasattr(it, "consts") else (name, it, [])
            for name, _, it in _called(eqn)]


def _own_body(eqn, k):
    """Puts a copy of the k-th jaxpr that eqn calls (_called) in its place and returns it."""
    name, pos, it = _called(eqn)[k]
    j = _copied(it.jaxpr if hasattr(it, "consts") else it)
    new, p = ClosedJaxpr(j, it.consts) if hasattr(it, "consts") else j, eqn.params[name]
    eqn.params[name] = type(p)(new if i == pos else x for i, x in enumerate(p)) if isinstance(p, (tuple, list)) else new
    return j


def _copied(j):
    """The jaxpr j with variables and instructions of its own, each instruction where the program wrote it, and its
    parameters a dict of its own (so that a jaxpr it calls can be put in its place alone)."""
    new = {}

    def var(v):
        if is_lit(v) or type(v).__name__ == "DropVar":
            return v
        if v not in new:
            new[v] = Var(v.aval)
        return new[v]
    consts, ins = [var(v) for v in j.constvars], [var(v) for v in j.invars]
    eqns = [e.replace(invars=[var(v) for v in e.invars], outvars=[var(v) for v in e.outvars], params=dict(e.params))
            for e in j.eqns]
    return j.replace(constvars=consts, invars=ins, outvars=[var(v) for v in j.outvars], eqns=eqns)


def is_lit(v):
    return type(v).__name__ == "Literal"


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def is_float(v):
    """Whether a jaxpr variable holds floats (a token, which has no dtype, does not)."""
    dt = getattr(getattr(v, "aval", None), "dtype", None)
    return dt is not None and isdt(dt, np.floating)


def isdt(dt, kind):
    """Whether dtype dt is of kind (np.floating, np.integer, ...) as JAX reads it: bfloat16 a float, which NumPy does
    not count as one, and an extended dtype (a typed PRNG key) neither float nor integer."""
    try:
        return jax.dtypes.issubdtype(dt, kind)
    except TypeError:
        return False


def snap(e, den=4, tol=0.15):
    """An exponent to the nearest 1/den, when it is within tol of it: an input's exponent measured from its two traces
    (to quarters within 0.15), a constant's or a literal's (to quarters, tol = inf), a point of the search (to 1/24
    within rounding)."""
    r = round(e * den) / den
    return r if abs(r - e) < tol else e


def classify(x):
    """'int', 'zero', 'gauss' (random around zero), 'mean' (random around a mean that dominates its spread, a gain
    started near one, or of one sign, whose mean however small adds up: r ** 2, exp(r), relu(r)) or 'const'."""
    x = np.asarray(x)
    if not isdt(x.dtype, np.floating):
        return "int"
    if np.all(x == 0):
        return "zero"
    if x.size > 1 and np.std(x) > 1e-6 * (np.abs(x).mean() + 1e-30):
        return "mean" if abs(float(np.mean(x))) > float(np.std(x)) or x.min() >= 0 or x.max() <= 0 else "gauss"
    return "const"


def drawn(arr, wide):
    """Whether an array the program closes over holds independent draws from a continuous distribution along its
    scaled axes `wide` (a power iteration's start, a fixed random projection): random around zero, every value
    distinct, none exactly 0 or 1 in magnitude, and no smooth run along an axis long enough to tell (a draw's
    neighbours differ by about its spread, a table's by much less). A table repeats its values (the sines and cosines
    of rotary embeddings at position 0, a row repeated over the batch)."""
    arr = np.asarray(arr)
    if not (wide and len(wide) <= 2 and isdt(arr.dtype, np.floating) and np.all(np.isfinite(arr))
            and float(np.abs(arr).max()) < 1e6 and classify(arr) == "gauss"):
        return False
    flat = arr.ravel()
    return np.unique(flat).size == flat.size and not np.any(np.isin(np.abs(flat), (0.0, 1.0))) and not smooth(arr, wide)


def smooth(arr, axes):
    """Whether an array runs smoothly along one of `axes`: eight or more entries whose neighbours differ by less than
    half its spread, as a table's do (positions, a linspace, log(1..N)), where a draw's differ by about its spread."""
    sd = float(np.std(arr)) if arr.size else 0.0
    return sd > 1e-9 * (float(np.abs(arr).mean()) + 1e-30) and any(
        arr.shape[ax] >= 8 and float(np.mean(np.abs(np.diff(arr, axis=ax)))) < 0.5 * sd for ax in axes)


class Pair:
    """The two traces of a program zipped instruction by instruction: the exponent of every variable's axes (ax),
    of every literal and constant whose value changes (lit, cexp), of every scan's length and every convolution's
    group counts, read off the base trace (cj) and the scaled one, and the objectives' seeds (seed)."""

    def __init__(self, cj_b, cj_s, size, seed):
        self.r = math.log(RATIO)
        self.size = size   # the base trace's size, where the second is RATIO times it (a literal c log n is read by it)
        self.logs = {}     # (id(eqn), pos) -> c of a literal that is c log(size) at both traced sizes (np.log(n))
        self.ax = {}       # Var -> tuple of axis exponents
        self.lit = {}      # (id(eqn), pos) -> exponent of the literal's value
        self.length = {}   # id(eqn) -> exponent of a scan length
        self.cexp = {}     # constvar -> exponent of the const's rms
        self.sparse = set()    # constvars of 0s and 1s with as many 1s at both traced sizes (a one-hot mask)
        self.groups = {}   # id(eqn) -> exponents of a convolution's feature and batch group counts
        self.cj = cj_b
        self.twin = {}     # id(eqn) -> the same instruction in the scaled trace
        self.zipped = {}   # id(a called jaxpr of the base trace) -> the scaled trace's jaxpr it was read with
        self.bound = {}    # (id(eqn), its fixed inputs) -> its outputs on them (Interp.bound)
        self.feeding = {}  # (id(a loop's body), its carries) -> its instructions that reach them (loops._feeding)
        self.lines = {}    # (id(eqn), call path) -> where the program wrote the instruction (Interp.where_of)
        self.varying = set()   # (id(eqn), pos) of literals zero at one traced size only, or changing sign
        self.dropped = set()   # an instruction's outputs that nothing reads (each a DropVar in older JAX)
        self.seed = seed       # the objectives' seeds (marked_gradients)
        self._zip(cj_b.jaxpr, cj_s.jaxpr, list(cj_b.consts), list(cj_s.consts))
        # an axis anywhere in the program that shrinks as the size grows (the batch, over the batch size at a fixed
        # budget, however the program makes it)
        self.shrinks = any(e < -1e-9 for axes in self.ax.values() for e in axes)

    def exponent(self, a, b):
        """The exponent of a size or magnitude that is a in the base trace and b in the scaled one."""
        return 0.0 if a <= 0 or b <= 0 else math.log(b / a) / self.r

    def _var(self, vb, vs):
        if is_lit(vb):
            return
        sb = tuple(getattr(vb.aval, "shape", ()))
        ss = tuple(getattr(vs.aval, "shape", ()))
        if len(sb) != len(ss):
            raise StructureError(f"rank mismatch {sb} vs {ss}")
        self.ax[vb] = tuple(snap(self.exponent(a, b), 1, 0.3) for a, b in zip(sb, ss))   # n + c entries read as n

    def _zip(self, jb, js, cb, cs):
        if len(jb.eqns) != len(js.eqns) or len(jb.invars) != len(js.invars):
            raise StructureError(CHANGES.format("its number of instructions"))
        for vb, vs in zip(jb.invars, js.invars):
            self._var(vb, vs)
        for vb, vs, xb, xs in zip(jb.constvars, js.constvars, cb, cs):
            self._var(vb, vs)
            self.cexp[vb] = self.exponent(rms(xb), rms(xs))
            if all(np.size(x) and np.all((np.asarray(x) == 0) | (np.asarray(x) == 1)) for x in (xb, xs)) \
                    and np.count_nonzero(xb) == np.count_nonzero(xs):
                self.sparse.add(vb)
        for eb, es in zip(jb.eqns, js.eqns):
            if eb.primitive.name != es.primitive.name:
                raise StructureError(CHANGES.format(f"{eb.primitive.name} at the base size where the scaled one "
                                                    f"has {es.primitive.name}"))
            self.twin[id(eb)] = es
            for i, (vb, vs) in enumerate(zip(eb.invars, es.invars)):
                if is_lit(vb):
                    try:
                        a, b = float(np.asarray(vb.val)), float(np.asarray(vs.val))
                        ok = a != 0 and b != 0 and np.isfinite(a) and np.isfinite(b)
                        self.lit[(id(eb), i)] = e = self.exponent(abs(a), abs(b)) if ok else 0.0
                        n = self.size
                        # c log n, where no quarter power fits (at a base of 2, log2 n and n / 2 agree)
                        if ok and a != b and n is not None and n > 1 and abs(e * 4 - round(e * 4)) > 1e-3 and \
                                abs(b / a - (math.log(n) + self.r) / math.log(n)) < 1e-6:
                            self.logs[(id(eb), i)] = a / math.log(n)
                        if (a != b and not ok and np.isfinite(a) and np.isfinite(b)) or (ok and a * b < 0):
                            self.varying.add((id(eb), i))
                    except (TypeError, ValueError):
                        pass
                else:
                    self._var(vb, vs)
            for vb, vs in zip(eb.outvars, es.outvars):
                self._var(vb, vs)
            if "length" in eb.params:
                self.length[id(eb)] = self.exponent(eb.params["length"], es.params["length"])
            if "feature_group_count" in eb.params:
                self.groups[id(eb)] = tuple(self.exponent(eb.params.get(k, 1), es.params.get(k, 1))
                                            for k in ("feature_group_count", "batch_group_count"))
            for k, ((nb, jbb, cbb), (_, jss, css)) in enumerate(zip(sub_jaxprs(eb), sub_jaxprs(es))):
                if self.zipped.setdefault(id(jbb), jss) is not jss:
                    # one body JAX traced for two calls whose arguments agree in shape at the base size only (a vector
                    # over a fixed axis and one over the width, both 64 long there): this call reads a copy of its own
                    jbb = _own_body(eb, k)
                    self.zipped[id(jbb)] = jss
                self._zip(jbb, jss, cbb, css)
        for vb, vs in zip(jb.outvars, js.outvars):
            self._var(vb, vs)
        read = {v for e in jb.eqns for v in e.invars if not is_lit(v)} | {v for v in jb.outvars if not is_lit(v)}
        self.dropped.update(v for e in jb.eqns for v in e.outvars if v not in read)

    def axes(self, v):
        return () if is_lit(v) else self.ax.get(v, tuple(0.0 for _ in getattr(v.aval, "shape", ())))


def _at(sizes, which, call):
    """call() for the program at sizes, an error it raises saying which of the two traced sizes raised it (a model
    whose code holds at the base size only, a table sized for fewer positions than the second size needs)."""
    try:
        return call()
    except Exception as err:
        raise RuntimeError(f"the program at {sizes}, {which} AutoP traces, raised {type(err).__name__}: {err}") from err


TRACING = threading.Lock()     # autop() and check() in several threads trace one program at a time


def trace_pair(program_at, base, symbol, scaled=None):
    """program_at(sizes) -> (fn, args). Returns (Pair, base args, scaled args, the leaves as written where unfuse cut
    some into blocks, {name: values} at the two sizes, else two empty dicts).
    scaled: explicit sizes of the second trace (e.g. the batch symbol b = 1/B moves the batch
    size and the number of steps together); the symbol is taken to grow by RATIO."""
    if scaled is None:
        if symbol not in base:
            raise ValueError(f"symbol {symbol!r} is not one of base's sizes {sorted(base)}: base gives the sizes of "
                             f"the first trace, and symbol names the one that doubles in the second")
        scaled = {**base, symbol: base[symbol] * RATIO}
    fb, ab = _at(base, "the base size", lambda: program_at(base))
    fs, as_ = _at(scaled, "the second size", lambda: program_at(scaled))
    marking = marked_gradients()
    # traced afresh: a jaxpr JAX cached from an earlier trace (the program's jitted step run once before, another
    # program's call of jax.nn.relu) would keep that trace's places, carry names and unmarked gradients. One trace at
    # a time: the patches below replace jax.grad, JAX's binder order and the forms of some instructions for the whole
    # process
    with TRACING, marking, names_follow(), older_forms():
        jax.clear_caches()
        cjb = dce(_at(base, "the base size", lambda: jax.make_jaxpr(fb)(*ab)))
        cjs = dce(_at(scaled, "the second size", lambda: jax.make_jaxpr(fs)(*as_)))
    if not marking.calls:
        warn("autop: the program took no gradient through jax.grad or jax.value_and_grad while it was traced; "
             "a gradient taken through a name bound before (from jax import grad) is not marked, so the loss's "
             "objectives (an auxiliary loss, a penalty) are read as one (nothing to change where the program trains "
             "without a gradient)")
    n = base.get(symbol)              # (a batch symbol, b = 1/B, moves other sizes and is none of them)
    size = n if n is not None and scaled.get(symbol) == n * RATIO else None
    pair, uncut = Pair(cjb, cjs, size, marking.seeds), ({}, {})
    # a leaf the program cuts into equal blocks along an axis that grows (a fused projection) is
    # given as its blocks, each its own initial matrix (unfuse.py)
    from . import unfuse
    lb, ls = leaves(ab[0]), leaves(as_[0])
    try:
        cuts = unfuse.find_cuts(cjb, cjs, lb, ls)
        if cuts:
            fb2, ab2 = unfuse.rewrite(cjb, ab, lb, cuts, scaled=False)
            fs2, as2 = unfuse.rewrite(cjs, as_, ls, cuts, scaled=True)
            # pruned again: the blocks that no output reads go, with all they alone feed (the statistics of a
            # LayerNorm's unread rows, which only their zero gradient met: unfuse.Runner.bind)
            pair = Pair(dce(jax.make_jaxpr(fb2)(*ab2)), dce(jax.make_jaxpr(fs2)(*as2)), size, marking.seeds)
            ab, as_, uncut = ab2, as2, (dict(lb), dict(ls))
    except Exception as err:          # the program as traced, its fused blocks read as before
        warn(f"autop: fused projections not cut ({type(err).__name__}: {err})")
    return pair, ab, as_, uncut


class marked_gradients:
    """While a program is traced, every gradient it takes (jax.grad, jax.value_and_grad) is of its loss
    with each summand of the loss's final sum (each objective: the main loss, an auxiliary loss) times a
    constant 1.0 of its own, the objective's seed: the calculus reads everything the backward pass computes
    from a seed as that objective's gradient, one term. A penalty made of the parameters alone is no
    objective: its gradient is the decay it couples into the update."""
    N = 8

    def __enter__(self):
        import jax.numpy as jnp
        seeds = self.seeds = [jnp.ones((), jnp.float32) for _ in range(self.N)]
        self.og, self.ovg = jax.grad, jax.value_and_grad
        self.calls = 0

        def seeded(loss_fn, argnums):
            # the loss's terms, read off its jaxpr along the linear stretch that ends at the loss (sums,
            # differences, and maps linear in one operand: a mean, a sum over an axis, a scale): each
            # summand where that stretch branches is an objective, evaluated times its own seed, but a summand made
            # of the differentiated arguments and scalars alone (a penalty, lam |w|^2) is no objective: unseeded, its
            # gradient is the decay it couples into the update (Loops.two_terms). The loss is the function's first
            # output, followed by its auxiliary outputs under has_aux, returned as they are
            def f(*a, **k):
                # the arguments the program traces are traced here too, and a constant among them (a static size, a
                # flag, a fixed weight) stays a constant, as jax.grad leaves it and as where the loss closes over it
                leaves, tree = jax.tree_util.tree_flatten((a, k))
                kept = [i for i, x in enumerate(leaves) if isinstance(x, jax.core.Tracer)]
                flat = [leaves[i] for i in kept]

                def arrays(*xs):
                    full = list(leaves)
                    for i, x in zip(kept, xs):
                        full[i] = x
                    aa, kk = jax.tree_util.tree_unflatten(tree, full)
                    return loss_fn(*aa, **kk)
                traced, shape = jax.make_jaxpr(arrays, return_shape=True)(*flat)
                # traced again with its pure calls inlined (_run): a loss jitted as a whole, or a summand jitted on its
                # own, is read summand by summand, and the arrays a call closes over are constants of the loss
                closed = jax.make_jaxpr(lambda *xs: _run(traced.jaxpr, traced.consts, xs))(*flat)
                j = closed.jaxpr
                # the differentiated arguments' leaves (argnums an int, a numpy integer or a sequence, a negative one
                # counted from the end), in the order the arguments are flattened
                nums = {int(i) % len(a) for i in np.atleast_1d(argnums)} if a else set()
                diff = [i in nums for i, x in enumerate(a) for _ in jax.tree_util.tree_leaves(x)]
                diff = [i < len(diff) and diff[i] for i in kept]
                own = {v for v, d, x in zip(j.invars, diff, flat) if d or not jnp.shape(x)}
                own |= {v for v, c in zip(j.constvars, closed.consts) if not jnp.shape(c)}
                # a scalar of the program's that the loss takes and does not differentiate (a hyperparameter) can weigh
                # an objective, as one it closes over can, while its arrays and its constants (a mask, a fixed weight,
                # passed or closed over) are data to it
                data = [v for v, d, x in zip(j.invars, diff, flat) if d or jnp.shape(x)]
                data += [v for v, c in zip(j.constvars, closed.consts)
                         if jnp.shape(c) or not isinstance(c, jax.core.Tracer)]
                terms = _loss_terms(j, data)
                groups = [g for g in ([u for u in g if not _reads_only(j, u, own)] for g in terms) if g]
                penalties = sum(len(g) for g in terms) > sum(len(g) for g in groups)
                seed_of = {v: seeds[min(i, len(seeds) - 1)] for i, g in enumerate(groups) for v in g} \
                    if len(groups) >= 2 or (penalties and groups) else {}
                outs = _run(j, closed.consts, flat, seed_of)
                if not seed_of:
                    outs[0] = outs[0] * seeds[0]
                return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(shape), outs)
            return f

        def marked(orig):
            def take(fun, *a, **kw):
                # jax.grad(fun, argnums=0, has_aux=False, ...): argnums given by position or by name
                self.calls += 1
                return orig(seeded(fun, a[0] if a else kw.get("argnums", 0)), *a, **kw)
            return take
        jax.grad, jax.value_and_grad = marked(self.og), marked(self.ovg)

    def __exit__(self, *exc):
        jax.grad, jax.value_and_grad = self.og, self.ovg


def _loss_terms(j, src):
    """The objectives: the summands of the linear stretch that ends at the jaxpr's output (the operands of every sum on
    it that are not themselves on it), grouped by the coefficients that scale them on the way, values that the loss's
    other inputs (its hyperparameters: an auxiliary loss's weight that the program traces, closed over or a scalar
    argument) reach and no variable of src (the loss's parameters, its data and its constants) reaches, which a map
    linear in the stretch multiplies or divides by. A constant weighs nothing apart. A map linear in one operand (a
    mean, a sum over an axis, a scale by a value that holds no sum of the stretch) passes the stretch on, and anything
    else ends it. Summands that no coefficient tells apart (the two of cross-entropy, logsumexp(x) - x[y], or a
    squared loss written out) are one objective: comparing them could pin no hyperparameter. Returns a list of
    groups, each a list of summands."""
    made = {v: e for e in j.eqns for v in e.outvars}
    memo = {}
    var = lambda x: not is_lit(x)
    dep = set(src)                            # what the loss's parameters and data reach
    hyp = {v for v in (*j.invars, *j.constvars) if v not in dep}    # and what its other inputs reach alone
    for e in j.eqns:
        if any(var(x) and x in dep for x in e.invars):
            dep.update(e.outvars)
        elif any(var(x) and x in hyp for x in e.invars):
            hyp.update(e.outvars)
    coef = lambda x: var(x) and x in hyp      # a hyperparameter: a weight

    def peel(x):
        # a summand's own coefficients: the closed-over values that scale it at its top (a weight times a
        # mean), through maps linear in it
        cs = frozenset()
        while var(x) and x in made:
            e = made[x]
            p, ins = e.primitive.name, e.invars
            if p == "mul" and len(ins) == 2 and coef(ins[0]) != coef(ins[1]):
                c, x = (ins[0], ins[1]) if coef(ins[0]) else (ins[1], ins[0])
                cs |= {c}
            elif p == "div" and len(ins) == 2 and coef(ins[1]) and not coef(ins[0]):
                cs, x = cs | {ins[1]}, ins[0]
            elif p in LINEAR and len(ins) == 1:
                x = ins[0]
            else:
                break
        return cs

    def scaled(r, x):
        # the summands r scaled by x, a coefficient where x is one
        c = frozenset([x]) if coef(x) else frozenset()
        return [(u, cs | c) for u, cs in r]

    def reach(v):
        # the summands below v along the stretch with their coefficients, or None if no sum lies below it
        if not var(v) or v not in made:
            return None
        if v in memo:
            return memo[v]
        e = made[v]
        p, ins = e.primitive.name, e.invars
        out = None
        if p in ("add", "sub", "add_any") and len(ins) == 2:
            out = [u for x in ins for u in (reach(x) or [(x, peel(x))])]
        elif p in LINEAR and len(ins) == 1:
            out = reach(ins[0])
        elif p in ("mul", "dot_general") and len(ins) == 2:
            r = [reach(x) for x in ins]
            for k in (0, 1):
                if r[k] is not None and r[1 - k] is None:
                    out = scaled(r[k], ins[1 - k])
        elif p == "div" and len(ins) == 2 and reach(ins[1]) is None and reach(ins[0]) is not None:
            out = scaled(reach(ins[0]), ins[1])
        memo[v] = out
        return out

    r = reach(j.outvars[0])
    groups = {}
    for u, cs in (r or []):
        if var(u):
            groups.setdefault(cs, []).append(u)
    return list(groups.values())


def _reads_only(j, v, own):
    """Whether v is computed from the variables in own (and literals) alone (a call that remains, a custom
    derivative's, takes what it closes over as operands)."""
    made = {w: e for e in j.eqns for w in e.outvars}
    todo, seen = [v], set()
    while todo:
        x = todo.pop()
        if is_lit(x) or x in seen:
            continue
        seen.add(x)
        if x in made:
            todo.extend(made[x].invars)
        elif x not in own:
            return False
    return True


# calls that run their jaxpr and nothing more (a checkpoint recomputes it for the derivative alone), inlined where a
# loss's summands are read, but for jax.random's samplers, which the calculus reads by name (Interp.draw) ('jit' is
# pjit's name in newer JAX)
PURE_CALLS = {"pjit", "jit", "closed_call", "core_call", "remat", "remat2", "checkpoint"}
DRAWS = (*CENTERED_DRAWS, "_uniform")


def bind(eqn, args, traceback=None, **over):
    """An instruction bound again on args (its parameters with over), its outputs as a list, where the program wrote it
    (or at traceback) as jax.core.eval_jaxpr binds it (where AutoP binds a program's instructions itself, sources would
    otherwise name AutoP's own lines)."""
    from jax.extend import source_info_util
    params = eqn.primitive.get_bind_params(dict(eqn.params, **over))
    # the functions a call primitive runs: leading operands in older JAX, among the parameters in newer JAX
    subfuns, params = ([], params) if isinstance(params, dict) else params
    with source_info_util.user_context(eqn.source_info.traceback if traceback is None else traceback):
        out = eqn.primitive.bind(*subfuns, *args, **params)
    return list(out) if eqn.primitive.multiple_results else [out]


def evaluate(j, consts, args, step, seed_of=(), lit=lambda v: v.val):
    """A jaxpr evaluated instruction by instruction, step(eqn, its operands) giving each one's outputs (as
    jax.core.eval_jaxpr does with eqn's own primitive), each value in seed_of multiplied by its seed where it is made, a
    literal read as lit gives it (its value; symmetry._walk's unknown of it)."""
    env = {}
    read = lambda v: lit(v) if is_lit(v) else env[v]

    def write(vs, vals):
        env.update((v, x * seed_of[v] if v in seed_of else x) for v, x in zip(vs, vals))
    write(j.constvars, consts)
    write(j.invars, args)
    for e in j.eqns:
        write(e.outvars, step(e, [read(v) for v in e.invars]))
    return [read(v) for v in j.outvars]


def _run(j, consts, args, seed_of=(), call=None):
    """j evaluated (evaluate), its pure calls inlined, each instruction bound where the program wrote it
    (Result.sources), one inlined from a library's function where the program calls it (at_call; call: the call j is
    the body of, and the traceback it is bound with)."""
    def step(e, ins):
        tb = call[1] if call is not None and at_call(e, call[0]) else e.source_info.traceback
        inline = e.primitive.name in PURE_CALLS and e.params.get("name") not in DRAWS
        return _run(*call_jaxpr(e), ins, call=(e, tb)) if inline else bind(e, ins, traceback=tb)
    return evaluate(j, consts, args, step, seed_of)


class names_follow:
    """While a program is traced, the argument names of a scan's body move with its binders: JAX moves a carry the body
    passes on unchanged to the front, among the scan's constants (pe.move_binders_to_front), and leaves the names where
    they were, so each carry before it would take the next one's name (Loops.fixed_point names a carry by its path)."""

    def __enter__(self):
        from jax._src.interpreters import partial_eval as pe
        self.pe, self.orig = pe, pe.move_binders_to_front

        def moved(closed, to_move):
            out = self.orig(closed, to_move)
            info = closed.jaxpr.debug_info
            names = getattr(info, "arg_names", None)
            if names is None or len(names) != len(to_move):
                return out
            names = [n for n, m in zip(names, to_move) if m] + [n for n, m in zip(names, to_move) if not m]
            return ClosedJaxpr(out.jaxpr.replace(debug_info=info._replace(arg_names=tuple(names))), out.consts)
        pe.move_binders_to_front = moved

    def __exit__(self, *exc):
        self.pe.move_binders_to_front = self.orig


@contextlib.contextmanager
def older_forms():
    """While a program is traced, what newer JAX writes in a form of its own is written as older JAX writes it, so that
    the calculus reads one form in every JAX. A stack is its operands, each with its new axis, concatenated, an unstack
    a split whose pieces lose the axis, and a tile a reshape, a broadcast and a reshape (jnp.stack, jnp.unstack and
    jnp.tile, which newer JAX gives instructions of their own), and their derivatives follow. The derivative of x ** y
    is y x ** (y - 1) for every y but 0: newer JAX writes a square's as 2 x, without the x ** 1 that the calculus reads
    where the program drops the square itself (Interp._apply). And where jax.grad makes the branches of a cond return
    the same values for the backward pass, a branch fills those it does not make with zeros, which newer JAX leaves
    empty, an instruction of their own. JAX 0.11 gives log2 and 1 - x ** 2 instructions of their own and writes
    tanh's derivative with the second: log2 is log x over log 2, 1 - x ** 2 is written out, and tanh's derivative is
    g (1 + tanh x) (1 - tanh x), as before. JAX 0.12 computes the exp(-x ** 2) of erf's and erfc's derivatives in a
    function of its own, which splits x by its bits for accuracy: it is exp(-x ** 2) written out."""
    from jax import lax
    from jax._src import ad_util
    from jax._src.lax import special
    from jax.interpreters import ad

    def tile(x, reps):
        shape = np.shape(x)
        x = lax.reshape(x, [n for size in shape for n in (1, size)])
        if any(r != 1 for r in reps):
            x = lax.broadcast_in_dim(x, [n for pair in zip(reps, shape) for n in pair], tuple(range(2 * len(shape))))
        return lax.reshape(x, [r * size for r, size in zip(reps, shape)])
    forms = {"stack": lambda *xs, axis: lax.concatenate([lax.expand_dims(x, (axis,)) for x in xs], axis),
             "unstack": lambda x, axis: [lax.squeeze(piece, (axis,))
                                         for piece in lax.split(x, (1,) * np.shape(x)[axis], axis)],
             "tile": tile,
             "log2": lambda x, accuracy=None: lax.div(lax.log(x), lax.log(np.array(2, jax.dtypes.result_type(x)))),
             "one_minus_square": lambda x: lax.sub(np.array(1, jax.dtypes.result_type(x)), lax.square(x))}
    prims = [getattr(lax, name + "_p") for name in forms if hasattr(lax, name + "_p")]     # (older JAX has none)
    tanh, gauss = ad.primitive_jvps[lax.tanh_p], getattr(special, "exp_neg_sq", None)
    empty = getattr(ad_util, "aval_empty_likers", {})        # by a value's type, what makes an empty one (newer JAX)
    power, emptied = ad.primitive_jvps[lax.integer_pow_p], dict(empty)
    try:
        for prim in prims:
            prim.bind = forms[prim.name]          # over the instruction's own bind, which is back once this is deleted
        ad.defjvp(lax.integer_pow_p, lambda g, x, *, y: lax.full_like(g, 0) if y == 0 else lax.mul(
            g, lax.mul(np.array(y, jax.dtypes.result_type(x)), lax.integer_pow(x, y - 1))))
        empty.update({kind: ad_util.aval_zeros_likers[kind] for kind in empty})
        if hasattr(lax, "one_minus_square_p"):
            ad.defjvp2(lax.tanh_p, lambda g, ans, x, **kw: lax.mul(lax.add(g, lax.mul(g, ans)), lax.sub(
                lax.full_like(x, 1, shape=()), ans)))
        if gauss is not None:
            special.exp_neg_sq = lambda x: lax.exp(lax.neg(lax.square(x)))
        yield
    finally:
        for prim in prims:
            vars(prim).pop("bind", None)
        ad.primitive_jvps[lax.integer_pow_p] = power
        ad.primitive_jvps[lax.tanh_p] = tanh
        if gauss is not None:
            special.exp_neg_sq = gauss
        empty.update(emptied)


def dce(cj):
    """The program without its dead code (a training step's own loss value, which only its
    gradient uses): what never reaches the output is not part of the program."""
    from jax._src.interpreters import partial_eval as pe
    j, _ = pe.dce_jaxpr(cj.jaxpr, [True] * len(cj.jaxpr.outvars), instantiate=True)
    pos = {id(v): i for i, v in enumerate(cj.jaxpr.constvars)}
    return ClosedJaxpr(j, [cj.consts[pos[id(v)]] for v in j.constvars])


# instructions that run a jaxpr of their own, read as that jaxpr inline: the pure calls and a custom derivative's
CALLS = PURE_CALLS | {"custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr", "custom_lin"}


def program_file(path):
    """Whether a file is the program's: one JAX counts as the user's (no library's), and none of AutoP's own modules
    (its suite's cases and its examples are programs)."""
    from jax._src.source_info_util import is_user_filename
    return bool(path) and is_user_filename(path) and os.path.dirname(os.path.abspath(path)) not in OWN


def source_file(jaxpr):
    """The file of the function a jaxpr was traced from, from its debug info ("" where it has none)."""
    src = getattr(getattr(jaxpr, "debug_info", None), "func_src_info", None) or ""
    return src.rpartition(" at ")[2].rpartition(":")[0]


def at_call(eqn, call):
    """Whether an instruction inside a call is placed at the call: the call runs a library's function (one whose file
    is not the program's: jnp.where's _where, jax.nn.relu), and that file holds the instruction, in its traceback inside
    its innermost frame in the program's files or as the file of the function it calls (JAX's wrapper of the library's
    function, as jax.checkpoint(jax.nn.relu) calls it), and not outside that frame (a Flax module's layer under a jitted
    Module.apply, whose file wraps every module's call). JAX shares a library function's jaxpr between its call sites
    and keeps the lines of the first, so only the call names the place, while a line of the program's own that the
    library runs (its own jitted function, a schedule optax calls) keeps that line. A loop or a cond a library writes
    is such a call (Interp.where_of): of an instruction in its body, newer JAX keeps the frames inside the body alone,
    and the loop or the cond is where the program called the library."""
    from jax._src.source_info_util import is_user_filename
    subs = sub_jaxprs(call)
    path = source_file(subs[0][1]) if subs else ""
    if not path or is_user_filename(path):
        return False
    tb = eqn.source_info.traceback
    files = [f.file_name for f in tb.frames] if tb is not None else []      # innermost first
    first = next((i for i, f in enumerate(files) if is_user_filename(f)), len(files))
    calls = sub_jaxprs(eqn)
    inside = path in files[:first] or (bool(calls) and source_file(calls[0][1]) == path)
    return inside and path not in files[first + 1:]


def reads_any(jaxpr, arrays):
    """Whether a jaxpr, or one it calls, closes over one of arrays (an objective's seed inside a jitted step)."""
    return any(any(c is a for c in consts for a in arrays) or reads_any(j, arrays)
               for e in jaxpr.eqns for _, j, consts in sub_jaxprs(e))


def call_jaxpr(eqn):
    """The jaxpr a call instruction runs, and its constants: the first it holds (sub_jaxprs)."""
    subs = sub_jaxprs(eqn)
    if not subs:
        raise NotImplementedError(eqn.primitive.name)
    return subs[0][1], subs[0][2]
