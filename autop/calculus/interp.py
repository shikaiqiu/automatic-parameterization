"""The interpreter: a jaxpr evaluated on records, one rule per primitive (apply), with the gauge, the
safeguards and the terms tracked along the way."""
import contextlib
import functools
import itertools
import math

import jax
import numpy as np

from ..trace import CALLS, SEP, at_call, bind, call_jaxpr, drawn, is_float, is_lit, isdt as _isdt, snap
from ..prims import (
    CENTERED_DRAWS, COMPARE, COUNTS, DECIDED, ENTRYWISE, EVEN, FOLD, GAUGE_LAYOUT, GAUGE_USE, HOMOGENEOUS,
    KEEPS_ENTRYWISE, LAYOUT, LINEAR, LOG_RATES, LOGIC, MOVES, ODD, PIECEWISE, POWER, REINDEX, RESHAPE, SAFE_SMALL,
    SAME, TRANSCENDENTAL, UNIT_AT_ZERO, VANISHING, is_safeguard)
from .records import (
    SPECTRAL, D, MODE, GENERIC, NEG, OM, R, Refused, Z, _alias, _bare, _carried, _det, _either_logs, _exact_zero,
    _scaled_logs, _items, _reparam_terms, _sentinel, copied, either, joined, relaid, shifted, table, transposed, PLACED)
from .products import Products
from .loops import Loops, _bits
from .terms import Terms, _where
from .spectral import Spectral


def _width_given(eqn):
    """Whether a uniform sampler is handed its interval's width, maxval - minval, which partial evaluation splits off
    into a call of its own under jax.grad (a scanned stack of layers), in place of the bound it computes it from."""
    (jaxpr, _), bits = call_jaxpr(eqn), set()
    for e in jaxpr.eqns:
        if e.primitive.name == "random_bits" or any(not is_lit(v) and v in bits for v in e.invars):
            bits.update(e.outvars)
    return not any(e.primitive.name == "sub" and not any(is_lit(v) or v in bits for v in e.invars) for e in jaxpr.eqns)


def _symmetric(lo, b, width):
    """Whether a uniform's interval, from minval lo to b (maxval, or the width where it is handed one), is symmetric
    about zero: by the values the program fixes, or a bound written as the other's negation (-c, c)."""
    if lo.val is not None and b.val is not None:
        return abs((2 * lo.val if width else lo.val) + b.val) <= 1e-6 * max(abs(lo.val), abs(b.val))
    root = lambda r: r.of or r
    return not width and any(x.neg_of is not None and root(x.neg_of) is root(y) for x, y in ((lo, b), (b, lo)))


def _larger(a, b):
    """The larger of two scales, either of which may be None (no part)."""
    return b if a is None else a if b is None or float(a) >= float(b) else b


def _union(maps):
    """The carries held by a value that is one of several values entry by entry (a select's cases, a cond's branches,
    a concatenation's pieces): a carry that every case holding it holds with one u, at the largest of their d. A case
    that does not hold the carry (a reset to the gradient) leaves it out, where the carry is kept it decays as there."""
    out = {}
    for cu in set().union(*maps):
        held = [m[cu] for m in maps if cu in m]
        if all(abs(u - held[0][0]) < 1e-9 for u, _ in held):
            out[cu] = (held[0][0], functools.reduce(_larger, (x for _, x in held), None))
    return out


def _plus(a, b, sg=1.0):
    """The carries a sum a + sg b holds: u adds, d is the larger."""
    return {cu: (a.get(cu, (0.0, None))[0] + sg * b.get(cu, (0.0, None))[0],
                 _larger(a.get(cu, (0.0, None))[1], b.get(cu, (0.0, None))[1])) for cu in set(a) | set(b)}


def _times(u, d, f, inverse=False):
    """u c + d c times a coefficient f, or divided by it (inverse): a literal scales u by its value and d by its
    exponent (B (1 - r) c / B is (1 - r) c again, r c / n a rate r / n), a factor 1 + e near one adds e to d, and any
    other coefficient leaves u = 0, its d the larger of d and u times f, each at f's exponent."""
    s = -f.top() if inverse else f.top()
    if f.val is not None:
        if not f.val:
            return None
        return (u / f.val if inverse else u * f.val, None if d is None else d + s)
    if f.one is not None:
        return (u, _larger(d, f.one.top()) if u else d)
    return (0.0, _larger(s if u else None, None if d is None else d + s))


class Interp(Products, Loops, Terms, Spectral):
    """Evaluates a traced program on records (eval), one rule per primitive (apply): the products' rules in
    products.py, the loops' in loops.py, the terms and sites in terms.py, the eigendecompositions' in
    spectral.py. Along the way it reads each parameter's first use (the gauge), the numerical safeguards,
    and which values are computed from the parameters alone or from the data."""

    def __init__(self, pair, gauge_in, steady=False):
        """gauge_in: the parameters' input records (by uid) -> their names. steady: the verdict's evaluation, which
        steps training to its steady state (the search reads the traced steps, whose requirements it navigates)."""
        self.pair, self.steady = pair, steady
        self.cmemo, self.mmemo, self.rels = {}, {}, {}   # memos of Products.leafcov, Products.moment and Loops.view
        # and of Products.cov and Products.zcov, which keep an answer that no cycle touched: open holds the keys of
        # the moments and pairings being computed, and cycles counts the reads of one of them
        self.covmemo, self.zmemo, self.open, self.cycles = {}, {}, set(), 0
        self.dmemo = {}                           # memo of Terms.from_draw
        self.zhats = {}                           # (matrix, input variable) -> its Z-hat, a parity key (atom_matvec)
        # where a loop reads nothing: "growing" (a carry keeps growing), "no fixed point" (its carries cycle) or
        # "unsettled" (training's exponents never stopped changing), the first two outranking the third, and why
        self.outcome, self.why = None, ""
        self.decays = []                          # (r T, where the program wrote the instruction it was found at)
        # the input of each exponential that a loop compounds, by its site (Terms.near_one): an exponential of the
        # same terms elsewhere (terms.decay_key), or their expm1, is the same step's decay taken again (RG-LRU's
        # sqrt(1 - a^2) beside a scan that takes its own exp of log a), judged over the loop too (program.interpret)
        self.step_decays = {}
        self.first_change = {}                    # a trained parameter's name -> the terms of its first step's change
        self.first_decay = {}                     # a trained parameter's name -> its decay's rate (Loops.loop_rate)
        self.carry_rates = set()                  # the hyperparameters of the rates of carries that are no parameter
        self.over_steps = False                   # a loop over a growing length trains the parameters on fixed batches
        self.stepped = {}                         # a body taking a gradient, called outside every loop: its calls
        self.seeds = set()                        # the uids of the objectives' seeds' records (Interp.constant)
        self.gauge_in, self.gauge = gauge_in, {}  # parameter records (by uid) -> names; each one's first output
        self.data_source = None                   # the data's one sample source (program.interpret)
        self.ponly = set()                        # uids of records computed from parameters alone
        self.dset = set()                         # uids of records computed from the data (at least in part)
        self.wide = frozenset()                   # the parameters with a growing axis (program.interpret)
        self._slot_data = None                    # which carries of the slotted loop being read are data
        self.reparam = set()                      # uids past a nonlinear function of the parameters alone
        self.gauge_open = {}                      # name -> the instruction of a first use that saw only zeros
        self.sites = {}                           # terms.SiteKey -> (name, input record): MATH.md §5
        self.direct = {}                          # a fresh term's label -> the labels of its instruction's input
        self.labels = {}                          # (call path, instruction, block) -> its fresh term's label
        self.where = {}                           # a fresh term's label -> where the program wrote its instruction
        # uid of an elementwise product (or a carry's quotient) -> its operands
        self.operands = {}
        self.pairs = {}                           # uid of a product's part or of a linear image of one -> its operands
        self.decay_terms = set()                  # uids of the d c by which a factor near one decays a carry (near_one)
        # a loop of fixed length's carries at the step being read, and the step's variables that hold one of them
        # linearly: variable -> {carry's uid: (u, d)}, the variable u c + d c beside the rest (Interp.hold,
        # Loops.loop_rate)
        self.step_carries, self.carry_scaled = frozenset(), {}
        self.concrete = {}                        # uid of a value the program fixes (a constant, a fold) -> its values
        self.carry_codes = {}                     # uid of a running scan's carry -> its entries' numbers (Loops.body)
        self.split_memo = {}                      # what Loops.split read of each value, in one Loops.increment call
        self.entries_memo = None                  # and records.entries walks there, one carry's entries per call
        self.carrying = {}                        # uid of each carry entering a running scan's body -> its position
        self.feeding = ()                         # for each, the ids of the instructions that reach its new value
        self.carrying_records = []                # and the carries themselves
        self.replacing = {}                       # in a slotted body: the carries it replaces (loops.replaced_carries)
        self.reads = {}                           # and which carries each new value reads
        self.maxima = {}                          # a maximum's uid -> its two operands (a clamp, a running maximum)
        self.selects = {}                         # a select's join of cases (uid) -> the uid of the predicate it is by
        self.consts = {}                          # a constant's variable -> its record, read once (constant)
        self.randoms = []                         # the random constants read, (values, record) (constant)
        self.slot_length = 0.0                    # the exponent of the length of the slotted loop being read
        self.part = None                          # the eigenvalue block an instruction acts on (spectral)
        self.path = ()                            # the calls and the steps of a fixed stack being evaluated
        self.loops = ()                           # the loops being evaluated, outermost first (loops.Loop)
        self.zs = {}                              # each draw's Gaussian, by what identifies the draw (Interp.drawn)
        self.draws = set()                        # the Gaussians of the program's centered draws along a growing axis
        # a key's value number, by record uid, and the numbers by what they number: the same instruction on keys of the
        # same numbers gives the same number, a key the program fixes is numbered by its values (Interp.number)
        self.vn, self.vns = {}, {}
        self.calls = ()                           # the calls, loops and conds being evaluated, outermost first

    @property
    def diverged(self):
        return self.outcome in ("growing", "no fixed point")

    @contextlib.contextmanager
    def setting(self, **state):
        """These attributes set for a block and as they were after it: the call path a body's instructions are named
        by, a loop's own state, the eigenvalue block an instruction acts on."""
        old = {k: getattr(self, k) for k in state}
        for k, v in state.items():
            setattr(self, k, v)
        try:
            yield
        finally:
            for k, v in old.items():
                setattr(self, k, v)

    def constant(self, v, c):
        """A constant the program closes over, at the top or inside a call or a loop's body, read once per variable.
        Random values along a scaled axis (trace.drawn: a power iteration's start, a fixed random projection) are a
        centered Gaussian source, as a parameter's initial vector or matrix is, and part of the program: what is
        computed from it and the parameters alone is computed from parameters alone. One array of values is one source
        however many variables hold it, and so is one whose axes are permuted (R.T, a new array at each use) or a
        vector with axes of size one added or removed (r.reshape(1, n)): a vector along its growing axis wherever that
        axis lies, a matrix in the orientation its axes take. Any other constant
        (positions, a mask, a table) is deterministic, of the size its values show between the two traces, to the
        nearest 1/4 (the rms of 0..n-1 at n = 8 and 16 gives 1.07, a causal mask's -0.04)."""
        if v in self.consts:
            return self.consts[v]
        wide = [k for k, x in enumerate(self.pair.axes(v)) if x > 1e-9]
        raw = self.pair.cexp.get(v)
        e = snap(raw, 4, np.inf) if raw is not None and np.isfinite(raw) else 0.0
        arr = np.asarray(c)
        if drawn(c, wide):
            perms = lambda s: itertools.permutations(range(arr.ndim)) if sorted(s.shape) == sorted(arr.shape) else ()
            # axis i of arr is axis p[i] of an array read before, whose record names its axes by its own positions
            same = next(((rs, p) for s, rs in self.randoms for p in perms(s) if np.array_equal(s.transpose(p), arr)),
                        None) or next(((rs, None) for s, rs in self.randoms if rs.kind == "vec" and len(wide) == 1 and
                                       np.array_equal(np.squeeze(s), np.squeeze(arr))), None)
            if same is not None:
                rs, p = same
                r = (R("mat", name=rs.name, sig=e, src=tuple(p[i] for i in wide)) if rs.kind == "mat" else
                     R("vec", e, NEG, dict(rs.dep), wax=wide[0], par=rs.par))
            elif len(wide) == 2:
                r = R("mat", name=f"const:{len(self.consts)}", sig=e, src=tuple(wide))
            else:
                z = Z(e)
                r = R("vec", e, NEG, {z: (e, e)}, wax=wide[0], par={frozenset([z]): e})
            self.randoms.append((arr, r))
            self.ponly.add(r.uid)
        else:
            r = self.const(c)
            if abs(e) > 1e-9 and r.s > NEG / 2:
                # a mask of as many 1s at both sizes has its mean at its rms squared (a one-hot over B: B^-1 at B^-1/2)
                r = R("sca", e, 2 * e if v in self.pair.sparse else e)
            elif r.one is not None and raw is not None and np.isfinite(raw) and abs(raw) > 1e-9:
                r.one = None                      # 1 at the base size only ((n/32)^0.1): no exact one
        if not r.dep and arr.size and _isdt(arr.dtype, np.number) and np.all(arr > 0):
            r.nonneg = True                       # a positive constant (a size, a width multiplier)
        if (_isdt(arr.dtype, np.number) or _isdt(arr.dtype, np.bool_)) and arr.size <= 1 << 16:
            self.concrete[r.uid] = arr            # a table of positions a lookup may index by, of exponents, a mask
        if arr.size and _isdt(arr.dtype, np.floating) and r.kind == "sca":
            x = float(np.max(np.abs(arr)))
            if x > 0 and np.all(arr == arr.flat[0]) and is_safeguard(x):
                # a numerical safeguard (an epsilon or a floor below 1e-3, a sentinel above 1e6) of one value throughout
                # is read as the literal it broadcasts is (Interp.value_of): taken in its limit, a sentinel's by its
                # sign
                r.safe, r.small, r.val = True, x <= SAFE_SMALL, float(arr.flat[0])
        self.consts[v] = r
        return r

    def const(self, c):
        arr = np.asarray(c)
        if not _isdt(arr.dtype, np.floating) or (arr.size and np.all(arr == 0)):
            return R("sca") if _isdt(arr.dtype, np.floating) else R("sca", 0.0, 0.0)
        out = R("sca", 0.0, 0.0)
        for k, sd in enumerate(self.pair.seed):    # the objectives' seeds (trace.marked_gradients)
            if c is sd and MODE.terms:
                # an objective's seed (trace.marked_gradients): its degree marks that objective's
                # gradient, one term (generic, so that no quotient g/|g| cancels it)
                out.terms = [({f"grad:{k}": GENERIC}, _bare(out))]
                self.seeds.add(out.uid)
                return out
        out.one = R("sca") if arr.size and np.all(arr == 1.0) else None      # exactly 1
        out.val = float(arr) if arr.ndim == 0 else None   # a scalar the program closes over, a literal's value
        return out

    # ------------------------------------------------------------------ evaluation
    def eval(self, jaxpr, consts, args, through=None):
        """through: {i: record} puts a record in place of the value of output i where the body makes
        it (a scan's carry through the current slot, MATH.md §6)."""
        env = dict(zip(jaxpr.constvars, consts))
        env.update(zip(jaxpr.invars, args))
        sub = {jaxpr.outvars[i]: r for i, r in (through or {}).items() if not is_lit(jaxpr.outvars[i])}
        # an instruction's key -> the earlier ones; a variable -> the first of its value
        seen, same = {}, {}
        for eqn in jaxpr.eqns:
            if all(_float0(v) for v in eqn.outvars):
                # autodiff's zero tangent of an integer or a comparison (float0), broadcast or passed on: an exact zero
                # (and an instruction with no outputs, jax.debug.print's callback, has nothing to read)
                for v in eqn.outvars:
                    env[v] = R("sca")
                continue
            key = None if any(v in sub for v in eqn.outvars) else _instruction(eqn, same, self.pair)
            first = _first(seen.get(key, ()), eqn, self.pair)
            if first is not None:
                # the same instruction on the same values (relu(a) written twice) is the same value
                for v, w in zip(eqn.outvars, first.outvars):
                    env[v], same[v] = env[w], same.get(w, w)
                self.forward(first.outvars, eqn.outvars)
                continue
            if key is not None:
                seen.setdefault(key, []).append(eqn)
            try:
                ins = [self.lit(eqn, i, v) if is_lit(v) else env[v] for i, v in enumerate(eqn.invars)]
                near = (self.near_one(eqn, ins) if self.carrying and eqn.primitive.name == "mul" else
                        self.cancel_ones(eqn, ins) if eqn.primitive.name == "sub" else None)
            except Refused as err:
                _locate(err, eqn)
                raise
            outs = near or self.apply(eqn, ins)
            if len(outs) == len(ins) and all(o is r for o, r in zip(outs, ins)):
                # every input handed back as its own output (a value-preserving instruction, device_put or an
                # optimization barrier of several values among them): the same values, with nothing new to note or track
                self.forward(eqn.invars, eqn.outvars)
            else:
                self.note(eqn, ins, outs, near)
                if MODE.terms and near is None:
                    self.track_terms(eqn, ins, outs)
                if outs:
                    outs = self.track_sources(ins, outs)
                    self.track_gauge(eqn, ins, outs)
                self.fold(eqn, ins, outs)
                if self.step_carries:
                    self.hold(eqn, ins, outs)
            self.number(eqn, ins, outs)
            for v, o in zip(eqn.outvars, outs):
                env[v] = sub.get(v, o)
        return [self.lit(None, None, v) if is_lit(v) else env[v] for v in jaxpr.outvars]

    def number(self, eqn, ins, outs):
        """Each key's value number, and unsigned bits' (a legacy key, random bits): its values' where the program fixes
        them, and otherwise the same instruction on values of the same numbers gives the same numbers, wherever the
        program computes it (PRNGKey(0) in the training step and again in the final loss), so that a draw is a function
        of its key (Interp.drawn)."""
        if not any(_bits(v) for v in eqn.outvars):
            return
        name = eqn.primitive.name
        how = ("call", id(eqn)) if name in CALLS or name in ("scan", "cond", "while") else (
            name, tuple(sorted((k, repr(p)) for k, p in eqn.params.items())))
        args = tuple(self.number_of(v, r) for v, r in zip(eqn.invars, ins))
        for i, (v, o) in enumerate(zip(eqn.outvars, outs)):
            if _bits(v) and o.uid not in self.vn:
                self.vn[o.uid] = self.number_of(v, o, (how, args, i))

    def number_of(self, var, rec, made=None):
        """A value's number (Interp.number): its key's, its values' where the program fixes them (a seed, a step's
        position that a key folds in), or else the number of how it was made (made: an instruction and its inputs'
        numbers), or its record's own."""
        if not is_lit(var) and rec.uid in self.vn:
            return self.vn[rec.uid]
        val, dt = self.value_of(var, rec), getattr(var.aval, "dtype", None)
        if val is not None:                       # (in the variable's own dtype: a literal 0 is the arange's 0)
            val = np.asarray(val, dt) if isinstance(dt, np.dtype) else np.asarray(val)
            made = ("v", val.dtype.str, val.shape, val.tobytes())
        return self.vns.setdefault(made or ("r", rec.uid), len(self.vns))

    def fold(self, eqn, ins, outs):
        """Arithmetic on values the program fixes (a table of positions normalized against negative indices, jnp's
        where(i < 0, i + n, i), a table of exponents -arange(0, d, 2) / d) is fixed too: its values, by the instruction
        itself (Interp.value_of)."""
        if not outs or eqn.primitive.name in CALLS or eqn.primitive.name in ("scan", "cond", "while") or any(
                not _isdt(getattr(v.aval, "dtype", np.float32), np.number)
                and not _isdt(getattr(v.aval, "dtype", np.float32), np.bool_) for v in eqn.outvars):
            return
        args = [self.value_of(v, r) for v, r in zip(eqn.invars, ins)]
        if any(a is None for a in args) or sum(int(np.size(a)) for a in args) > 1 << 16:
            return
        vals = self.bound(eqn, args)
        for o, val in zip(outs, vals or []):
            if o.uid not in self.concrete:
                self.concrete[o.uid] = val

    def bound(self, eqn, args, numbered=(), nofill=False):
        """The instruction's own outputs on values the program fixes (integer folding, index maps, layouts), as arrays,
        or None where it takes no such values: the same instruction on the same values gives the same values, so they
        are kept on the traced pair across evaluations. numbered: the arguments that are entry numbers, which their
        shape fixes."""
        args = [np.asarray(a) for a in args]
        key = (id(eqn), nofill) + tuple((a.shape,) if i in numbered else (a.shape, a.dtype.str, hash(a.tobytes()))
                                        for i, a in enumerate(args))
        if key not in self.pair.bound:
            # (a lookup's fill is no entry of its source: entry number 0, so -1)
            over = {"fill_value": 0} if nofill and "fill_value" in eqn.params else {}
            try:
                self.pair.bound[key] = [np.asarray(o) for o in bind(eqn, args, **over)]
            except Exception:                     # noqa: BLE001 - an instruction that takes no such values
                self.pair.bound[key] = None
        return self.pair.bound[key]

    def note(self, eqn, ins, outs, near):
        """What later rules read about an instruction: which outputs cannot be negative, a product's two factors,
        the numerical safeguards it carries on, and which outputs are 1 + d (unless near_one or cancel_ones read
        it already)."""
        name = eqn.primitive.name
        fresh = [o for o in outs if all(o is not r for r in ins)]
        self._nonneg(eqn, ins, fresh)
        self.function_of_one(eqn, ins, outs)
        if name in ("broadcast_in_dim", "convert_element_type", "reshape") and ins and outs and \
                outs[0] is not ins[0] and ins[0].val is not None:
            outs[0].val = ins[0].val              # a literal moved as integer bookkeeping (where(x > 0, 1, -1))
        if name in FOLD and outs and all(outs[0] is not r for r in ins) and all(r.val is not None for r in ins):
            # arithmetic of literals (autodiff's y - 1 in the derivative of x ** y, jnp.log2's log 2): a literal's value
            try:
                y = [eqn.params["y"]] if name == "integer_pow" else []     # (its exponent a parameter)
                val = float(FOLD[name](*[r.val for r in ins], *y))
            except (ArithmeticError, ValueError):
                val = math.nan                    # (the log of a negative literal, an overflow): no value
            if val == val:                        # (nor is a NaN, inf - inf, one)
                outs[0].val = val
                if all(float(r.s) == 0.0 and not r.dep and r.logn is None for r in ins) and is_safeguard(abs(val)):
                    # jnp.exp(-20.0) or 10.0 ** -8 is an epsilon, as the literal of its value is
                    outs[0].safe, outs[0].small = True, abs(val) <= SAFE_SMALL
        # (a running carry over a value, c / q, is the carry times a factor as c * q is: a gate written as a quotient)
        if (name == "mul" and all(outs[0] is not r for r in ins)) or (
                name == "div" and outs[0] is not ins[0] and ins[0].uid in self.carrying):
            self.operands[outs[0].uid] = (ins[0], ins[1])
        if name in ("mul", "div"):
            # a safeguard times or over a constant (beta1 times an initial accumulator of 1e-6) is still one
            a, b = ins
            # a constant: a scalar or a vector of one value the program fixes (jnp.ones(n)), no dependence, and an
            # exponent that no hyperparameter moves (a hyperparameter, picodo's eps = 1e-8 * eps_mult, is never one)
            const = lambda r: ((r.kind == "sca" or r.val is not None) and not r.dep and r.uid not in self.dset
                               and not (isinstance(r.s, D) and r.s.g) and not r.terms)
            if (a.safe and (b.safe or const(b))) or (name == "mul" and b.safe and const(a)):
                for o in fresh:
                    # where the program fixes its value, a safeguard as that value is (1e-8 * ones(n) is an epsilon,
                    # 1e-3 * 500 is 0.5, no safeguard at all), else as the safeguards it is made of
                    o.safe = is_safeguard(abs(o.val)) if o.val is not None else True
                    o.small = abs(o.val) <= SAFE_SMALL if o.val is not None else all(r.small for r in (a, b) if r.safe)
        if name in LINEAR and ins and ins[0].safe:
            for o in fresh:
                o.safe = True
        if name == "select_n" and fresh:
            # a select is what all its cases are, an exact zero being any of them (a mask's bias of zeros and a
            # sentinel, where(mask, 0, finfo.min), is a safeguard, and a select of norms cannot be negative)
            cases = [r for r in ins[1:] if not (r.kind != "mat" and float(r.s) <= NEG / 2)]
            for fact in ("safe", "small", "nonneg"):
                if cases and all(getattr(r, fact) for r in cases):
                    setattr(fresh[0], fact, True)
        if near is None:
            self.ones(eqn, ins, outs)

    def track_terms(self, eqn, ins, outs):
        """Each output's terms (Terms.degrees), and a sum's two operands for a carry's increment (c + increment).
        Terms lost inside a call or loop come back generic in every direction their inputs have, each at its level in
        the input that carries it."""
        name = eqn.primitive.name
        if name not in CALLS and name not in ("scan", "while", "cond"):
            self.degrees(eqn, ins, outs)
            if name in ("add", "sub", "add_any"):
                outs[0].ops = (ins[0], ins[1])      # flattened copies that do not keep terms
        elif any(r.terms for r in ins) and not any(
                o.terms or (o.kind == "stack" and any(t.terms for t in o.items)) for o in outs):
            _carried(ins, outs)

    def track_sources(self, ins, outs):
        """Which values are computed from the data (dset) and which from the parameters alone (ponly, and reparam
        where a function of them reparametrizes a parameter). Returns the outputs, a lookup's read from the data
        given an identity of its own."""
        if any(r.uid in self.dset for r in ins):
            # a training loop's outputs include its trained parameters, which stay parameters, while a value read
            # with the data (a lookup emb[tok], which hands back the table's own record) is computed from the data
            outs = [_alias(o) if o.uid in self.ponly and any(o is r for r in ins) else o for o in outs]
            self.dset.update(o.uid for o in outs if o.uid not in self.ponly)
        elif any(r.uid in self.ponly or r.uid in self.gauge_in for r in ins) and \
                all(r.uid in self.ponly or r.uid in self.gauge_in or not r.dep for r in ins):
            past = any(r.uid in self.reparam for r in ins)
            for o in outs:
                self.ponly.add(o.uid)
                if past:
                    self.reparam.add(o.uid)
                if MODE.terms and o.uid in self.reparam and o.terms and o.kind != "stack":
                    o.terms = _reparam_terms(o.terms)
        return outs

    def track_gauge(self, eqn, ins, outs):
        """The gauge: each parameter's immediate output at its first use, where it meets a value that is not made of
        hyperparameters and constants alone (through layout ops, and through scalings and sums of the parameter's own
        copies, as an interpolation of two copies of the weights or a constant multiplier written on a weight)."""
        names = [self.gauge_in[r.uid] for r in ins if r.uid in self.gauge_in]
        if names:
            named = sorted(set().union(*[{v} if isinstance(v, str) else set(v) for v in names]))
            # computed from parameters, hyperparameters and constants alone (a gain times a direction, a norm of
            # the parameter, an interpolation of its copies): not yet a use
            free = all((r.uid in self.gauge_in or r.uid in self.ponly or not r.dep) and r.uid not in self.dset
                       for r in ins)
            if eqn.primitive.name in GAUGE_LAYOUT or free:
                self.gauge_in[outs[0].uid] = named[0] if len(named) == 1 else frozenset(named)
            elif eqn.primitive.name in GAUGE_USE:
                # a block of a fused weight (unfuse.py) is read under its leaf's name: one gauge per leaf
                for nm in dict.fromkeys(x.split(SEP)[0] for x in named):
                    if nm not in self.gauge or self.gauge_open.get(nm) == id(eqn):
                        # a first use that sees only zeros (a recurrent weight on a state started at zero) is
                        # read again wherever that instruction is evaluated, the last
                        self.gauge[nm] = outs[0].top()
                        if float(self.gauge[nm]) <= NEG / 2:
                            self.gauge_open[nm] = id(eqn)

    def parameter_of(self, r):
        """The name of the parameter r is (its value, or a layout of it), else None."""
        name = self.gauge_in.get(r.uid)
        return name if isinstance(name, str) else None

    def function_of_one(self, eqn, ins, outs):
        """The value an output is a piecewise polynomial of with coefficients, entry by entry (R.of): an instruction of
        prims.PIECEWISE whose operands are all that value or such functions of it (0.01 u, 0 - u, u * u, |u|, max(u, 0),
        (u + |u|) / 2), a quotient by a coefficient (u / 100), an exact zero among a sum's summands adding nothing, of
        vectors and matrices alike. A coefficient (a literal, a hyperparameter, a step count) has no Gaussian source and
        is computed from neither the parameters nor the data, and a sum with one (1 + u) is none, as 1 + |u| is a
        constant beside |u|. A negation made inside a rule is one too (Interp.negated). A transcendental's output is a
        function of no value here: it is an instruction of its own, whose sum with its input keeps both (GELU's
        x (1 + tanh(.)), softplus's relu(x) + log1p(exp(-|x|)))."""
        name = eqn.primitive.name
        if (name not in PIECEWISE and name != "div") or len(outs) != 1 or outs[0].kind in ("stack", "pred") or \
                outs[0].kind in SPECTRAL or not is_float(eqn.outvars[0]) or any(outs[0] is r for r in ins):
            return
        coef = lambda r: not r.dep and r.uid not in self.ponly and r.uid not in self.dset
        vals = [r for r, v in zip(ins, eqn.invars) if is_float(v) and not coef(r)]
        roots = {r.of or r for r in vals}
        if len(roots) == 1 and (name != "div" or (len(vals) == 1 and vals[0] is ins[0])) and (
                name not in ("add", "sub", "add_any") or len(vals) == sum(not _exact_zero(r) for r in ins)):
            outs[0].of = roots.pop()

    def _nonneg(self, eqn, ins, fresh):
        """Which fresh outputs cannot be negative, and are zero only where a value they are made of is an exact zero: a
        root, an absolute value, an exponential or a square, and sums, products, quotients, maxima, minima and layout
        ops of such values (a norm, a clip of one at zero, jnp.clip's or jax.nn.relu's), so that a comparison of one
        with zero reads as the guard against an exact zero that it is. Left out: a maximum with zero of a value that can
        be negative (a ReLU, exactly zero half the time) and a minimum with zero (zero everywhere)."""
        name = eqn.primitive.name
        # every operand cannot be negative, an exact zero among them except in a minimum, which it makes zero everywhere
        zero_ok = name != "min"
        keep = all(zero_ok if _exact_zero(r) else r.nonneg for r, v in zip(ins, eqn.invars) if not is_lit(v))
        lows = [float(np.min(np.asarray(v.val))) for v in eqn.invars if is_lit(v) and not _float0(v)]
        lits_ok = all(m > 0 or (zero_ok and m == 0) for m in lows)
        pos = name in ("sqrt", "rsqrt", "abs", "exp", "exp2", "square", "logistic", "iota") or (
            name == "integer_pow" and int(eqn.params.get("y", 1)) % 2 == 0) or (
            name == "mul" and ins[0] is ins[1]) or (
            (name in LAYOUT or name in ("reduce_sum", "add", "add_any", "mul", "div", "dot_general", "max", "min"))
            and keep and lits_ok)
        if pos:
            for o in fresh:
                o.nonneg = True

    def lit(self, eqn, i, v):
        if (id(eqn), i) in self.pair.varying and not (
                eqn.primitive.name in COMPARE
                and all(_isdt(getattr(u.aval, "dtype", np.float32), np.integer) for u in eqn.invars)):
            # (a threshold an integer is compared with, a step against S // 64 at a base of 32, only moves which few
            # steps take a case, and reads as the constant it is at the base size)
            raise Refused("a literal that is zero at one traced size and not at the other, or changes sign (S // 64 at "
                          "a base of 32): no power of the size tells how it changes, so trace where it keeps its sign")
        if _float0(v):
            return R("sca")                       # the zero tangent autodiff binds for an integer or a comparison
        if np.iscomplexobj(v.val):
            raise Refused(COMPLEX)                # (jnp.full(n, 1j): a literal is read before its instruction)
        x = float(np.asarray(v.val)) if np.ndim(v.val) == 0 else float(np.max(np.abs(v.val)))
        if x == 0.0 or np.isnan(x):
            return R("sca")                       # (an infinity is a sentinel, as -1e9 and finfo.min are: is_safeguard)
        raw, c = self.pair.lit.get((id(eqn), i), 0.0), self.pair.logs.get((id(eqn), i))   # (eqn None: an output)
        if c is not None:
            # c log n written as a number (np.log(n) folded when the program was traced): of order one, its log n kept
            r = R("sca", 0.0, 0.0)
            r.val, r.logn, r.nonneg = (float(v.val) if np.ndim(v.val) == 0 else None), (c, c), c > 0
            return r
        # a literal whose value changes with the size is read like a constant folded at trace time, to the
        # nearest 1/4 (L - 1 is L^1.10 between depths 8 and 16, an offset that is no power of the size)
        e = snap(raw, 4, np.inf) if np.isfinite(raw) else 0.0
        r = R("sca", e, e)
        r.nonneg = bool(np.all(np.asarray(v.val) > 0))
        r.val = float(v.val) if np.ndim(v.val) == 0 else None
        if e == 0.0 and is_safeguard(abs(x)):
            r.safe, r.small = True, abs(x) <= SAFE_SMALL      # a numerical safeguard (an epsilon, a sentinel): no term
        r.one = R("sca") if raw == 0.0 and np.all(np.asarray(v.val) == 1.0) else None    # exactly 1, at both sizes
        return r

    def wpos(self, var):
        """A variable's scaled axes, in array order (a matrix's value axes 0 and 1)."""
        return [i for i, e in enumerate(self.pair.axes(var)) if e > 1e-9]

    def wax(self, var):
        w = self.wpos(var)
        return w[0] if len(w) == 1 else (None if not w else w)

    def apply(self, eqn, ins):
        """One instruction on records (Interp._apply), a refusal located where the program wrote it (_locate)."""
        try:
            return self._apply(eqn, ins)
        except Refused as err:
            _locate(err, eqn, loop=eqn.primitive.name == "scan")
            raise

    def _apply(self, eqn, ins):
        """A call, a scan or a cond evaluates its body, and any other instruction goes to its rule (RULES) once its
        inputs are flattened and laid along its variables' axes, unless it makes no float (bookkeeping) or is a sum
        beside a numerical safeguard."""
        name = eqn.primitive.name
        given = ins
        if any(_isdt(getattr(v.aval, "dtype", np.float32), np.complexfloating) for v in eqn.outvars):
            raise Refused(COMPLEX)
        if name in CALLS:
            return self.call(eqn, ins)
        if name == "scan":
            return self.scan(eqn, ins)
        if name == "cond":
            return self.cond(eqn, ins)
        t = next((r for r in ins if r.table), None)
        if t is not None:
            mine = [r.table and r.cases is t.cases for r in ins]
            if name in ENTRYWISE and all(m or not r.table for m, r in zip(mine, ins)):
                # an instruction entry by entry on a table and values that are no table is each case's: 1 / base **
                # (arange(0, d, 2) / d) has an entry 1 whatever the base, and so have exp(-f), a floor max(f, c), c f
                # and Gemma's positions / base ** (arange(0, d, 2) / d), whose first entries are the positions
                per = [self.apply(eqn, [c if m else r for m, r in zip(mine, ins)]) for c in t.cases]
                return [table(*outs) for outs in zip(*per)]
            if name == "concatenate" and all(r.table or (r.kind == "sca" and not r.dep) for r in ins):
                # tables placed side by side (LLaMA's cat(freqs, freqs)): each entry one of every operand's cases
                return [table(*(c for r in ins for c in (r.cases if r.table else (r,))))]
            # any other instruction reads a table as one of its cases, whichever is largest (as an either's)
            ins = given = [_alias(r, table=False) if r.table else r for r in ins]
        if name == "integer_pow" and eqn.params["y"] == 1:
            # x ** 1 is x itself. Autodiff writes it for the derivative of x ** 2 (a squared loss's residual, an L2
            # penalty's lam w), where the program may have dropped the square's value (the loss at SAM's perturbed
            # point, differentiated and never evaluated), so its input is compared as that square's input is (a
            # user's own x ** 1 gets the same site)
            if MODE.terms:
                self.nonlinear(eqn, ins, [])
            return [ins[0]]
        if name in SAME and (len(ins) > 1 or (ins[0].kind == "stack" and is_float(eqn.outvars[0]))):
            # a value-preserving instruction over several operands (device_put or an optimization barrier of a tuple)
            # or over a stack (a scan's per-step outputs): each operand is its own output as it is, a stack a stack
            # (Interp.eval then has nothing to track)
            return list(ins)
        ins = self.flattened(name, ins)
        if name == "eigh":
            return self.eigh(eqn, ins)
        if any(r.kind in SPECTRAL for r in ins):
            return self.spectral(eqn, ins)
        outs = self.bookkeeping(eqn, ins)
        if outs is not None:
            return outs
        # a record follows its variable's shape: a scalar-kind value of a variable with one scaled axis (a constant or
        # mean-only vector) is a vector along it, a literal's value going with it
        ins = [self.relaid_vec(r, w) if (r.kind == "sca" and not is_lit(v) and isinstance(w := self.wax(v), int)) else r
               for r, v in zip(ins, eqn.invars)]
        # an operand the instruction itself broadcasts along axes of length 1 (lax's implicit broadcasting,
        # h[:, None] - h[None, :]) repeats its entries: another array, a copy (copied). An instruction that places its
        # operands' entries (a concatenation, a padding, an update) repeats none of them
        out_shape = _shape(eqn.outvars[0])
        ins = [self.copy(r, imap=_broadcast_map(_shape(v), out_shape)) if r.kind in ("vec", "sca", "mat")
               and not is_lit(v) and name not in PLACES and _repeated(_shape(v), out_shape) else r
               for r, v in zip(ins, eqn.invars)]
        out_wax = self.wax(eqn.outvars[0])
        if out_wax is None and any(r.wax == "slot" for r in ins):
            out_wax = "slot"                      # inside a scan over slots: every value is per slot
        if name in ("add", "sub", "add_any"):
            ops = [_as_number(r) for r in ins]
            if name == "sub" and ops[1].kind in ("vec", "sca", "mat"):
                ops[1] = self.negated(ops[1])     # a - b is a + (-b)
            by = {self.selects.get(r.uid) for r in ops}
            if len(by) == 1 and None not in by and len({len(r.cases or ()) for r in ops}) == 1:
                return [self.select_of_sums(ops, by.pop())]
            big = [r for r in ops if _sentinel(r)]
            if big and len(big) < len(ops):
                return [_alias(big[0])]           # a sentinel beside finite values is the sum: -inf + 1 is -inf
            live = [r for r in ops if not r.safe]
            if len(live) < len(ops) and any(float(r.top()) > NEG / 2 for r in live):
                # a numerical safeguard (a normalization's literal epsilon) is below every size: it
                # counts only where what it guards is zero
                ops = live
            return [joined(*ops, value_axes=_value_axes(out_wax))]
        rule = RULES.get(name)
        if rule is None:
            raise Refused(f"no rule for '{name}'")
        outs = getattr(self, rule)(eqn, ins, out_wax)
        if name in MOVED:
            outs = [self.copy(o, ins[0], moved=True, imap=m) for o, m in zip(outs, self.index_maps(eqn, ins))]
        elif name not in ARITH and not (name in SAME_ARRAY and _size(eqn.invars[0]) == _size(eqn.outvars[0])):
            maps = self.index_maps(eqn, ins) if name in ("transpose", "broadcast_in_dim") else [None] * len(outs)
            outs = [self.own(o, list(given) + list(ins), imap=m) for o, m in zip(outs, maps)]
        if name in PLACES:
            self.placed(eqn, given, outs)
        return outs

    def relaid_vec(self, r, w):
        """A scalar-kind record of a variable with a scaled axis as a vector along it, with the values the program fixes
        for it (a closed-over table of exponents along the width)."""
        out = relaid(r, w, "vec")
        if r.uid in self.concrete:
            self.concrete.setdefault(out.uid, self.concrete[r.uid])
        return out

    def value_of(self, var, rec):
        """A variable's value where the program fixes it, in its dtype and shape: a literal, a literal moved as integer
        bookkeeping, a constant it closes over (a lookup's table of positions) or arithmetic on such values
        (Interp.fold). None where the program computes it. A record a layout hands on keeps its entries' order (a
        transpose, a re-indexing or a reshape that reorders first copies it, Interp.own, Interp._rule_reshape), and a
        copy that repeats its source's entries (an operand the instruction broadcasts) is read through to its source."""
        if is_lit(var):
            return np.asarray(var.val)
        dtype = getattr(var.aval, "dtype", None)
        if rec.val is not None:
            # a broadcast integer literal stays an index (a scatter's)
            return np.broadcast_to(np.asarray(rec.val, dtype), _shape(var))
        while rec.uid not in self.concrete and rec.copy_of is not None and not rec.moved:
            rec = rec.copy_of
        if rec.uid in self.concrete:
            # a convert_element_type or a reshape hands its input's record on, with its values: an integer arange made
            # float (RoPE's arange(0, d, 2) / d) is the float table
            arr = self.concrete[rec.uid]
            return np.asarray(arr.reshape(_shape(var)), dtype) if arr.size == _size(var) else None
        if rec.kind in ("sca", "vec") and not rec.dep and float(rec.top()) <= NEG / 2:
            return np.zeros(_shape(var), dtype)   # an exact zero
        return None

    def index_maps(self, eqn, ins):
        """Where each entry of each output of a re-indexing (a reversal, a slice, a split, a transpose, a broadcast, a
        lookup by indices the program fixes) is in the first operand: the instruction itself on that operand's entry
        numbers, a flat array per output, -1 for an entry from elsewhere (a lookup's fill); None where an index is
        computed (a step counter's), so that no loop finds its carry's entries there (records.entries)."""
        shape = _shape(eqn.invars[0])
        args = [(np.arange(int(np.prod(shape)), dtype=np.int32) + 1).reshape(shape)]
        for v, r in zip(eqn.invars[1:], ins[1:]):
            a = self.value_of(v, r)
            if a is None:
                return [None] * len(eqn.outvars)
            args.append(a)
        outs = self.bound(eqn, args, numbered=(0,), nofill=True)
        if outs is None:
            return [None] * len(eqn.outvars)
        return [o.astype(np.int64).ravel() - 1 for o in outs]

    def placed(self, eqn, given, outs):
        """Where each entry of a placement (a concatenation, a padding, an update of a slice or of entries at indices
        the program fixes) comes from: the instruction on its operands' entry numbers, each tagged (operand + 1) *
        PLACED + entry and a padding's fill 0, on the output with the operands (records.entries). A scatter-add is a
        sum, its updates a copy placed where they land (Interp._rule_scatter)."""
        name = eqn.primitive.name
        data = {"concatenate": list(range(len(eqn.invars))), "pad": [0], "dynamic_update_slice": [0, 1],
                "scatter": [0, 2]}.get(name)
        if data is None or len(data) >= (1 << 31) // PLACED - 1 or any(_size(eqn.invars[i]) >= PLACED for i in data):
            return                                # more operands or entries than an int32 tag holds: no layout
        args = []
        for i, (v, r) in enumerate(zip(eqn.invars, given)):
            if i in data:
                shape = _shape(v)
                tags = (data.index(i) + 1) * PLACED + np.arange(int(np.prod(shape)))
                args.append(tags.reshape(shape).astype(np.int32))
            elif name == "pad":
                args.append(np.int32(0))
            else:
                a = self.value_of(v, r)
                if a is None:
                    return
                args.append(a)
        out = self.bound(eqn, args, numbered=data)
        if out is None:
            return
        tags = out[0].astype(np.int64).ravel()
        for o in outs:
            if o.kind in ("vec", "sca", "mat"):
                o.place = (tags, [given[i] for i in data])

    def copy(self, r, of=None, moved=False, imap=None):
        """records.copied, each copy keeping what the interpreter knows of its source by record: a product's operands
        where its entries stay in place, a maximum's, and a running scan's carry (a decay a select's case holds is still
        found, Loops.increment)."""
        made = {}
        out = copied(r, of, made, moved, imap)
        in_place = not moved and (imap is None or bool(np.all(np.diff(imap) >= 0)))
        for c in made.values():
            src = r if c is out else c.copy_of
            # (a re-indexed product is no product of the carry's entries, but a product of its operands re-indexed too)
            for known in (self.pairs, self.maxima, self.carrying) + ((self.operands,) if in_place else ()):
                if src.uid in known:
                    known[c.uid] = known[src.uid]
        return out

    def own(self, out, ins, imap=None):
        """out as a record of its own where the instruction made another array: a copy of the input whose record, or a
        summand of it, the rule returned, and a copy of out where it still names a negation (a layout op moving a
        negation's axis), since only arithmetic negates. A record is one array, so that no sum cancels it against the
        input's negation."""
        if out.kind not in ("vec", "sca", "mat"):
            return out
        mine = {id(t) for t in _items(out)} | {id(out)}
        for r in ins:
            if mine & ({id(r)} | {id(t) for t in _items(r)}):
                return self.copy(out, r, imap=imap)
        return self.copy(out, imap=imap) if out.neg_of is not None else out

    def hold(self, eqn, ins, outs):
        """Which of a loop step's variables hold one of its carries c linearly: u c + d c beside what does not hold it,
        u an exact number and d a part set by coefficients (its scale). Sums, differences, negations, copies, layouts,
        splits and calls pass it on (a call or a cond in and out: Interp.forward), a value that is one of several entry
        by entry (a select's cases, a cond's branches, a concatenation's pieces, a scatter's operand and updates) holds
        what each holds alike (_union), and products and quotients by a coefficient, a value made of hyperparameters,
        literals and step counts, scale it (_times). d of the variable that becomes the new carry is its decay where it
        moves with a hyperparameter (Loops.loop_rate): g + (1 - r) t (optax's momentum), t + g - r t, t + r (g - t)
        (PyTorch's lerp_), g + t / (1 + r) and where(isfinite(g), g + (1 - r) t, t) alike. A variable, not a record: a
        sum read as its leading summand's record (g in g + (1 - r) t) is still the sum, and the carry times a factor
        anywhere else (Lion's b1 m inside its sign) is not the new carry. Each evaluation sets every output's marks, an
        empty map where it holds none, so that a function called twice in a step (one jaxpr, its variables reused) keeps
        none of its first call's."""
        name, held = eqn.primitive.name, self.carry_scaled
        if name in CALLS or name in ("cond", "scan", "while"):
            return                                # (Interp.call and Interp.cond carry them in and out)
        of = lambda i: self.marks(eqn.invars[i], ins[i])      # the carries input i holds
        got = {}
        if name in ("add", "sub", "add_any"):
            got = _plus(of(0), of(1), -1.0 if name == "sub" else 1.0)
        elif name == "neg":
            got = {cu: (-u, d) for cu, (u, d) in of(0).items()}
        elif name in LAYOUT or name in ("pad", "split") or (
                name == "cumsum" and eqn.invars[0].aval.shape[eqn.params["axis"]] == 1):
            got = of(0)                           # (each of a split's pieces holds what the operand holds)
        elif name in ("select_n", "concatenate", "dynamic_update_slice", "scatter"):
            # the operands that are cases: all but a select's predicate, an update's indices
            cases = {"select_n": range(1, len(ins)), "dynamic_update_slice": (0, 1), "scatter": (0, 2)}
            got = _union([of(i) for i in cases.get(name, range(len(ins)))])
        elif name in ("scatter-add", "scatter_add"):
            got = _union([of(0), _plus(of(0), of(2))])    # each entry the operand's, or the operand's plus an update
        elif name in ("mul", "div") or (name == "dot_general" and any(not v.aval.shape for v in eqn.invars)):
            # (a dot_general with a scalar operand is a product: autodiff's derivative of vdot(p, p))
            for i in ((0,) if name == "div" else (0, 1)):
                f = ins[1 - i]
                if name == "mul" and _indicator(f):
                    # a mask of where something holds: where(m, c, 0), each entry the carry or none of it (a select)
                    got.update(of(i))
                    continue
                # a factor 1 + e near one whose e depends on nothing (1 - r mean(x^2), a rate times a statistic of the
                # data), or a coefficient: made of hyperparameters, literals and step counts (Terms._alone), not of the
                # data or the parameters, even those started at a constant (a weight-normalized layer's gain)
                near = f.one is not None and not f.one.dep
                if not near and (f.dep or any(f.uid in s for s in (self.ponly, self.dset, self.gauge_in))):
                    continue
                for cu, (u, d) in of(i).items():
                    times = _times(u, d, f, name == "div")
                    if times is not None:
                        got[cu] = times
        for k, v in enumerate(eqn.outvars):
            # an output that is one of the inputs' records (a decided select, a product by one) holds what it holds
            same = next((i for i, r in enumerate(ins) if k < len(outs) and outs[k] is r), None)
            held[v] = of(same) if same is not None else got if k == 0 or name == "split" else {}

    def marks(self, v, r):
        """The carries variable v holds (Interp.hold), r its record: a step's carry as it came holds itself once."""
        if is_lit(v):
            return {}
        return self.carry_scaled.get(v) or ({r.uid: (1.0, None)} if r.uid in self.step_carries else {})

    def forward(self, src, dst):
        """Each variable of dst holds the carries its variable of src holds (a call's arguments and results, a cond's
        operands, a copy), and none (an empty map) where src holds none, never what an earlier evaluation left."""
        for v, w in zip(src, dst):
            if not is_lit(w):
                self.carry_scaled[w] = {} if is_lit(v) else self.carry_scaled.get(v, {})

    def call(self, eqn, ins):
        """A called function's instructions are new instructions at each call (a layer applied twice is two layers):
        its sites and fresh terms are named by the call. A draw of jax.random's from a distribution symmetric about
        zero is a centered draw of order one, a function of its key (Interp.draw)."""
        drawn = self.draw(eqn, ins)
        if drawn is not None:
            return drawn
        j, consts = call_jaxpr(eqn)
        if not self.loops and any(r.uid in self.seeds for r in ins):
            self.stepped[id(j)] = self.stepped.get(id(j), 0) + 1   # (a training step jitted and called in Python)
        self.forward(eqn.invars, j.invars)
        with self.setting(path=self.path + (id(eqn),), calls=self.calls + (eqn,)):
            outs = self.eval(j, [self.constant(v, c) for v, c in zip(j.constvars, consts)], ins)
        self.forward(j.outvars, eqn.outvars)
        return outs

    def where_of(self, eqn):
        """Where the program wrote an instruction: its own line, or the line that calls the library function it is part
        of, climbing out through the calls, loops and conds around it as a refusal's location does (trace.at_call,
        _locate: of an instruction in a body, newer JAX keeps the frames inside the body alone), noted for the program
        (an instruction is read at every evaluation). "" for none."""
        key = (id(eqn), self.path)
        if key not in self.pair.lines:
            at = eqn
            for c in reversed(self.calls):        # innermost first
                if at_call(at, c):
                    at = c
            self.pair.lines[key] = _where(at) or _where(eqn)
        return self.pair.lines[key]

    def draw(self, eqn, ins):
        """jax.random's samplers of a distribution symmetric about zero (normal, Rademacher, Laplace, logistic, and a
        uniform over an interval symmetric about zero, which normal draws through) as what they are: a centered draw
        of order one, a function of its key (Interp.drawn), and a uniform over [-b, b] b times one. Their instructions
        would read the mean of order one that random bits read as floats have, which 2u - 1 cancels exactly where no
        rule subtracts. None for any other call, and for one with no inputs: the constants that partial evaluation
        splits off a sampler under jax.grad, beside the call that reads the key."""
        if not ins:
            return None
        name, half = eqn.params.get("name"), 0.0
        if name == "_uniform" and len(ins) == 3:
            if not _symmetric(ins[1], ins[2], _width_given(eqn)):
                return None
            half = ins[2].s                       # the interval's half-width (or width), n^-1/2 in a Kaiming uniform
        elif name not in CENTERED_DRAWS:
            return None
        outs = [self.drawn(eqn, ins, k, NEG) for k in range(len(eqn.outvars))]
        outs = [shifted(o, half) for o in outs] if half != 0.0 else outs
        # independent of everything else, as the data are: what the network computes from it is computed from the data,
        # where a fixed-size draw with no Gaussian of its own would read as a coefficient (a matrix is a random
        # constant)
        self.dset.update(o.uid for o in outs if o.kind != "mat")
        return outs

    def drawn(self, eqn, ins, k, m):
        """Output k of a draw from its key ins[0] (Interp.number numbers it): of order one with a mean at m (NEG where
        centered), independent of everything else, as the data are. A draw is a function of its key: one array wherever
        the same sampler reads keys of one number, at every step of a loop whose steps do not change the key, after the
        loop, in another function, and a new one at each step where they do; in a loop over a growing length each
        slot's own, laid along the slots (by its instruction, as a stacked input's slices are each slot's), and at each
        of the steady state's repeats, which stand for later steps (Loops.steady_state). A centered draw along two
        scaled axes is a matrix of its own, as a random constant is (Interp.constant). A centered draw along a growing
        axis is an origin of its own, one per array, labelled draw#k as a nonlinear instruction's output is
        (Terms.fresh) and known by its Gaussian (Interp.draws), which a learned change meets at a sum along that axis
        only incoherently where the two do not covary at any level (Terms.incoherent, Products.covaries). Along fixed
        axes alone it is data, which the learned change meets as it meets any input."""
        at = lambda start: tuple(c for c in self.path[start:] if type(c) is not tuple) + (id(eqn),)  # (steps: tuples)
        moves = [(at(loop.start) in loop.moving, loop) for loop in self.loops]
        grown = {mv for mv, loop in moves if loop.grows}
        if len(grown) > 1:
            raise Refused("a draw made afresh at each step of one loop over a growing length and the same at each step "
                          "of another around or inside it, whose slots no record tells apart")
        slot, aval, key = True in grown, eqn.outvars[k].aval, self.number_of(eqn.invars[0], ins[0])
        if slot:                                  # each slot's own, the same over the passes that read the body
            fixed = {loop.body for mv, loop in moves if not mv}
            ident = ("slot", id(eqn), tuple(c for c in self.path if type(c) is not tuple or c[1] not in fixed), k,
                     tuple((loop.scan, loop.repeats[0]) for mv, loop in moves if mv))
        else:
            ident = (eqn.params.get("name", eqn.primitive.name), aval.shape, str(aval.dtype), k, key,
                     tuple((loop.scan, loop.repeats[0]) for mv, loop in moves if mv and loop.repeats[0]))
        if ident not in self.zs:
            self.zs[ident] = Z(0.0)
        z = self.zs[ident]
        w, centered = self.wax(eqn.outvars[k]), m <= NEG / 2
        if isinstance(w, list):                   # (a draw with a mean is read as one value of order one)
            if centered and (len(w) > 2 or slot):
                raise Refused("a centered draw along more than two growing axes, or along two and drawn afresh at "
                              "each step of a loop over a growing length")
            return R("mat", name=f"draw:{z.key}", sig=0.0, src=tuple(w)) if centered else R("sca", 0.0, 0.0)
        if slot:
            z.slot, w = True, "slot" if w is None else w
        par = {frozenset([z]): 0.0} if centered else None   # odd in its own Gaussian, in a parity analysis too
        out = R("vec", 0.0, m, {z: (0.0, 0.0)}, wax=w, par=par) if w is not None else R("sca", 0.0, 0.0)
        if centered and MODE.terms and w is not None:
            self.fresh(eqn, [out], [], "draw", at=("draw",) + ident)   # one origin per array
            self.draws.add(z)
        return out

    def cond(self, eqn, ins):
        """One of lax.cond's branches runs: the one a guard takes (NovoGrad's first step against the rest), or else
        each, its instructions sites as a call's are, and an output is the join of the branches' outputs."""
        path, outs_by, marks = self.path, [], []
        taken = self.decided_case(ins[0])
        for k, br in enumerate(eqn.params["branches"]):
            if taken is not None and k != taken:
                continue
            self.forward(eqn.invars[1:], br.jaxpr.invars)
            with self.setting(path=path + (id(eqn), k), calls=self.calls + (eqn,)):
                outs_by.append(self.eval(br.jaxpr, [self.constant(v, c) for v, c in zip(br.jaxpr.constvars, br.consts)],
                                         ins[1:]))
            # (a branch that returns a carry as it came holds it once: the join below is a record of its own)
            marks.append([self.marks(w, o) for w, o in zip(br.jaxpr.outvars, outs_by[-1])])
        for i, v in enumerate(eqn.outvars):
            self.carry_scaled[v] = _union([m[i] for m in marks])
        # each output the branches' join (one branch's output, no sum of them), comparisons combined as comparisons
        outs = [[o[i] for o in outs_by] for i in range(len(outs_by[0]))]
        return [_combined("cond", o, o[0].wax) if len(o) > 1 and all(map(_indicator, o)) else either(*o) for o in outs]

    def flattened(self, name, ins):
        """The inputs as one record each: a stacked output read other than by a scan over it is every step's record
        at once, and an entrywise product with an initial matrix kept for a sum is a matrix again, except where an
        instruction keeps it whole or a product scales it by a constant."""
        ins = [either(*r.items) if r.kind == "stack" else r for r in ins]
        if name not in KEEPS_ENTRYWISE and not (name == "mul" and any(r.kind == "sca" and _det(r) for r in ins)):
            ins = [self.had_mat(r) if r.kind == "had" else r for r in ins]
        return ins

    def bookkeeping(self, eqn, ins):
        """The outputs of an instruction that makes no float, or that makes one from no float, where they need no rule:
        positions, random bits, comparisons moved or combined, and integer bookkeeping. None for any other."""
        name = eqn.primitive.name
        if name == "iota":
            # positions 0..n-1 along an axis of growing length n are of order n (the angles of RoPE
            # and of sinusoidal embeddings, the distances of ALiBi): a deterministic value of the
            # axis's scale
            e = float(self.pair.axes(eqn.outvars[0])[int(eqn.params.get("dimension", 0))])
            w = self.wax(eqn.outvars[0])
            return [R("vec", e, e, wax=w) if isinstance(w, int) else R("sca", e, e)]
        if name == "bitcast_convert_type" and is_float(eqn.outvars[0]) and not any(is_float(v) for v in eqn.invars):
            # random bits read as floats (a uniform draw: dropout's mask, sampled noise): a draw of order one with a
            # mean of order one
            return [self.drawn(eqn, ins, 0, 0.0)]
        if name == "is_finite" and ins[0].kind in ("vec", "sca"):
            # a finiteness flag holds wherever the value is a number, decided as x == x is (a NaN guard)
            return [R("pred", s=0.0, m=0.0, wax=ins[0].wax, outer=[(ins[0], None)], name="true")]
        if name in COMPARE or any(is_float(v) for v in eqn.outvars):
            return None
        preds = [r for r in ins if r.kind == "pred"]
        boolean = all(_isdt(getattr(v.aval, "dtype", np.float32), np.bool_) for v in eqn.outvars)
        wax = self.wax(eqn.outvars[0])
        if name in MOVES and len(preds) == 1:
            out = relaid(preds[0], wax)           # a comparison moved, broadcast, padded or gathered (mask[:, None])
            if name == "transpose" and out.side is not None and list(eqn.params["permutation"]) != sorted(
                    eqn.params["permutation"]):
                # its axes swapped, the values it compares lie along others: a record of its own (relaid hands a
                # transpose that keeps the axes' exponents the comparison's own record, which m.T must not mark)
                out = _alias(out, side="either")
            return [out]
        if preds and (name in MOVES or (name == "select_n" and boolean)):
            # comparisons concatenated or written by an update into each other, or one picked by another
            # (where(z > 0, x > 0, y > 0)): a step in all the values compared, as dense as the densest, unless a guard
            # picks
            k = self.decided_case(ins[0]) if name == "select_n" else None
            if k is not None:
                return [_alias(ins[1 + k])]
            out = _combined(name, preds, wax)
            names = {p.name for p in preds}
            if name in MOVES and len(preds) == len(ins) and len(names) == 1 and names <= {"true", "false"}:
                out.name = names.pop()            # decided comparisons placed side by side: decided as each is
            return [out]
        if name in ("reduce_and", "reduce_or") and len(preds) == 1 and preds[0].name in DECIDED:
            # all or any of a comparison decided entry by entry: decided as each entry is (all of isfinite(g) is
            # true, any of x == 0 for an x that is no exact zero false)
            return [_alias(relaid(preds[0], wax))]
        if name in LOGIC and ins and len(preds) == len(ins):
            out = self.logic(name, ins)
            if out is not None:
                return [out]
        if name in SAME and name != "convert_element_type":
            return None                           # a copy or a placement hands its operand on (a constant bool mask)
        # integer bookkeeping (a step counter, token ids, a finiteness flag), except positions (integers computed from
        # integers with a size, a size the program reads off a shape among them: optax's Muon scales its update by
        # sqrt(max(fan_in, fan_out))), a number computed from indicators (a count, sum(x > 0), a where of them) and a
        # sum of values the program fixes (a constant mask's count)
        positions = all(_isdt(getattr(v.aval, "dtype", np.bool_), np.integer) for v in eqn.outvars) \
            and any(r.kind in ("vec", "sca") and abs(float(r.s)) > 1e-9
                    and (_isdt(getattr(v.aval, "dtype", np.float32), np.integer) or _isdt(v.aval.dtype, np.bool_))
                    for r, v in zip(ins, eqn.invars))
        count = not boolean and name in COUNTS and any(
            _indicator(r) or (name in ("reduce_sum", "cumsum") and not r.dep and r.uid in self.concrete)
            for r in ins[:1 if name == "select_n" else None])
        return None if positions or count else [R("sca", 0.0, 0.0) for _ in eqn.outvars]

    def _div(self, eqn, a, b):
        if a.top() <= NEG / 2 or b.top() <= NEG / 2:
            # a zero numerator, or a quotient by a value that is exactly zero here (an injection
            # coefficient at 0): zero
            k = a if a.kind != "sca" else b
            return [R(k.kind if k.kind != "mat" else "sca", wax=k.wax if k.kind == "vec" else None)]
        if a.kind == "mat" and b.kind == "mat":
            # a quotient of matrices: the numerator at its scale over the denominator's, whether that is a size or
            # built from the numerator's own entries (Adam's sqrt(v) against m, a sign-like quotient)
            return [R("mat", src=(0, 1), oms=[self.as_om(a).shifted(-self.as_om(b).s)])]
        if b.kind == "mat":                       # a scalar or a vector over a matrix: 1/b entrywise
            return [shifted(self.func(b, y=-1.0), a.s)]
        if b.kind == "sca" or not b.dep:          # (a matrix too: shifted by the denominator's scale)
            return [self._as_kind(shifted(a, -b.s), b)]
        return [self.times(eqn, a, self.func(b, y=-1.0))]

    def logic(self, name, ins):
        """and, or, xor and not of comparisons. A decided operand settles the result or leaves the others (and with true
        is the others, with false is false, and or the reverse), and not flips one. Other comparisons ((x > 0) & (y >
        0)) combine into a step in all the values they compare, an and holding as often as its sparsest operand (a
        one-hot), an or or xor as its densest, and a not is the same step, almost everywhere (its threshold kept: ~(x >
        0) is x <= 0). Two comparisons that each hold densely and step along a growing axis can meet in a band of fixed
        width, at a vanishing fraction the records do not size, so their and is refused: two of positions
        (sliding-window attention's (j <= i) & (i - j < w)), or one value against two tables of thresholds that step
        along an axis (a B-spline's knot interval, t_g <= x < t_(g+1)). None for an xor with a decided comparison:
        integer bookkeeping."""
        if name in ("and", "or"):
            settles, neutral = ("false", "true") if name == "and" else ("true", "false")
            if any(r.name == settles for r in ins):
                return _alias(next(r for r in ins if r.name == settles))
            ins = [r for r in ins if r.name != neutral] or ins[:1]
            if len(ins) == 1:
                return _alias(ins[0])
        if name == "not" and ins[0].name in DECIDED:
            return _alias(ins[0], name="false" if ins[0].name == "true" else "true")
        if any(r.name is not None for r in ins):
            return None                           # an xor with a decided comparison: integer bookkeeping
        if name == "not":
            # where the comparison fails: almost everywhere, or as often as the one it negates holds
            p = ins[0]
            s, m = (p.neg_of.s, p.neg_of.m) if p.neg_of is not None else (0.0, 0.0)
            return _alias(p, s=s, m=m, neg_of=p, side={"below": "above", "above": "below"}.get(p.side, p.side))
        # of the comparisons that hold densely, those of positions (j <= i, i - j < w) and those of a value against
        # thresholds that step along an axis (x >= t_g for sorted knots t_g), each by the value it steps in and the side
        # of its threshold it holds on. A band bounds one value from either side, or positions on two values (j and
        # i - j: any two, a one-sided pair too, MATH.md §10). Bounds that do not step (a box, a clamp's derivative),
        # bounds from one side (a causal mask and a padding mask j < len_i), a mask by data (len_i > j) and the first k
        # positions (thin already) combine as steps do.
        dense = [r for r in ins if float(r.m) > -1e-9]
        positions = _sides([r for r in dense if not r.outer[0][0].dep and float(r.outer[0][0].s) > 1e-9])
        tables = _sides([r for r in dense if r.outer[0][0].dep and self.steps(r.outer[0][1])])
        both = lambda by: any({"below", "above"} <= ss for ss in by.values())
        if name == "and" and (len(positions) > 1 or both(positions) or both(tables)):
            raise Refused("an intersection of two comparisons that step along a growing axis from either side, by "
                          "positions or by sorted thresholds (a band: sliding-window attention, a B-spline's knot "
                          "interval), which holds at a vanishing fraction the calculus does not size")
        return _combined(name, ins, ins[0].wax)

    def steps(self, t):
        """Whether a comparison's threshold is a table the program fixes that steps along a growing axis: its values
        strictly monotone along the axis that grows with the size (knots over a growing grid, positions, two entries
        or more at the base size), where a table along a fixed axis (eight bins of a one-hot) is no band however it is
        sorted."""
        while t is not None and t.uid not in self.concrete and t.copy_of is not None:
            t = t.copy_of
        if t is None or t.dep or t.kind != "vec" or not isinstance(t.wax, int) or t.uid not in self.concrete:
            return False
        a = np.asarray(self.concrete[t.uid], np.float64)
        if a.ndim <= t.wax or a.shape[t.wax] < 2:
            return False
        d = np.diff(a, axis=t.wax)
        return bool(np.all(d > 0) or np.all(d < 0))

    def _rule_pass(self, eqn, ins, out_wax):
        out = relaid(ins[0], out_wax)
        return [self.negated(out) if eqn.primitive.name == "neg" else out]

    def negated(self, r):
        """-r: another value with r's scales, a record of its own linked to r (neg_of), so that where(x > 0, x, -x)
        has no part both cases hold, with what a sign changes negated or dropped (a literal's value, that it cannot be
        negative, that it is near 1, and the chain of sums r was, -(c + a) adding nothing to c). A sum is negated
        summand by summand, -(a + b) = (-a) + (-b), so that a moment still pairs each summand and a carry's decay
        -r (h - x) is still found."""
        # -(-x) of an x that cannot be negative cannot be either; any other negation can
        out = _alias(r, val=-r.val if r.val is not None else None, nonneg=r.neg_of is not None and r.neg_of.nonneg,
                     one=None, one_site=None, neg_of=r, ops=None, cases=None, table=False, copy_of=None, of=r.of or r,
                     logn=_scaled_logs(r.logn, -1.0))
        if r.summands is not None:
            out.summands = [self.negated(t) for t in r.summands]
        if r.uid in self.operands:
            self.operands[out.uid] = self.operands[r.uid]   # -(r c) is still the carry times a factor
        return out

    def _rule_transpose(self, eqn, ins, out_wax):
        r = ins[0]
        if r.kind == "mat":
            win, wout = self.wpos(eqn.invars[0]), self.wpos(eqn.outvars[0])
            if len(win) == 2 and len(wout) == 2 and eqn.params["permutation"][wout[0]] == win[1]:
                return [transposed(r)]            # its value axes swapped (a layout of its others keeps it: relaid)
        return [relaid(r, out_wax)]

    def _rule_broadcast_in_dim(self, eqn, ins, out_wax):
        r = ins[0]
        if isinstance(out_wax, list) and len(out_wax) == 2 and r.kind == "vec":
            # a vector spread over a matrix's two scaled axes (g[:, None] * V): it varies along
            # the output axis its own scaled axis lands on, and is constant along the other, also where it was spread
            # over them already and is laid out again (broadcast_to(z[:, None], (n, n))[None])
            wi = self.wpos(eqn.invars[0])
            ax = wi[0] if len(wi) == 1 else r.wax if isinstance(r.wax, int) else None
            if ax is not None:
                return [relaid(r, int(eqn.params["broadcast_dimensions"][ax]), "vec")]  # a plain int, as every axis is
        return [_moved(r, out_wax)]

    def _rule_reshape(self, eqn, ins, out_wax):
        r = ins[0]
        if r.kind == "mat":
            nw, win = len(self.wpos(eqn.outvars[0])), self.wpos(eqn.invars[0])
            dims = eqn.params.get("dimensions")
            if dims is not None and len(win) == 2 and list(dims).index(win[0]) > list(dims).index(win[1]):
                r = transposed(r)             # an F-order ravel (W.ravel(order="F")) ravels the transpose
            if nw not in (1, 2):
                raise Refused("a reshape of a matrix to no scaled axis")
            # raveled (vdot): the same matrix, both axes merged, and unraveled where a raveled one is laid out on two
            # scaled axes again (a raveled matrix reshaped back, unravel(0.5 * flat))
            return [r if nw == 2 and not r.flat else R("mat", name=r.name, sig=r.sig, src=r.src, outer=r.outer,
                                                       oms=r.oms, nsc=r.nsc, flat=nw == 1)]
        out = relaid(r, out_wax)
        # a reshape that reorders first (an F-order ravel) is another array, whose values Interp.fold gives
        return [_alias(out) if eqn.params.get("dimensions") is not None and out is r else out]

    def _rule_mul(self, eqn, ins, out_wax):
        if any(_sparse(r) for r in ins) and any(_varies(r) and not _sparse(r) for r in ins):
            # a one-hot over a growing axis times a value that varies (a cross-entropy over a growing number of
            # classes): its gradient puts spikes of order one over a background of 1/n, which one scale per entry
            # cannot tell apart (a constant times it, eps times an identity, stays a constant)
            raise Refused("a one-hot over a growing axis times a value (a cross-entropy over a growing number of "
                          "classes, a top-k mask)")
        outer = self.outer_of(eqn, *ins)
        if outer is not None:
            return [outer]
        out = self.times(eqn, *ins)
        for a, b in (ins, ins[::-1]):
            if a.val is not None and b.logn is not None and abs(float(a.s)) < 1e-9:
                # a constant times a logarithm, 0.5 log S (a literal that follows the size, log S / n, leaves a value
                # that the log n no longer leads)
                out.logn = _scaled_logs(b.logn, a.val)
        return [out]

    def _rule_atan2(self, eqn, ins, out_wax):
        # an angle, atan of the ratio: homogeneous of degree 0 in (y, x), which its site compares
        return [self.func(self._div(eqn, *ins)[0], transc=True, odd=True)]

    def _rule_div(self, eqn, ins, out_wax):
        out = self._div(eqn, *ins)
        if ins[0].logn is not None and ins[1].val and abs(float(ins[1].s)) < 1e-9:
            out[0].logn = _scaled_logs(ins[0].logn, 1.0 / ins[1].val)    # a logarithm over a constant, log S / 2
        return out

    def _rule_dot_general(self, eqn, ins, out_wax):
        (ca, cb), (ba, bb) = eqn.params["dimension_numbers"]
        ea, E = self.pair.axes(eqn.invars[0]), self.summed(eqn)
        # a comparison's output used as a number over axes that do not grow (a one-hot row over a fixed vocabulary,
        # one_hot(tok) @ emb) is an indicator of order one, with the compared value's dependences (over a growing
        # axis a one-hot row is one entry in n, so it stays refused)
        a, b = (_as_number(r) if E <= 1e-9 else r for r in ins)
        if any(r.kind in ("mat", "vec", "sca") and float(r.top()) <= NEG / 2 for r in (a, b)):
            # an exact zero (a tangent that is zero, an accumulator at its first step): the product is zero
            return [R("vec" if out_wax is not None else "sca", wax=out_wax)]
        # a matrix's batch axis (the block of a block-diagonal factor, as in Monarch) is not one of
        # its value axes: each block is its own matrix, matched with the same block of the vector
        for m, x, var, bm, cm in ((a, b, eqn.invars[0], ba, ca), (b, a, eqn.invars[1], bb, cb)):
            if m.kind == "mat" and x.kind == "vec":
                w = [i for i in self.wpos(var) if i not in bm]
                c = [i for i in cm if i in w]
                if len(c) != 1 or len(w) != 2:
                    raise Refused("a matrix contracted on no or both of its scaled axes with a vector")
                return [relaid(self.matvec(m, w.index(c[0]), x, E), out_wax)]
        if {a.kind, b.kind} <= {"vec", "sca"} and (a.kind == b.kind == "vec" or abs(E) > 1e-9):
            return [self.contract_vectors(eqn, a, b, E, ea, ba)]
        if a.kind == "sca" or b.kind == "sca":
            return [self.mul(a, b)]               # (a matrix times a scalar too: shifted by its scale)
        if a.kind == "mat" and b.kind == "mat" and (a.flat or b.flat):
            if not (a.flat and b.flat and len(ca) == 1):
                raise Refused("a raveled matrix against an unraveled one")
            return [self.matmat(a, b, (0, 1), (0, 1), [ea[ca[0]] / 2.0] * 2)]
        if a.kind == "mat" and b.kind == "mat":
            wa, wb = self.wpos(eqn.invars[0]), self.wpos(eqn.invars[1])
            if len(ba) == len(ca) == 1 and {ba[0], ca[0]} <= set(wa) and {bb[0], cb[0]} <= set(wb) \
                    and wa.index(ba[0]) == wb.index(bb[0]):
                # each row of A against the same row of B (einsum('ij,ij->i', W, W), a row norm): the sum over one
                # axis of their entrywise product, as sum(A * B, axis=1) reads it
                return [relaid(self.had_rowsum(a, b, wa.index(ca[0]), ea[ca[0]]), out_wax)]
            pairs = [(wa.index(i), wb.index(j)) for i, j in zip(ca, cb) if i in wa and j in wb]
            axv = [ea[i] for i in wa]
            return [self.matmat(a, b, tuple(p[0] for p in pairs), tuple(p[1] for p in pairs), axv)]
        raise Refused("this contraction")

    def contract_vectors(self, eqn, a, b, E, ea, ba):
        """Two vectors contracted, or a vector or scalar against one that does not vary along the contracted axis (a
        table, an adjacency or a mask the program closes over), whose sum over a scaled axis adds as well: a dot
        product over a growing axis, a sum over a shrinking one, an outer product (a gradient) or an entrywise
        product. ea: the first operand's axis exponents, ba: its batch axes."""
        outer = len(self.wpos(eqn.outvars[0])) - sum(1 for i in ba if ea[i] > 1e-9) == 2   # (per scaled batch axis)
        if E > 1e-9 and outer:
            # Σ_l u_il v_jl over a scaled spectator axis (a Kronecker factor's gradient): its
            # action on later inputs depends on how the columns of v relate to theirs through
            # the other factor, which one variable per vector cannot express
            raise Refused("a gradient summed over a scaled spectator axis (a Kronecker factor, whose gradient sums "
                          "over the other factor's index, MATH.md §10)")
        if E > 1e-9:
            return self.dot(a, b, E)
        if E < -1e-9:
            # a contraction over a shrinking axis (samples of a batch B -> 0): the sum over it of the product
            return self.shrink_sum(self.mul(a, b), E, self.wax(eqn.outvars[0]))
        return R("mat", src=(0, 1), outer=[(a, b)]) if outer else self.mul(a, b)   # (a gradient: sum_b g_b x_b^T)

    def _rule_conv_general_dilated(self, eqn, ins, out_wax):
        # a convolution over a fixed spatial window is, for scales, a product over the channel
        # axis: an activation against a kernel is a matrix-vector product that contracts the
        # input channels (the window only adds a fixed number of terms), and two activations
        # contracted over the batch and the window, the kernel's gradient, are an outer product
        # a fixed number of groups (a grouped convolution, its kernel's gradient over groups of the
        # batch) contracts each group's channels, whose count grows as all of them do: for scales the
        # same product. Groups that grow with the size (a depthwise convolution) contract a fixed count
        dn = eqn.params["dimension_numbers"]
        if max(abs(g) for g in self.pair.groups.get(id(eqn), (0.0, 0.0))) > 1e-9:
            raise Refused("a convolution whose number of groups grows with the size")
        a, b = ins
        E = self.summed(eqn)
        for m, x, var, spec in ((b, a, eqn.invars[1], dn.rhs_spec), (a, b, eqn.invars[0], dn.lhs_spec)):
            if m.kind == "mat" and x.kind == "vec":
                w = self.wpos(var)
                if spec[1] not in w:
                    raise Refused("a kernel contracted on an unscaled axis")
                return [relaid(self.matvec(m, w.index(spec[1]), x, E), out_wax)]
        if a.kind == "sca" or b.kind == "sca":
            # a fixed number of channels (the data, or a kernel with one scaled axis)
            return [relaid(self.mul(a, b), out_wax)]           # (a matrix keeps its own axes)
        if a.kind == "vec" and b.kind == "vec":
            if E > 1e-9:
                return [relaid(self.dot(a, b, E), out_wax)]
            if abs(E) < 1e-9 and len(self.wpos(eqn.outvars[0])) == 2:
                # the scaled axis of lhs lands at the output's batch position, rhs's at its feature
                u, v = (a, b) if dn.out_spec[0] < dn.out_spec[1] else (b, a)
                return [R("mat", src=(0, 1), outer=[(u, v)])]
            if abs(E) < 1e-9:
                return [relaid(self.mul(a, b), out_wax)]
        raise Refused("this convolution")

    def _rule_reduce_sum(self, eqn, ins, out_wax):
        P = eqn.params
        r = _as_number(ins[0])
        ax, E = self.pair.axes(eqn.invars[0]), self.summed(eqn)
        w = self.wpos(eqn.invars[0])
        axv = [ax[i] for i in w]
        if r.kind == "had":
            A, B = r.outer[0]
            summed = [i for i in P["axes"] if ax[i] > 1e-9]
            if len(summed) == 2:
                return [self.matmat(A, B, (0, 1), (0, 1), axv)]
            if len(summed) == 1 and len(w) == 2:
                return [relaid(self.had_rowsum(A, B, w.index(summed[0]), ax[summed[0]]), out_wax)]
            raise Refused("a partial sum of an elementwise matrix product")
        if r.kind == "mat":
            axes = [w.index(i) for i in P["axes"] if i in w]
            if not axes:
                raise Refused(f"a matrix summed over axes {tuple(P['axes'])}, neither of its two width axes (as "
                              "per-sample gradients taken under vmap are summed over the samples)")
            if r.flat and len(w) == 1:
                axes, axv = [0, 1], [axv[0] / 2.0] * 2      # raveled: both axes, as a raveled vdot splits them
            return [self.mat_sum(r, axes, axv)]
        if r.kind in ("vec", "sca") and E > 1e-9:
            return [self.reduce_width(r, E)]          # a scalar does not vary along the axis: n copies
        if E < -1e-9:
            return [self.shrink_sum(r, E, out_wax)]
        if r.wax == "slot":
            return [r]                        # a sum over fixed axes, per slot
        out = R(r.kind if out_wax is not None else "sca", r.s, r.m, r.dep, wax=out_wax)
        if r.logn is not None:                # k logarithms added hold k times their log n (a mean divides it again)
            out.logn = _scaled_logs(r.logn, int(np.prod([eqn.invars[0].aval.shape[i] for i in P["axes"]])))
        return [out]

    def _rule_compare(self, eqn, ins, out_wax):
        """A comparison: a predicate that steps in the compared value (_step), thin where it holds at a vanishing
        fraction of positions (_thin), and decided where a typical step or an exact zero decides it (_decided)."""
        name = eqn.primitive.name
        if eqn.invars[0] is eqn.invars[1] and not is_lit(eqn.invars[0]):
            # a value against itself (jnp.isnan's x != x): decided wherever the value is a number
            return [R("pred", s=0.0, m=0.0, wax=ins[0].wax, outer=[(ins[0], None)],
                      name="true" if name in ("eq", "le", "ge") else "false")]
        u, other, uvar, op = self._oriented(eqn, ins)
        out, v = self._step(ins, u, other)
        out.side = {"lt": "below", "le": "below", "gt": "above", "ge": "above"}.get(op)
        out = self._thin(eqn, ins, out, u, other, uvar, op)
        out.name = self._decided(eqn, ins, u, other, uvar, op, v)
        return [out]

    @staticmethod
    def _oriented(eqn, ins):
        """The comparison as u op other, the compared value u on the left: the operand that varies (has dependences or
        an axis) against a constant (jnp.less(1.0, x) is x > 1.0), and anything but an exact zero or a small safeguard.
        Returns u, other, u's variable and op."""
        name = eqn.primitive.name
        varies = lambda r: bool(r.dep) or r.kind != "sca"
        if _small(ins[0]) or (not varies(ins[0]) and varies(ins[1])):
            return ins[1], ins[0], eqn.invars[1], {"le": "ge", "ge": "le", "lt": "gt", "gt": "lt"}.get(name, name)
        return ins[0], ins[1], eqn.invars[0], name

    def _step(self, ins, u, other):
        """The predicate as a unit step: in u, or in the difference of two values that both vary (x > y is x - y > 0),
        with the threshold it remembers for a select of literals about zero (zero for a small safeguard, taken in its
        limit). Homogeneous of degree zero as sign is: v's dependences over v's own scale (a change of v by its size
        moves it by order one), and in a depth analysis the parity of 1/2 + sign(v)/2. Returns the predicate and v,
        what it steps in."""
        both = all(r.kind in ("vec", "sca") and r.dep and float(r.top()) > NEG / 2 and not r.small for r in ins)
        v = either(*ins) if both else u
        out = R("pred", s=0.0, m=0.0, wax=u.wax, outer=[(v, R("sca") if _small(other) or both else other)])
        if v.kind in ("vec", "sca"):
            step = self.func(v, y=0.0)
            out.dep, out.par = step.dep, step.par
        else:
            out.dep = dict(v.dep)
        return out, v

    @staticmethod
    def _thin(eqn, ins, out, u, other, uvar, op):
        """As a number, the indicator of where a comparison holds is of order one with a mean there, except at a
        vanishing fraction: an equality with integer positions along a growing axis (one_hot(tok, V) over a growing V)
        holds at one position in n^e, rms n^(-e/2) and mean n^-e, and positions below a bound of lower scale
        (arange(n) < 4, the first k keys) at k of them, density n^(c - e). Their negations (an inequality, positions
        above the bound) hold almost everywhere and fail there, which the comparison they negate records (neg_of)."""
        name = eqn.primitive.name
        integer = lambda var: _isdt(getattr(var.aval, "dtype", np.float32), np.integer)
        spans = [float(r.s) for r, var in zip(ins, eqn.invars)
                 if r.kind in ("vec", "sca") and not r.dep and float(r.s) > 1e-9 and integer(var)]
        density = None
        if name in ("eq", "ne") and spans:
            density = -max(spans)
        elif op in ("lt", "le", "gt", "ge") and u.nonneg and not u.dep and isinstance(u.wax, int) and integer(uvar) \
                and other.kind in ("vec", "sca") and not other.dep and float(u.s) - max(float(other.s), 0.0) > 1e-9:
            density = max(float(other.s), 0.0) - float(u.s)
        if density is None:
            return out
        thin = _alias(out, s=density / 2, m=density)
        if name == "eq" or op in ("lt", "le"):
            return thin
        out.neg_of = thin
        return out

    @staticmethod
    def _decided(eqn, ins, u, other, uvar, op, v):
        """The case a comparison takes in its limit, "true" or "false", or None where it varies:
          against a sentinel (a value above every size that the program fixes, read in its limit, optax's safe
            count's max_int32), the value on the side its sign gives, and never equal to it;
          a value that depends on nothing and that a loop of growing length steps through (its step counter, optax's
            count, or a schedule of it, RAdam's rho_t), or one that cannot be negative, against a literal it outgrows:
            far above it at a typical step, so the branch only the first steps take is a safeguard's (ADOPT's,
            NovoGrad's and RAdam's first steps). A centered sum's sign is no such comparison;
          u against zero (a small safeguard, optax's min_rms = 1e-3, taken in its limit): a guard against an exact
            zero where it is one (u <= 0 for a value that cannot be negative, a norm, is u == 0), decided by whether u
            is one, its other branch counting only where u is exactly zero."""
        fl = is_float(uvar)
        threshold = eqn.invars[0 if u is not ins[0] else 1]
        sign = _sentinel(other)
        if sign and u is not other and not u.safe and v.kind in ("vec", "sca", "mat"):
            # never equal to a sentinel, and every value on the side of it that its sign gives, a matrix's too
            if op in ("eq", "ne"):
                return "true" if op == "ne" else "false"
            return "true" if (sign > 0) == (op in ("lt", "le")) else "false"
        if not u.dep and u is not other and is_lit(threshold) and not other.safe \
                and (u.wax == "slot" and other.s <= 1e-9 if not fl else
                     u.s > other.s + 1e-9 and (u.wax == "slot" or u.nonneg)):
            return "true" if op in ("ne", "gt", "ge") else "false"
        if fl and _small(other) and u is not other:
            eq = op == "eq" or (op == "le" and u.nonneg)
            if eq or op == "ne" or (op == "gt" and u.nonneg):
                return "true" if (float(u.top()) <= NEG / 2) == eq else "false"
        return None

    @staticmethod
    def decided_case(pred):
        """The case a decided comparison takes, 0 (false) or 1 (true), None for any other predicate."""
        return int(pred.name == "true") if pred.kind == "pred" and pred.name in DECIDED else None

    def _rule_select_n(self, eqn, ins, out_wax):
        """A select, read in the first of these that applies (MATH.md §4): refused where a sparse indicator over a
        growing axis selects a value that varies; the case a decided comparison takes; c times the indicator for a
        literal c against an exact zero; an exact zero where every case is one; one of its cases where it selects by
        an integer or a flag table or between matrices (either); v sign(u) for v and its negation by u's sign
        (_select_signed); alternatives where a running loop's carry is in a case and the step has no Gaussian; else
        what every case holds plus each case's rest times its step."""
        pred, cases = ins[0], [_as_number(r) for r in ins[1:]]
        # the steps the cases are taken where, 1 - 1(p) and 1(p) (select_n's order), the first holding where the
        # comparison it negates holds (a not, an != of positions), else almost everywhere
        neg = pred.neg_of if pred.kind == "pred" else None
        if any(_sparse(p) and _varies(b) for p, b in zip((neg, pred), cases) if p is not None):
            raise Refused("a select of a value that varies where a sparse indicator over a growing axis holds (a "
                          "one-hot, a top-k mask, a diagonal or trace, the positions below a fixed bound)")
        k = self.decided_case(pred) if len(ins) == 3 else None
        if k is not None:
            # a decided comparison (a typical step's, or a guard against an exact zero, optax's where(norm == 0, 1,
            # ratio), whose branch counts only where the value is one): the select is the case it takes, the same array
            # of values, so it shares that case's record (a loop's carry passes through, a value less itself is zero)
            return [ins[1 + k]]
        if _indicator(pred) and len(cases) == 2 and cases[0].kind != "mat" and float(cases[0].s) <= NEG / 2 \
                and cases[1].val is not None and abs(float(cases[1].s)) < 1e-9:
            # where(p, c, 0) for a literal c: c times p's indicator, a comparison used as a number as p.astype(float)
            # is (a one-hot written with where is as sparse as jax.nn.one_hot's)
            return [_alias(relaid(pred, out_wax))]
        live = [b for b in cases if b.kind == "mat" or float(b.s) > NEG / 2]
        if not live:
            return [R("sca")]
        if not (pred.kind == "pred" and pred.outer) or any(b.kind == "mat" for b in live):
            # by an integer or a flag table, or of matrices: one of the cases, never 1 + d, an exact zero among them (a
            # reset to zero that a loop reads as one)
            out = either(*[b if b.kind == "mat" or float(b.s) > NEG / 2 else R("sca") for b in cases],
                         value_axes=_value_axes(out_wax))
            self.selects[out.uid] = pred.uid
            return [out]
        u, thr = pred.outer[0]
        laid = lambda r: relaid(r, out_wax, "vec") if r.kind == "sca" and out_wax is not None else r
        # what every case holds is no part of the select, where(p, c + a, c + b) = c + where(p, a, b) exactly: a summand
        # of every case (a skipped update where(m, p - lr u, p), a masked recurrence where(t < len, h + x, h), whose
        # carry passes through), and the 1 of cases that are all 1 + d (where(x > 0, exp(-x), 1))
        ones = all(b.one is not None for b in cases)
        sums = [(b.one if ones else b) for b in cases]
        common, rests = _shared([b.summands if b.summands is not None else [b] for b in sums])
        if not ones and pred.name is None and _small(thr) and u.kind in ("vec", "sca") and len(cases) == 2:
            out = self._select_signed(u, cases, common, rests)
            if out is not None:
                return [laid(out)]
        # the rest of a select is its cases times their steps, where(p, a, b) = a 1(p) + b (1 - 1(p)): each case where
        # it is taken, with the step's dependences times the case's size (select(u > 0, u, 0), a ReLU, has the mean and
        # the mean slope of u's component along its own step, and select(u > 0, g, 0), its backward for a g independent
        # of u, neither). A step that depends on no Gaussian (a counter's, a causal or length mask's) leaves its case as
        # it is: a counter's safe increment, where(count < max, count + 1, max), stays the carry plus one, exact where
        # the step holds almost everywhere (a loop's carry it keeps where another case replaces it is refused)
        holds = _as_number(pred)                 # where case 1 is taken, and where case 0 is
        fails = _as_number(neg) if neg is not None else R(holds.kind, 0.0, 0.0, holds.dep, wax=holds.wax, par=holds.par)
        if not holds.dep and float(holds.s) > -1e-9 and not ones and self.carrying_records:
            if any(self.pure(t, c) for rest in rests for t in rest for c in self.carrying_records):
                # a running loop's carry and nothing else in some case of a select by a step with no Gaussian (a
                # position's, a flag table's): alternatives, which the loop reads case by case (Loops.split), beside
                # what every case holds
                alts = [rest[0] if len(rest) == 1 else (joined(*rest) if rest else R("sca")) for rest in rests]
                out = laid(either(*alts) if not common else joined(*common, either(*alts)))
                if not common:
                    self.selects[out.uid] = pred.uid
                return [out]
        parts = []
        for rest, st in zip(rests, (fails, holds)):
            for t in rest:
                # each summand times its step, an elementwise product, so that a decay a case adds to a carry, (1 - r) m
                # = m - r m, stays a decay where the case is taken
                if not st.dep and float(st.s) > -1e-9:
                    # t where it is taken: another array, its entries in place, a carry's still
                    parts.append(self.copy(t, imap=np.arange(_size(eqn.outvars[0]))))
                else:
                    parts.append(self.mul(t, st))
                    self.operands[parts[-1].uid] = (t, st)
        d = joined(*(common + parts)) if common or parts else R("sca")
        out = _alias(joined(R("sca", 0.0, 0.0), d) if ones else d, terms=None, one=None, one_site=None)
        # a literal's value only where every case is that literal (a mask's bias, where(m, 0, -1e9), is no sentinel)
        out.val = cases[0].val if all(b.val == cases[0].val for b in cases) else None
        out.logn = _either_logs(cases)            # one case in each entry: the larger log n its cases hold
        if ones:                                  # 1 + d stays 1 + d, near one as each of its cases is
            out.one, out.one_site = d, tuple(k for b in cases for k in (b.one_site or ()))
        return [laid(out)]

    def _select_signed(self, u, cases, common, rests):
        """A select by u > 0 between v and -v (a value and its negation, or literals c and -c), beside what both cases
        hold: v sign(u), odd in u, and |u| where v is u (where(u > 0, u, -u)), whose two parts' means cancel exactly,
        which the steps' products would not see. None for any other select."""
        if _opposite(*cases):
            base, b = [], cases[1]                # where(u > 0, h, -h), h a sum as much as a leaf
        elif len(rests) == 2 and all(len(r) == 1 for r in rests) and _opposite(rests[0][0], rests[1][0]):
            base, b = common, rests[1][0]
        else:
            return None
        v = u if b.neg_of is u else b
        part = self.func(u, y=1.0, even=True) if v is u else self.mul(v, self.func(u, y=0.0, odd=True))
        return _alias(joined(*base, part) if base else part, terms=None, one=None, one_site=None)

    def select_of_sums(self, ops, by):
        """Selects by one predicate added, where(p, a, b) + where(p, c, d): the select of the case-wise sums, where(p,
        a + c, b + d), exactly (autodiff's backward of a select sums one select of the cotangent per case), and the sum
        itself where every case's is the same record (where(p, 0, g) + where(p, g, 0) is g)."""
        sums = [joined(*cs) for cs in zip(*(r.cases for r in ops))]
        if all(t is sums[0] for t in sums):
            return sums[0]
        out = either(*sums)
        self.selects[out.uid] = by
        return out

    def _rule_transcendental(self, eqn, ins, out_wax):
        name, u = eqn.primitive.name, ins[0]
        if name == "log":
            # the logarithm is scale-free, log(n^s c) = s log n + log c, of order one with its slope 1/u, but
            # log(1 + d) of a small d (a value known as 1 + d) is log1p(d)
            d = u.one
            if d is not None and u.kind in ("vec", "sca") and float(d.top()) < 0:
                return [self.vanishing(d)]
            out = self.func(u, y=0.0)
            out.logn = (u.top(), u.top())         # its s log n (R.logn), which an exponential of it restores
            return [out]
        # odd ones (tanh, erf, atan, sinh, asinh, sin, tan, erf_inv) give a mean-zero output to a mean-zero input. A
        # small input gives the linear term, plus phi(0) where that is not zero (exp(u) = 1 + u + ..., cos(u) =
        # 1 - u^2/2), a constant of order 1
        if name in VANISHING:
            out = self.vanishing(u)
        else:
            out = self.func(u, transc=True, odd=name in ODD, even=name in EVEN)
            if name in UNIT_AT_ZERO and out.kind in ("vec", "sca"):
                out.s, out.m = max(out.s, 0.0), max(out.m, 0.0)
            elif name in UNIT_AT_ZERO and out.kind == "mat":
                # phi(0) in every entry of a matrix: a constant matrix beside the rest
                out.oms.append(OM(0.0, 0.0, 0.0))
        if u.logn is not None and max(abs(c) for c in u.logn) > 1e-9 and name in LOG_RATES:
            # phi(x + c log n), the logarithm's log n read at order one in u: phi(t) ~ e^(a t) where t grows and
            # e^(b t) where it falls, so the value at order one times n^(a c) or n^(b c) (e^(x + c log n) = n^c e^x),
            # its largest entry's at an end of the range of c (every phi here is e^ of a convex or monotone rate)
            a, b = LOG_RATES[name]
            out = shifted(out, max((a if c > 0 else b) * c for c in u.logn))
        return [out]

    def vanishing(self, u):
        """phi(u) for a phi with phi(0) = 0 that is not odd (expm1, log1p): its linear term, u's, and a mean from u's
        own and from its quadratic term, phi''(0) u^2 / 2, of twice u's scale where u is small."""
        out = self.func(u, transc=True)
        if out.kind in ("vec", "sca") and float(u.s) < 0:
            out.m = max(u.m, 2.0 * u.s)
            if out.par is not None:               # no phi(0): the part even in everything is u's and the square's
                out.par[frozenset()] = out.m
        return out

    def _rule_max(self, eqn, ins, out_wax, name=None):
        """A maximum or a minimum (name, else the instruction's: Products.apply_max), a bound taken in its limit
        (sentinel_bound) first."""
        name = name or eqn.primitive.name
        clamp = self.symmetric_clamp(ins) if name == "min" else None
        if clamp is not None:
            # min(max(x, -c), c), jnp.clip's symmetric clip, is odd in x: it adds no mean of its own (the two
            # halves' one-sided means cancel) and saturates at c where x is larger
            x, c = clamp
            out = self.func(x, y=1.0, odd=True)
            return [shifted(out, c.s - x.s) if c.s < x.s else out]
        bound = self.sentinel_bound(ins, 1 if name == "max" else -1, out_wax)
        if bound is not None:
            return bound
        out = self.apply_max(ins, name)
        if name == "max":
            self.maxima[out[0].uid] = (ins[0], ins[1])
        return out

    def _rule_clamp(self, eqn, ins, out_wax):
        # lax.clamp(lo, x, hi): min(max(x, lo), hi), read as those two are (odd where the bounds are a literal and its
        # negation, a bound that is a sentinel or a safeguard taken in its limit: lax.clamp(0, x, inf) is relu(x))
        lo, x, hi = ins
        return self._rule_max(eqn, [self._rule_max(eqn, [x, lo], out_wax, "max")[0], hi], out_wax, "min")

    def sentinel_bound(self, ins, side, out_wax):
        """A maximum (side 1) or a minimum (side -1) of a value and a bound taken in its limit, else None: a numerical
        safeguard under a value that cannot be negative (optax's max(rms(p), 1e-3)) and a sentinel on the other side
        (max(x, -1e9), jnp.clip(v, 0, 1e9)'s ceiling) are never reached, and the output is the value itself (the
        same array, which the terms read as no instruction), while a sentinel on the same side (max(x, 1e9)) is
        always reached, and the output is the bound. A sentinel never reached leaves an exact zero an exact zero, and
        a safeguard floor is the output where the value is an exact zero (max(0, 1e-3) is the floor)."""
        if sum(r.safe for r in ins) != 1:
            return None
        x, bound = (ins[0], ins[1]) if ins[1].safe else (ins[1], ins[0])
        if _sentinel(bound) == -side or (side > 0 and bound.small and x.nonneg and float(x.top()) > NEG / 2):
            return [x]
        if _sentinel(bound) == side:
            along = bound.kind == "sca" and isinstance(out_wax, int)
            return [_alias(relaid(bound, out_wax, "vec") if along else bound)]
        return None

    def _rule_round(self, eqn, ins, out_wax):
        # the nearest integer (round, odd), or the one below or above: of a value of order one or more, the value
        # (round odd, floor and ceil with a mean of order one, floor(x) = x - 1/2 on average), and of a small value
        # zero (round) or order one, a step at zero (floor(x) = -1 where x < 0)
        x = ins[0]
        if x.kind == "mat":
            raise Refused("a rounding of a matrix")
        if eqn.primitive.name == "round":
            return [self.func(x, y=1.0, odd=True) if float(x.s) > -1e-9 else R(x.kind, wax=x.wax)]
        if float(x.s) < -1e-9:
            return [self.func(x, y=0.0)]          # a step at zero, of order one with a mean (floor(x) = -1 below it)
        return [R(x.kind, x.s, max(x.m, 0.0), x.dep, wax=x.wax)]

    def _rule_rem(self, eqn, ins, out_wax):
        # a remainder by a divisor of fixed size (t % m, a periodic schedule of a step counter or of a position):
        # bounded by the divisor, so of order one and deterministic, and no counter outgrows it, so that a comparison
        # with it stays a step taken at a fraction of the steps
        a, b = ins
        if a.dep or b.dep or a.kind == "mat" or b.kind == "mat" or float(b.top()) > 1e-9:
            raise Refused("a remainder of a varying value, or by a divisor that grows")
        return [R("vec", 0.0, 0.0, wax=out_wax) if isinstance(out_wax, int) else R("sca", 0.0, 0.0)]

    def _rule_sort(self, eqn, ins, out_wax):
        # a sort orders the entries along its axis, and an entry's mean then depends on its position (the largest
        # ones' is positive, the median's zero), which one record per value cannot hold: a slice of the sorted values
        # or a fixed position of them would read the unsorted, centered record
        raise Refused("a sort (an entry's mean depends on its position among the sorted values)")

    def symmetric_clamp(self, ins):
        """(x, c) where min's operands are max(x, -c) and c: the lower bound the negation of the upper (neg_of) or
        literals of opposite value. None otherwise."""
        for m, c in ((ins[0], ins[1]), (ins[1], ins[0])):
            pair = self.maxima.get(m.uid)
            if pair is None or c.dep or c.kind not in ("sca", "vec"):
                continue                          # a bound that depends on nothing (a per-step schedule too)
            for lo, x in (pair, pair[::-1]):
                if lo.neg_of is c or (c.val is not None and c.val > 0 and lo.val == -c.val):
                    return x, c
        return None

    def power(self, x, y):
        """x ** y for a literal y (odd or even where it is an integer, W ** 2 of a matrix W * W), 1 for y = 0."""
        if y == 0:
            return self.const(1.0)
        if y == 2 and x.kind == "mat" and x.name is not None:
            return self.mul(x, x)                   # W ** 2, a matrix entrywise: W * W, kept for a sum
        return self.func(x, y=float(y), odd=(y % 2 == 1), even=(y % 2 == 0))

    def _rule_homogeneous(self, eqn, ins, out_wax):
        """sqrt, rsqrt, cbrt (MADGRAD's), abs and sign: homogeneous of their degree, odd or even as prims says."""
        name = eqn.primitive.name
        return [self.func(ins[0], y=HOMOGENEOUS[name], odd=name in ODD, even=name in EVEN)]

    def literal_exponent(self, eqn, ins):
        """y of an elementwise power x ** y with a literal y, else None: integer_pow's, pow's where y is a literal
        scalar or arithmetic of literals (autodiff writes the derivative of x ** 3.0 with pow(x, 3.0 - 1.0)), and the
        degree of square, sqrt, rsqrt, cbrt and abs (|1 + d| = 1 + d), the logarithm's 0 (prims.POWER)."""
        name = eqn.primitive.name
        if name == "integer_pow":
            return float(eqn.params["y"])
        if name == "pow":
            val = getattr(eqn.invars[1], "val", None)
            return float(val) if val is not None and np.ndim(val) == 0 else ins[1].val
        return POWER.get(name)

    def _rule_pow(self, eqn, ins, out_wax):
        if self._compounding(eqn, ins):
            # (1 + d) ** t with t a count (a bias correction's step count, positions along a growing axis, a literal
            # that grows with the size, an integer exponent that does, (1 - a / n) ** n): a step counter is integer
            # bookkeeping, of order one as a record, whose count in a loop of growing length is the loop's length
            return self.compounded(eqn, ins[0].one, self._growth(eqn, ins) if eqn.primitive.name != "pow" else
                                   ins[1].s if float(ins[1].s) > 1e-9 else self.slot_length)
        # x ** p with exponents the program fixes, an integer, a literal (x ** 3.0 is x ** 3: odd or even as the integer
        # is) or a table (RoPE's base ** (-arange(0, d, 2) / d), polynomial features x ** arange(k), a matrix's entries
        # squared by an array of 2s), whose entries move by different powers of x: the smallest and the largest exponent
        # of each kind, even, odd and neither, give every entry's scale and mean between them. Of a scalar or a vector a
        # table is a family of values that instructions entry by entry act on one by one (records.table)
        y = self.literal_exponent(eqn, ins)
        p = [y] if y is not None else self.value_of(eqn.invars[1], ins[1])
        p = None if p is None else np.unique(np.asarray(p, float))
        if p is not None and p.size and np.all(np.isfinite(p)) and (y is not None or ins[0].val is None):
            ends = sorted({e for k in (p[p % 2 == 0], p[p % 2 == 1], p[p % 1 != 0]) if k.size
                           for e in (float(k.min()), float(k.max()))})
            parts = [self.power(ins[0], e) for e in ends]
            return [parts[0] if len(parts) == 1 else table(*parts) if ins[0].kind in ("sca", "vec") else
                    either(*parts)]
        # x ** p with a traced p (a learned exponent, GeM pooling's): homogeneous of degree p, read at degree one, no
        # Taylor series at 0 (x ** p vanishes there)
        return [self.func(ins[0])]

    def compounded(self, eqn, d, count):
        """(1 + d) ** t for a count t of size n^count: exp(t d), whose input t d receives its own scale as a loop's
        decay r T does (no decay where d is an exact zero, 1 ** n), a factor of order one, with a mean, that varies
        with d as an exponential of t d does ((1 - w / n) ** n is exp(-w))."""
        if float(d.top()) > NEG / 2:
            self.decays.append((d.top() + count, self.where_of(eqn)))
        if not d.dep:
            return [R("sca", 0.0, 0.0)]
        out = self.func(shifted(d, count), transc=True)
        if out.kind in ("vec", "sca"):
            out.s, out.m = max(out.s, 0.0), max(out.m, 0.0)     # exp's 1, as an exponential reads it
        return [out]

    def _rule_scatter(self, eqn, ins, out_wax):
        name = eqn.primitive.name
        # the transpose of a lookup: the updates land in the table's rows; positions along a
        # scaled axis the table does not have (a context of S tokens into a fixed table) are summed
        upd = ins[2]
        ua, oa = self.pair.axes(eqn.invars[2]), self.pair.axes(eqn.invars[0])
        E = sum(e for e in ua if e > 1e-9) - sum(e for e in oa if e > 1e-9)
        Eb = sum(e for e in ua if e < -1e-9) - sum(e for e in oa if e < -1e-9)
        if name != "scatter" and E > 1e-9 and upd.kind == "vec":
            r = _moved(self.reduce_width(upd, E), out_wax)
        elif name != "scatter" and Eb < -1e-9:
            # a batch's positions land in the table's rows: a sum over the shrinking batch axis, which fluctuates with
            # the samples where the positions are data, even of updates the program fixes (a count of a class's tokens)
            if self.value_of(eqn.invars[1], ins[1]) is None:
                upd = _alias(upd, val=None)
            r = self.shrink_sum(upd, Eb, out_wax)
        else:
            if E < -1e-9:
                # the updates fill a fixed number of the table's entries along an axis that grows (a top-k router's
                # chosen experts out of E): a sparse vector, which a record of entry scales reads as dense, and which
                # Adam's division of two sparse moments would make dense again (MATH.md §10)
                raise Refused("a scatter of a fixed number of entries along an axis that grows (a cache written one "
                              "position at a time, the updates of k of a growing number of experts)")
            r = _moved(upd, out_wax)
        r = self.copy(r, upd, moved=True)     # the updates placed in a table: their entries re-indexed, another array
        if ins[0].s <= NEG / 2:
            return [r]
        # scatter-add adds the updates to the table, a sum; a scatter replaces entries, so each entry is the table's
        # or an update's, alternatives (scatter(x, i, u) - x does not cancel x)
        return [joined(ins[0], r) if name != "scatter" else either(ins[0], r)]

    def _rule_slice(self, eqn, ins, out_wax):
        # the values a slice moves, not where it starts: dynamic_slice's and dynamic_update_slice's start indices
        # (a step counter, a data index) are no part of the value, nor are a lookup's indices (emb[tok],
        # take_along_axis: the table's rows) or a max pool's backward's forward input (the pooled output's cotangent
        # routed to the entries it selects: joining the forward input put the gradient at the activations' scale)
        name = eqn.primitive.name
        ins = ins[:1] if name in ("dynamic_slice", "gather", "select_and_scatter_add") else \
            ins[:2] if name == "dynamic_update_slice" else ins
        rs = [r for r in ins if r.kind != "sca" or r.s > NEG / 2] or ins[:1]
        # each entry of a concatenation, a padding or a slice updated is one part's (alternatives, no sum: concatenating
        # x and -x is no zero)
        r = rs[0] if len(rs) == 1 else either(*rs, value_axes=_value_axes(out_wax))
        return [_moved(r, out_wax) for _ in eqn.outvars]

    def _rule_reduce_max(self, eqn, ins, out_wax):
        if int(np.prod([eqn.invars[0].aval.shape[i] for i in eqn.params["axes"]])) == 1:
            return [_moved(ins[0], out_wax)]      # the largest of one entry: the entry
        return [self.maximum(ins[0], out_wax)]

    def maximum(self, r, out_wax):
        """The largest of several values (a maximum, a max pool's window, the k largest of more): at their scale with a
        mean there, since the largest of centered values is positive (a matrix's scale is its top, its s field being
        empty)."""
        if r.kind == "mat":
            t = r.top()
            return R("sca", t, t) if out_wax is None else R("vec", t, t, wax=out_wax)
        if out_wax is None and r.wax != "slot":
            return R("sca", r.s, r.s)
        return _with_mean(relaid(r, out_wax or r.wax))

    def _rule_window(self, eqn, ins, out_wax):
        P = eqn.params
        # pooling over a window of axes of fixed size (a ResNet's max pool, an average pool's sum): the
        # maximum or the sum of a fixed number of the input's entries, at the input's order, its width
        # axis kept. The maximum is a nonlinear instruction (a site, as reduce_max is), the sum linear
        ax = self.pair.axes(eqn.invars[0])
        if any(w > 1 and ax[i] > 1e-9 for i, w in enumerate(P["window_dimensions"])):
            raise Refused("a window reduction along a scaled axis")
        out = _moved(ins[0], out_wax)
        if eqn.primitive.name != "reduce_window_sum" and int(np.prod(P["window_dimensions"])) > 1:
            out = _with_mean(out)
        return [out]

    def _rule_top_k(self, eqn, ins, out_wax):
        # the k largest entries along an axis (a mixture of experts' router over its experts): a selection of
        # the input's entries, sized as a maximum is, and their positions, an integer tag. Positions chosen out of a
        # growing number (k grows) select values that the tag does not carry (x at the top half of its own entries has
        # a mean), so their use is refused, and k taking every entry is a sort. A fixed number of the largest of a
        # growing number of entries is refused: compared with them (a top-k mask, a TopK autoencoder's activation,
        # top-k sampling), the entries reach them at k positions only, which no record of the entries tells apart,
        # and every way of writing that comparison (a difference from them, a split, a sum that cancels) is another
        k_ax, at = self.pair.axes(eqn.outvars[0]), eqn.params.get("axis", -1)     # (the last axis in older JAX, always)
        if len(eqn.outvars) > 1 and eqn.outvars[1] not in self.pair.dropped and k_ax and float(k_ax[at]) > 1e-9:
            raise Refused("the positions of the k largest entries where k grows (expert-choice routing over a "
                          "growing number of tokens)")
        if eqn.params.get("k") == eqn.invars[0].aval.shape[at]:
            return self._rule_sort(eqn, ins, out_wax)
        ax = self.pair.axes(eqn.invars[0])
        if ax and float(ax[at]) > 1e-9 and not (k_ax and float(k_ax[at]) > 1e-9):
            raise Refused("the k largest of a growing number of entries, for a k the program fixes (a top-k mask, "
                          "top-k routing or sampling)")
        return [self.maximum(ins[0], out_wax), R("sca", 0.0, 0.0)]

    def _rule_cumulative(self, eqn, ins, out_wax):
        name = eqn.primitive.name
        r = _as_number(ins[0])
        E = self.summed(eqn)
        if r.kind == "mat" and E > 1e-9:
            # a matrix (linear attention's state sum_t k_t v_t^T, two scaled axes) keeps its order and its structure
            # summed over a fixed number of positions (relaid below hands it back whole), not along a scaled axis
            raise Refused("a prefix sum of a matrix along a scaled axis")
        if name == "cumprod" and E > 1e-9:
            # a product of factors near one over a growing number of positions compounds into the exponential of
            # their deviations' sum, as (1 + d) ** t does: d's scale times the count receives its own scale
            if r.one is None:
                raise Refused("a cumulative product along a scaled axis of values that are not near one")
            if float(r.one.top()) > NEG / 2:
                self.decays.append((r.one.top() + E, self.where_of(eqn)))     # none where d is an exact zero
            return [R("vec", 0.0, 0.0, wax=r.wax) if r.kind == "vec" else R("sca", 0.0, 0.0)]
        if name == "cumsum" and E > 1e-9 and r.kind == "vec":
            # a prefix sum along a scaled axis: what a forward carry holds (MATH.md §6)
            return [self.aggregated(r, E, "suffix" if eqn.params.get("reverse") else "prefix", wax=r.wax)]
        out = relaid(r, out_wax)
        if E <= 1e-9 and out.kind in ("vec", "sca"):
            # over a fixed axis: a running maximum or minimum is a maximum (a mean at its scale), a running
            # logsumexp is of order one at least (log of a fixed count) with a mean, and a running product of values
            # not near one multiplies entries that one record per vector cannot tell apart
            if name in ("cummax", "cummin"):
                out = _with_mean(out)
            elif name == "cumlogsumexp":
                out = _with_mean(R(out.kind, max(out.s, 0.0), out.m, out.dep, wax=out.wax))
            elif name == "cumprod" and r.one is None:
                raise Refused("a cumulative product of values that are not near one")
            elif name == "cumsum" and r.logn is not None:
                # 1 to k logarithms added along the axis: the first entry holds their log n, the last k times it
                k = _scaled_logs(r.logn, int(eqn.invars[0].aval.shape[eqn.params["axis"]]))
                out = _alias(out) if out is r else out          # (a record of its own, its input's log n kept)
                out.logn = (min(r.logn[0], k[0]), max(r.logn[1], k[1]))
        return [out]


def _sides(preds):
    """Comparisons by the value each steps in, through its copies (a broadcast, a slice of a stacked input): the sides
    of their thresholds they hold on, a transposed comparison's either side."""
    out = {}
    for r in preds:
        v = r.outer[0][0]
        while v.copy_of is not None:
            v = v.copy_of
        out.setdefault(v.uid, set()).update({"below", "above"} if r.side == "either" else {r.side})
    return out


def _instruction(eqn, same, pair):
    """An instruction up to its outputs' names, to find it again on the same values: its primitive, its parameters in
    both traces (an iota of a fixed length and one of the size agree at the base) and its inputs, a variable by the
    first variable holding its value and a literal by its value and the exponent it is read with. A call's jaxprs are
    compared only once the rest matches (_first). None for a loop, a cond and an instruction with effects, which are
    never shared."""
    name = eqn.primitive.name
    if name in ("scan", "while", "cond") or eqn.effects:
        return None
    ins = tuple(("lit", np.asarray(v.val).tobytes(), str(np.asarray(v.val).dtype), pair.lit.get((id(eqn), i), 0.0))
                if is_lit(v) else same.get(v, v) for i, v in enumerate(eqn.invars))
    if name in CALLS:
        return name, ins
    twin = pair.twin.get(id(eqn))
    try:
        params = tuple(tuple(sorted((k, _hashable(x)) for k, x in e.params.items())) for e in (eqn, twin) if e)
        hash(params)
    except TypeError:
        return None
    return name, params, ins


def _hashable(x):
    if isinstance(x, (list, tuple)):
        return tuple(_hashable(y) for y in x)
    if isinstance(x, np.ndarray):
        return x.shape, str(x.dtype), x.tobytes()
    return x


def _first(earlier, eqn, pair):
    """The earlier instruction that eqn repeats (same primitive, parameters and inputs): a call's must run a jaxpr
    that prints the same in both traces (a literal inside it that scales prints as its base value), on the same
    constants (each call of relu traces a jaxpr of its own)."""
    def same_call(a, b):
        (ja, ca), (jb, cb) = call_jaxpr(a), call_jaxpr(b)
        return len(ca) == len(cb) and all(x is y for x, y in zip(ca, cb)) and (ja is jb or _text(ja) == _text(jb))
    for prev in earlier:
        if eqn.primitive.name not in CALLS:
            return prev
        ta, tb = pair.twin.get(id(prev)), pair.twin.get(id(eqn))
        if same_call(prev, eqn) and ta is not None and tb is not None and same_call(ta, tb):
            return prev
    return None


@functools.lru_cache(maxsize=256)
def _text(j):
    """A called jaxpr's text, printed once (a jaxpr is hashed by identity)."""
    return str(j)


def _opposite(a, b):
    """A value and its negation: one record negating the other, or literals c and -c."""
    return a.neg_of is b or b.neg_of is a or (a.val is not None and b.val is not None and a.val == -b.val != 0)


def _indicator(r):
    """A comparison's record that is no guard: as a number, the indicator of where it holds, up to a factor (-p and
    c p keep the kind, Interp.negated and shifted)."""
    return r.kind == "pred" and r.name is None


def _locate(err, eqn, loop=False):
    """Note on a refusal where the program wrote the innermost instruction that refuses, or the loop whose own reading
    refuses (Refused.line, Refused.loop), and the innermost call around it where that is another line (Refused.called).
    An instruction inside a library's function is where the program calls it (trace.at_call)."""
    where = _where(eqn)
    if not where:
        return
    if err.line is None:
        err.eqn, err.line, err.loop = eqn, where, loop
    elif eqn.primitive.name in CALLS and at_call(err.eqn, eqn):
        err.eqn, err.line, err.loop, err.carry = eqn, where, False, None     # the function's own loop is no concern
    elif eqn.primitive.name in CALLS and err.called is None and where != err.line:
        err.called = where


def _sparse(r):
    """An indicator that holds at a vanishing fraction of positions (an equality with positions along a growing axis,
    a one-hot over a growing vocabulary): its sum reads, but one scale per entry does not tell its spikes apart."""
    return _indicator(r) and float(r.m) < float(r.s) - 1e-9    # its mean below its rms (a dense one's are equal)


def _varies(r):
    """A value that varies: a matrix, or a record with dependences (a constant or a hyperparameter has none)."""
    return r.kind == "mat" or bool(r.dep)


# instructions that place their operands' entries in the output, repeating none (no operand of theirs is broadcast)
COMPLEX = ("a complex number (exp(1j x), a complex rotation, an FFT): the calculus reads real values, so write a "
           "rotation with cos and sin")
PLACES = ("concatenate", "pad", "dynamic_update_slice", "scatter", "scatter-add", "scatter_add")
# instructions that re-index entries: what they output is another array and another variable read at its operand's
# scales, a moved copy (Interp.apply), so that where(h > 0, h[::-1], h) shares nothing and where(y > 0, y, (-y)[::-1])
# is no value and its negation, while a loop's carry still knows its re-indexed copy
MOVED = (REINDEX - {"transpose"}) | {"split", "select_and_scatter_add"}     # (a transpose's own index map, Interp.own)
# instructions whose rules return an input's record, or its summands, only for the same array or a summand it really
# has: a product by exactly one, a select's summand common to its cases, a value under a bound never reached, a
# scatter-add's table (Interp.apply copies any other)
ARITH = ("mul", "div", "neg", "select_n", "max", "min", "clamp", "scatter-add", "scatter_add", "scatter")
# instructions that make the same array where they keep its size (a broadcast that repeats entries makes another)
SAME_ARRAY = SAME | RESHAPE


def _small(r):
    """An exact zero or a small safeguard, as a comparison's operand (a scalar) or the threshold a comparison keeps
    (R.outer, None where it keeps none), which is then an exact zero (Interp._step)."""
    return r is not None and r.kind == "sca" and (r.s <= NEG / 2 or r.small)


def _shape(v):
    return tuple(getattr(getattr(v, "aval", None), "shape", ()) or ())


def _size(v):
    return int(np.prod(_shape(v)))


def _broadcast_map(shape, out):
    """The index map of an operand broadcast along its axes of length one to the output's shape: its entries
    repeated."""
    return np.broadcast_to(np.arange(int(np.prod(shape))).reshape(shape), out).ravel().astype(np.int64)


def _repeated(shape, out):
    # an operand of out's rank that out repeats along axes where it has length 1
    return len(shape) == len(out) and shape != out and all(a == b or a == 1 for a, b in zip(shape, out))


def _moved(r, wax):
    """r's entries in an output whose scaled axis is wax (a lookup, a slice, a pool's window): a vector along it, or
    a scalar where there is none, a matrix keeping its own axes (Interp.apply makes a re-indexing's a moved copy). It
    keeps r's factors: a slice of a product is the product of the slices."""
    return relaid(r, wax, "vec" if wax is not None else r.kind)


def _shared(sums):
    """What every case of a select holds, as often as the case that holds it least (where(p, h + h, h) shares one h),
    and the rest of each case: summands by identity, a value and its negation being two."""
    common = []
    for t in sums[0]:
        if not any(t is c for c in common):
            common += [t] * min(sum(1 for v in s if v is t) for s in sums)
    rests = []
    for s in sums:
        left, rest = list(common), []
        for t in s:
            i = next((j for j, c in enumerate(left) if c is t), None)
            if i is not None:
                left.pop(i)
            elif float(t.s) > NEG / 2:
                rest.append(t)
        rests.append(rest)
    return common, rests


def _with_mean(r):
    """r with a mean at its scale, as the maximum of many values of one scale has (positive for centered ones): in a
    depth analysis an even component at its scale beside its parity's others."""
    if r.kind in ("vec", "sca") and float(r.m) < float(r.s):
        return R(r.kind, r.s, r.s, r.dep, wax=r.wax, par=None if r.par is None else {**r.par, frozenset(): r.s})
    return r


def _as_number(r):
    """A record as a number: an indicator at its rms s and mean m, with its step's dependences (any other record as
    it is)."""
    if not _indicator(r):
        return r
    return R("vec" if isinstance(r.wax, (int, str)) else "sca", r.s, r.m, dict(r.dep), wax=r.wax, par=r.par)


def _float0(v):
    """A variable or literal of autodiff's float0 type, the tangent of an integer or a comparison: always zero."""
    return getattr(getattr(v, "aval", None), "dtype", None) == jax.dtypes.float0


def _value_axes(wax):
    """A matrix output's two value axes (Interp.wax), which place a vector joined to it (records._added_map)."""
    return wax if isinstance(wax, list) and len(wax) == 2 else None


def _combined(name, preds, wax):
    """Comparisons combined (an or, an and, an xor, masks concatenated or one picked by another): a step in all the
    values they compare, holding as often as the densest (an and as the sparsest). Signs concatenated stay signs: a
    layout's join of comparisons about zero keeps the zero threshold."""
    if len(preds) == 1:
        return _alias(relaid(preds[0], wax))
    v = either(*[r.outer[0][0] for r in preds])
    keep = name in MOVES and all(_small(r.outer[0][1]) for r in preds)
    num = either(*map(_as_number, preds))
    k = (min if name == "and" else max)(preds, key=lambda r: float(r.m))
    return R("pred", dep=num.dep, s=k.s, m=k.m, wax=wax, outer=[(v, R("sca") if keep else None)], par=num.par)

# one rule per primitive: Interp.apply dispatches here after its generic handling
RULES = {name: rule for rule, names in (
    ("_rule_pass", tuple(SAME | {"neg", "squeeze"})),
    ("_rule_transpose", ("transpose",)),
    ("_rule_broadcast_in_dim", ("broadcast_in_dim",)),
    ("_rule_reshape", ("reshape",)),
    ("_rule_mul", ("mul",)),
    ("_rule_atan2", ("atan2",)),
    ("_rule_div", ("div",)),
    ("_rule_dot_general", ("dot_general",)),
    ("_rule_conv_general_dilated", ("conv_general_dilated",)),
    ("_rule_reduce_sum", ("reduce_sum",)),
    ("_rule_compare", COMPARE),
    ("_rule_select_n", ("select_n",)),
    ("_rule_transcendental", tuple(TRANSCENDENTAL)),
    ("_rule_max", ("max", "min")),
    ("_rule_homogeneous", ("sqrt", "rsqrt", "cbrt", "abs", "sign")),
    ("_rule_pow", ("pow", "integer_pow", "square")),
    ("_rule_scatter", ("scatter-add", "scatter_add", "scatter")),
    ("_rule_slice", ("dynamic_slice", "slice", "concatenate", "pad", "rev", "dynamic_update_slice", "expand_dims",
                     "split", "gather", "select_and_scatter_add")),
    ("_rule_reduce_max", ("reduce_max", "reduce_min")),
    ("_rule_window", ("reduce_window_max", "reduce_window_min", "reduce_window_sum")),
    ("_rule_top_k", ("top_k",)),
    ("_rule_cumulative", ("cumsum", "cumprod", "cummax", "cummin", "cumlogsumexp")),
    ("_rule_clamp", ("clamp",)),
    ("_rule_round", ("round", "floor", "ceil")),
    ("_rule_rem", ("rem",)),
    ("_rule_sort", ("sort",)),
) for name in names}
