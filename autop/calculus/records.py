"""The calculus's values: exponents with their gradients (D), fresh Gaussians (Z, Rel), records of program
variables (R) and of elementwise functions of outer products (OM), how records add, scale and move, parity
components, and the terms (degree parts) every record carries."""
import copy
import functools
import operator
import threading

import numpy as np
import itertools


class Refused(NotImplementedError):
    """An instruction the calculus has no rule for: AutoP refuses the program rather than answer it. line: where the
    program wrote the innermost instruction that refuses, or the loop whose own reading refuses (loop), or the call of
    a library's function either is inside (eqn: that instruction, loop or call; trace.at_call), carry: the loop's carry
    it refuses, as the program names it (Loops.fixed_point), and called: the innermost call around it where that is
    another line (Interp's _locate)."""
    eqn = line = carry = called = None
    loop = False

    def __str__(self):
        at = self.line and f"{'the loop ' if self.loop else ''}at {self.line}"
        loc = ", ".join(x for x in (at, self.carry, self.called and f"called at {self.called}") if x)
        return super().__str__() + (f" ({loc})" if loc else "")


class NonlinearExponent(TypeError):
    """An exponent outside the calculus's linear algebra at the point being read (a product of two exponents that both
    move with the hyperparameters): no reading there, a point the search leaves (Program.run)."""


class D(float):
    """An exponent that carries its gradient in the hyperparameter exponents: every exponent is a
    max-plus expression in them, so forward-mode differentiation through + and max gives the active
    affine piece, which is what the solver's local model needs (program.py). The gradient is built
    when it is first read (_resolve), from the operation that made the number (_op on _a and _b, None
    once the gradient is built): an evaluation adds millions of exponents whose gradients nothing reads
    (the terms a maximum passes over), each a float operation, and with many hyperparameters a gradient
    is a dict of many entries."""

    __slots__ = ("_grad", "_op", "_a", "_b")

    def __new__(cls, x, g=None):
        o = _new(cls, x)
        o._grad = g or {}
        o._op = None
        return o

    @property
    def g(self):
        if self._op is not None:
            _resolve(self)
        return self._grad

    def __add__(self, o):
        if type(o) is not D:
            return _same(_add(self, float(o)), self)
        r = _new(D, _add(self, o))                # (_node inline: the calculus's most frequent operation)
        r._op, r._a, r._b = "add", self, o
        return r

    __radd__ = __add__

    def __sub__(self, o):
        if type(o) is not D:
            return _same(float.__sub__(self, float(o)), self)
        return _node(float.__sub__(self, o), "sub", self, o)

    def __rsub__(self, o):                     # o - self for an o that is no D: the negation's gradient
        return _node(float(o) - float(self), "neg", self, None)

    def __neg__(self):
        return _node(-float(self), "neg", self, None)

    def __mul__(self, o):
        if isinstance(o, D) and o.g:
            if self.g:
                raise NonlinearExponent("a product of two exponents")
            return D(float(self) * float(o), {k: float(self) * v for k, v in o.g.items()})
        return _node(float(self) * float(o), "mul", self, float(o))     # (a factor without a gradient: a coefficient)

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, D) and o.g:
            raise NonlinearExponent("a quotient by an exponent")
        return _node(float(self) / float(o), "div", self, float(o))     # (a divisor without a gradient: a coefficient)

    __rtruediv__ = lambda self, o: D(o) / self     # o / self, a quotient by an exponent where self moves

    def __pow__(self, k):
        if self.g and k != 1:
            raise NonlinearExponent("a power of an exponent")
        return self if k == 1 else float(self) ** k


_new, _add = float.__new__, float.__add__


def _node(x, kind, a, b):
    """The exponent x made by the operation kind on a and b, its gradient not yet built."""
    o = _new(D, x)
    o._op, o._a, o._b = kind, a, b
    return o


def _same(x, a):
    """The exponent x with a's gradient."""
    return D(x, a._grad) if a._op is None else _node(x, "same", a, None)


def _gsum(g, h, sign=1.0):
    """The gradient g + sign h, a new dict in g's key order."""
    g = dict(g)
    for k, v in h.items():
        g[k] = g.get(k, 0.0) + sign * v
    return g


_GRAD = {"add": lambda a, b: _gsum(a._grad, b._grad), "sub": lambda a, b: _gsum(a._grad, b._grad, -1.0),
         "same": lambda a, b: a._grad,
         "neg": lambda a, b: {k: -v for k, v in a._grad.items()},
         "mul": lambda a, b: {k: b * v for k, v in a._grad.items()},
         "div": lambda a, b: {k: v / b for k, v in a._grad.items()}}


def _resolve(root):
    """Build root's gradient, and that of every exponent it was made from, without recursion."""
    stack = [root]
    while stack:
        x = stack[-1]
        if x._op is None:
            stack.pop()
            continue
        a, b = x._a, x._b
        if a._op is not None:
            stack.append(a)
            continue
        if type(b) is D and b._op is not None:
            stack.append(b)
            continue
        stack.pop()
        x._grad = _GRAD[x._op](a, b)
        x._op = x._a = x._b = None


def hps(x):
    """The hyperparameters an exponent moves with (those of its gradient)."""
    return {k for k, v in (getattr(x, "g", None) or {}).items() if k.startswith("hp:") and abs(v) > 1e-9}


NEG = -1e9          # the exponent of an exact zero; an exponent x is of a nonzero value where x > NEG / 2
_HALF = NEG / 2


def plus(a, b):
    """The exponent of a product, its two factors' exponents added, or NEG (exactly zero) where a factor is exactly
    zero."""
    return a + b if a > _HALF and b > _HALF else NEG


def summed(E, m, s):
    """The scale of a sum of N^E entries of mean exponent m and scale s: the means add coherently (E + m) and the
    centered parts as a random walk (E/2 + s), Tensor Programs' law of large numbers and central limit theorem."""
    return max(plus(E, m), 0.5 * E + s)


MAX_FACTORS, MAX_SUMMANDS = 3, 4
MOMENT_DEPTH = 2                 # how many nested sums a moment distributes (see Interp.moment)


class Mode(threading.local):
    """The switches of one evaluation, set and cleared around it (program.interpret), and of a solve, each thread's own,
    so that evaluations and solves in two threads at once keep their own:
    terms    records carry their terms (homogeneity degrees in the scale directions, MATH.md §5), switched off
             inside a term's own evaluation (_off);
    parity   a loop's length grows, so a scan's slots and the samples drawn afresh at every step are read by their
             parity (MATH.md §6), which records carry in every analysis;
    protect  the uids of the carries entering a running scan's body, never dropped from a sum;
    covary   covariances read whether two values covary at all (Products.covaries): two Z-hats of one matrix covary
             only through their inputs, their overlap on inputs that do not covary a fluctuation;
    stop     a first Ctrl-C while autop() solves (search.interrupts): the search and the ranges end at their next step
             (Python runs a signal's handler in the main thread, so a Ctrl-C ends the main thread's solve and a solve in
             another thread runs on)."""

    def __init__(self):
        self.terms, self.parity, self.protect, self.stop, self.covary = False, False, set(), False, False


MODE = Mode()


_ids = itertools.count()


class Z:
    """A fresh Gaussian: a parameter vector (mat None) or the Z-hat of matrix mat = (name, contracted
    source axis) applied to inp, with the matrix's scale sig and the contracted axis exponent E."""

    __slots__ = ("key", "s", "mat", "inp", "sig", "E", "slot", "br")

    def __init__(self, s, mat=None, inp=None, sig=0.0, E=0.0):
        self.key, self.s, self.mat, self.inp, self.sig, self.E = next(_ids), s, mat, inp, sig, E
        self.slot = False                       # indexed by a scan's slots (a fixed-size layer's weights)
        self.br = (self, "own")

    def __hash__(self):
        return self.key                         # by creation order, not memory address: a set of Gaussians
                                                # iterates in the same order in every run


class Rel:
    """A slot-indexed Gaussian (iid along a scan's slot axis, as a stacked layer's weights are) seen
    from the current slot: 'past' (the slots before it), 'future' (the slots after it) or 'all'.
    The Gaussian itself is the current slot's own member. A dependence (d, db) on a view is per
    slot: d the size of the part that depends on one slot's member, db its mean slope."""

    __slots__ = ("key", "s", "mat", "eL", "br")
    __hash__ = Z.__hash__                       # by creation order, as a Z's

    def __init__(self, base, rel, eL):
        self.key, self.s, self.mat, self.eL, self.br = next(_ids), base.s, None, eL, (base, rel)


SPECTRAL = {"spec", "eigb", "smat", "eblk", "halfL", "halfR"}   # an eigendecomposition's record kinds (MATH.md §8)


class Gen:
    """A degree entry for a direction a part is not homogeneous in (a transcendental of it, or parts
    of different degrees summed). o <= 0: the part depends on the direction at its own scale plus o.
    A merge of a smaller part into a larger one keeps the smaller part's directions at their own
    level (o < 0) instead of lifting them to the larger part's scale. Every Gen compares equal to
    GENERIC (the entry is generic whatever its level)."""

    __slots__ = ("o",)

    def __init__(self, o=0.0):
        self.o = o if float(o) < 0.0 else 0.0

    def __eq__(self, other):
        return isinstance(other, Gen) or other == "*"

    def __hash__(self):
        return hash("*")

    def __str__(self):
        return "*"

    def __repr__(self):
        return "*" if float(self.o) == 0.0 else f"*{float(self.o):+.3g}"


GENERIC = Gen(0.0)       # a part that is not homogeneous in a direction, at the part's own scale
DMAX_PARTS, DMERGE = 24, 0.25


def _goff(v):
    """The level of a degree entry below its part's scale: 0 for a homogeneous degree."""
    return v.o if isinstance(v, Gen) else 0.0


class _off:
    """Degree parts off: inside, records are plain (a part's own evaluation)."""

    def __enter__(self):
        self.was = MODE.terms
        MODE.terms = False

    def __exit__(self, *a):
        MODE.terms = self.was


def _dv_add(a, b):
    """Degree vectors of a product add (a generic entry absorbs; its level is the higher of the
    two, a homogeneous degree being at the part's own scale)."""
    out = dict(a)
    for k, v in b.items():
        if k in out:
            u = out[k]
            out[k] = Gen(max(_goff(u), _goff(v))) if isinstance(u, Gen) or isinstance(v, Gen) else u + v
        else:
            out[k] = v
    return {k: v for k, v in out.items() if v == GENERIC or abs(v) > 1e-12}


def _dv_scale(a, y):
    """A homogeneous function of degree y of a part: y times its degrees, a generic entry kept as it is."""
    return {k: (v if isinstance(v, Gen) else y * v) for k, v in a.items() if v == GENERIC or abs(y * v) > 1e-12}


def _dv_merge(dvs, levels=None):
    """Parts summed into one: an entry they share is kept, one they differ in is generic. levels: each
    part's scale relative to the sum's (<= 0; default 0), so a direction keeps the level of the
    largest part that carries it rather than taking the sum's."""
    dvs = list(dvs)
    levels = [0.0] * len(dvs) if levels is None else list(levels)
    keys = set().union(*dvs) if dvs else set()
    out = {}
    for k in keys:
        vals = {str(dv.get(k, 0.0)) for dv in dvs}
        if len(vals) == 1 and not isinstance(dvs[0].get(k), Gen):
            out[k] = dvs[0].get(k, 0.0)           # every part has one degree in k: the sum has it too
        else:
            out[k] = Gen(max(lv + _goff(dv[k]) for dv, lv in zip(dvs, levels) if k in dv))
    return {k: v for k, v in out.items() if v == GENERIC or abs(v) > 1e-12}


def _dvkey(dv):
    return tuple(sorted((k, str(v)) for k, v in dv.items()))


def _flat(t):
    """A sum's term as one variable: a copy without its own terms."""
    if t.summands is None:
        return t
    c = copy.copy(t)
    c.summands = None
    return c


def is_label(k):
    """A nonlinear instruction's output, as Terms.fresh names it (exp#5, exp#5/span, with an exponent ^2.0 where a
    requirement's origins carry one): no other name has a '#' without a ':' (init:<leaf>, hp:<name>)."""
    return "#" in k and ":" not in k


def _factor(k):
    """A direction that names a factor of a term (MATH.md §5): a parameter's initial value (decayed,
    where a decay acts) or its learned change, or a nonlinear instruction's output. Every other direction is a
    coefficient (a hyperparameter that scales the term, a learning rate and a decay's rate among them)."""
    return k.startswith(("init:", "dW:")) or is_label(k)


def _gk(dv):
    """The objective whose gradient a part is ('grad:k', marked by its seed), 'grad:*' where the
    gradients of several meet (a function of all of them alone, Adam's second moment), or None."""
    ks = {k for k in dv if k.startswith("grad:")}
    if not ks:
        return None
    spec = ks - {"grad:*"}
    return next(iter(spec)) if len(spec) == 1 else "grad:*"


REST = (("rest", 0.0),)


def _origin(dv, p):
    """The term a term belongs to: its factors, or the constant it is (a hyperparameter added on its own, Adam's
    epsilon or a clipping bound: one direction, a hyperparameter, on a record that depends on no data or parameter),
    'rest' for a part that carries no label."""
    if len(dv) == 1 and next(iter(dv)).startswith("hp:") and not getattr(p, "dep", None):
        return (("const", next(iter(dv))),)
    g = _gk(dv)
    if g:
        # an objective's gradient, and what is computed from it alone: one term
        return ((g, 0.0),)
    o = tuple(sorted((k, "*" if isinstance(v, Gen) else round(float(v), 6)) for k, v in dv.items() if _factor(k)))
    return o or REST


def _parts(r):
    """r's terms [(degree vector, record)]; a record without them is one part of degree 0."""
    return r.terms or [({}, r)]


def _alias(r, **fields):
    """A copy of r with its terms and an identity of its own (the same value reached another way), fields set."""
    out = R.__new__(R)
    for k in R.__slots__:
        setattr(out, k, getattr(r, k))
    out.uid = next(_ids)
    for k, v in fields.items():
        setattr(out, k, v)
    return out


def copied(r, of, made, moved=False, imap=None):
    """Another array read at r's scales (a broadcast or transposed copy, a sum or maximum over a fixed axis, or with
    moved a re-indexed one, a reversal, a slice, a lookup): a record of its own linked to the value it was read from
    (copy_of: of, else r), whose summands, parts and distance from one are copies too, rev(a + b) = rev(a) + rev(b). A
    record is one array: a sum cancels a value only against its own negation (joined), never a copy against the
    value's negation. A copy negates nothing. One that keeps the scaled axis's entries in place is still its source's
    random variable (_variable), so that a moment pairs it with its source as with itself, while a re-indexed one is
    another variable. imap: where each of the copy's entries is in r (a reversal, a slice, a transpose, a lookup by a
    table, a select's case where it is taken), so a loop finds its carry's entries in it (entries). An alternative's
    cases stay its source's, being no summands (nothing cancels them), so a chain of alternatives over a loop's steps
    is never walked again. made collects id(source) -> copy, so that a record met twice (a part that is its own value)
    is copied once."""
    if id(r) in made:
        return made[id(r)]
    out = made[id(r)] = _alias(r, ops=None, neg_of=None, of=None, copy_of=r if of is None else of, moved=moved,
                                imap=imap, place=None)
    if r.summands is not None:
        out.summands = [copied(t, None, made, moved, imap) for t in r.summands]
    if r.kind == "stack":
        out.items = [copied(t, None, made, moved, imap) for t in r.items]
    if r.terms:
        out.terms = [(dv, copied(p, None, made, moved, imap)) for dv, p in r.terms]
    if r.one is not None:
        out.one = copied(r.one, None, made, moved, imap)
    return out


CROSS = 1 << 40        # an entry that holds two of the carries' entries (c + c)
PLACED = 1 << 24       # a placement's tag: (operand + 1) * PLACED + entry (int32)


def holds_some(e):
    """entries' answer e says the value holds some of the carries' entries (a known answer that does not: none)."""
    return e is not None and not isinstance(e, int) and bool(np.any(e))


def entries(r, carries, memo=None):
    """Which entries of the loops' carries r holds, entry by entry, as the program's re-indexings and placements move
    them: a flat integer array whose entry is k + 1 where r holds the carries' entry k (numbered across the carries,
    carries: id -> their own entries), -(k + 1) where its negation, 0 where none and CROSS where several (c + c); 0 for
    a value that holds none (a product, a function of the carry: a decay or an increment), and None where unknown (a
    copy whose indices the program computes, a sum over a fixed axis of the carry's entries, alternatives that differ).
    memo keeps what the records met so far hold, a loop's steps sharing their past; the walk is iterative, so that a
    loop of many steps nests as deep as it likes."""
    memo = {} if memo is None else memo
    stack = [(r, False)]
    while stack:
        node, ready = stack.pop()
        if id(node) in carries or id(node) in memo:
            continue
        kids = _entry_parts(node)
        if ready:
            memo[id(node)] = _entries(node, [carries[id(k)] if id(k) in carries else memo[id(k)] for k in kids])
        else:
            stack.append((node, True))
            stack.extend((k, False) for k in kids if id(k) not in carries and id(k) not in memo)
    return carries[id(r)] if id(r) in carries else memo[id(r)]


def _entry_parts(r):
    """The records r's entries are read from (entries), in the order _entries takes them."""
    if r.neg_of is not None:
        return [r.neg_of]
    if r.place is not None:
        return list(r.place[1])
    if r.copy_of is not None:
        return [r.copy_of]
    return list(r.summands) if r.summands is not None else list(r.cases or [])


def _entries(r, parts):
    if any(e is None for e in parts):
        return None
    if all(isinstance(e, int) for e in parts):
        return 0                                  # (an int answer is always 0: none of the carries' entries)
    if r.neg_of is not None:
        return np.where(np.abs(parts[0]) == CROSS, CROSS, -parts[0])
    if r.place is not None:
        tags, _ = r.place
        out = np.zeros(tags.size, np.int64)
        for i, p in enumerate(parts):
            at = tags // PLACED == i + 1
            if not isinstance(p, int) and at.any():
                out[at] = p[tags[at] % PLACED]
        return out
    if r.copy_of is not None:
        e = parts[0]
        if r.imap is None or r.imap.max(initial=-1) >= e.size:
            return None                           # a sum or maximum of the carry's entries, or a copy we cannot index
        return np.where(r.imap >= 0, e[np.maximum(r.imap, 0)], 0)
    if r.summands is not None:
        acc = 0                                   # each summand's entries, CROSS where two hold one (c + c)
        for e in parts:
            if isinstance(acc, int):
                acc = e
            elif not isinstance(e, int):
                if acc.shape != e.shape:
                    return None
                acc = np.where((acc != 0) & (e != 0), CROSS, acc + e)
        return acc
    if all(not isinstance(e, int) and e.shape == parts[0].shape and np.array_equal(e, parts[0]) for e in parts):
        return parts[0]
    return None                                   # alternatives holding different entries: read case by case


def _variable(r):
    """The random variable r reads: its source, through copies that keep the scaled axis's entries in place."""
    while r.copy_of is not None and not r.moved:
        r = r.copy_of
    return r


def _bare(r):
    """A copy of r without terms (a part's record)."""
    return _alias(r, terms=None)


def _reparam_terms(parts):
    """A function of the parameters alone as a parameter: its initial value (the parts made of initial
    values alone) and its learned change, one term for each set of parameters whose change it carries
    (a gain's, a direction's, and their product's), each part of a group joined into it."""
    groups = {}
    for dv, p in parts:
        learned = frozenset("dW:" + k.split(":", 1)[1].split("~")[0] for k in dv if k.startswith("dW:"))
        groups.setdefault(learned, []).append((dv, p))
    out = []
    for learned, ps in sorted(groups.items(), key=lambda kv: sorted(kv[0])):
        keys = learned or {k for d, _ in ps for k in d if k.startswith("init:")}
        dv = {k: 1.0 for k in sorted(keys)} or ps[0][0]
        with _off():
            out.append((dv, joined(*[p for _, p in ps]) if len(ps) > 1 else ps[0][1]))
    return out


def _pnorm(parts, cancel=True):
    """Parts with one degree vector summed, at most DMAX_PARTS. Past the cap, parts of one size are
    summed first (generic where they differ, which keeps every direction's size), then the smallest
    into the next smallest. No part is dropped for being small: a term far below the others is what
    the principle looks for (a value that runs away leaves the data and the initial weights far
    below it, and dropping them hid the runaway)."""
    with _off():
        by = {}
        for dv, p in parts:
            if p is None or float(p.top()) <= NEG / 2:
                continue
            # the gradient is one term: its parts (the backward pass's paths) are one part
            by.setdefault(_gk(dv) or _dvkey(dv), []).append((dv, p))
        out = sorted([g[0] if len(g) == 1 else _summed(g, cancel) for g in by.values()],
                     key=lambda t: -float(t[1].top()))
        if len(out) > DMAX_PARTS:
            groups = {}
            for dv, p in out:
                groups.setdefault((round(float(p.top()), 6), _pclass(p)), []).append((dv, p))
            out = sorted([g[0] if len(g) == 1 else _summed(g, cancel) for g in groups.values()],
                         key=lambda t: -float(t[1].top()))
        while len(out) > DMAX_PARTS:
            # the smallest part into the part nearest its size (one of its class first), else into
            # the next smallest. The sum keeps each direction at the level of the part that carried it
            dv, p = out[-1]
            sp = float(p.top())
            near = [i for i in range(len(out) - 1) if float(out[i][1].top()) - sp <= DMERGE]
            same = [i for i in near if _pclass(out[i][1]) == _pclass(p)]
            j = (same or near or [len(out) - 2])[-1]
            out = out[:j] + [_summed([out[j], (dv, p)], cancel)] + out[j + 1:-1]
        return None if all(not dv for dv, _ in out) else out


def _carried(ins, outs):
    """Each output (but a stack) one term in every direction the inputs' parts carry, generic, at the highest level
    (relative to its own input) at which any input carries it: a value computed by an instruction whose parts are
    lost."""
    parts = [(d, p.top() - r.top()) for r in ins if r.terms and r.kind != "stack" for d, p in r.terms]
    keys = dict.fromkeys(k for d, _ in parts for k in d)
    dv = {k: Gen(max(lv + _goff(d[k]) for d, lv in parts if k in d)) for k in keys}
    for o in outs:
        if o.kind != "stack":
            o.terms = [(dv, _bare(o))]


def _summed(items, cancel=True):
    """Parts [(degree vector, record)] summed into one, each direction at the level of the largest
    part that carries it (cancel: parts of a sum; the parts of a join of alternatives join as alternatives, either,
    never as summands that a later sum would cancel)."""
    ps = [p for _, p in items]
    tops = [p.top() for p in ps]
    m = max(tops, key=float)
    return _dv_merge([dv for dv, _ in items], [t - m for t in tops]), joined(*ps) if cancel else either(*ps)


def _pclass(p):
    """A part's structure class for merging: what decides how it contracts and sums (its kind, its
    initial matrix or outer terms, whether a mean carries it, the Gaussians it depends on). Parts of
    one class grow alike, so summing them never lifts one's direction to another's size."""
    if p.kind == "mat":
        return ("mat", p.name, bool(p.outer), bool(p.oms))
    return (p.kind, float(p.m) >= float(p.s) - 1e-6, frozenset(getattr(z, "key", id(z)) for z in p.dep))


def _lead(parts):
    """The dominant parts of a value, summed: (degree vector, record, the rest)."""
    m = max(float(p.top()) for _, p in parts)
    lead = [(dv, p) for dv, p in parts if float(p.top()) >= m - 1e-9]
    rest = [(dv, p) for dv, p in parts if float(p.top()) < m - 1e-9]
    with _off():
        x = lead[0][1] if len(lead) == 1 else joined(*[p for _, p in lead])
    return _dv_merge(dv for dv, _ in lead), x, rest


def _par(r):
    """A record's parity components: the set of Gaussians a part is odd in -> its size (MATH.md §6). A record that
    keeps none is even at its scale where it holds no Gaussian (a literal, a hyperparameter), where it is a scalar,
    common to every entry, and in an analysis where a loop's length grows (whose components are one slot's weights),
    and a vector is otherwise odd in a Gaussian of its own beside its mean: a sum over a fixed axis, a product of two
    such vectors."""
    if r.par is not None:
        return r.par
    if r.s <= NEG / 2:
        return {}
    if MODE.parity or not r.dep or r.kind != "vec":
        return {frozenset(): r.s}
    out = {frozenset(): r.m} if r.m > NEG / 2 else {}
    out[frozenset([_variable(r)])] = r.s
    return out


def _mean_part(r):
    """Make r's part even in every Gaussian its mean (R.m), so that the components and the mean agree: a product's
    mean found by its covariance (two Z-hats of one matrix pair there), a sum's that its summands' means make."""
    if r.m > NEG / 2:
        r.par[frozenset()] = r.m
    else:
        r.par.pop(frozenset(), None)


def _ptop(par):
    # by size, largest first (reverse keeps ties in order, as a key of -size did, without building a
    # negated exponent and its gradient per comparison)
    return sorted(par.items(), key=lambda t: float(t[1]), reverse=True)


PAR_KEEP = 24     # the odd parity components a record keeps, its largest (each training step draws Z-hats)


def _pbest(best, sig, v, parts):
    if v > (best[sig][0] if sig in best else NEG):
        best[sig] = (v, parts)


def _pkeep(best, build):
    """The parity a record keeps of best (sig -> (its size as a float, the parts build makes it of)): the even
    part, its mean, and the PAR_KEEP largest odd ones, the fewest Gaussians first among equal sizes, each size built
    with its gradient once. Where more than PAR_KEEP tie, the cut can drop the one a later value pairs with, whatever
    the order ({w} of {z} {w, z} is of the fewest, {y9, y10} of an even function's (1 + z + y0 + ... + y10)^2 is one of
    66 pairs and formed late): MATH.md §10."""
    odd = sorted(((sig, v) for sig, (v, _) in best.items() if sig), key=lambda t: (t[1], -len(t[0])), reverse=True)
    keep = {sig for sig, _ in odd[:PAR_KEEP]}
    return {sig: build(parts) for sig, (v, parts) in best.items() if not sig or sig in keep}


def _pmul(p1, p2):
    """A product's parity: odd sets combine by symmetric difference, sizes add (the largest per set)."""
    best = {}
    b = [(s2, float(z2), z2) for s2, z2 in _ptop(p2)]
    for s1, z1 in _ptop(p1):
        f1 = float(z1)
        for s2, f2, z2 in b:                       # (_pbest inline: the innermost loop of a depth analysis)
            sig, v = s1 ^ s2, f1 + f2
            if v > (best[sig][0] if sig in best else NEG):
                best[sig] = (v, (z1, z2))
    return _pkeep(best, lambda zs: zs[0] + zs[1])


def _pjoin(ps):
    best = {}
    for p in ps:
        for sig, sz in p.items():
            _pbest(best, sig, float(sz), sz)
    return _pkeep(best, lambda sz: sz)


def _pfunc(par, s_in, s_out, odd, even):
    """phi(u)'s parity: an odd phi keeps odd numbers of u's components, an even one even numbers
    (with a mean), a generic one any number (products of up to three of them, the terms of phi's series that
    each component enters), of all the components u keeps."""
    rel = [(sig, sz - s_in) for sig, sz in _ptop(par)]
    f = [float(r) for _, r in rel]
    f0 = float(s_out)
    best = {}
    if not odd:
        _pbest(best, frozenset(), f0, ())
    for i, (a, ra) in enumerate(rel):
        if not even:
            _pbest(best, a, f0 + f[i], (ra,))
        for j in range(i, len(rel)):
            b, rb = rel[j]
            if not odd:
                _pbest(best, a ^ b, f0 + f[i] + f[j], (ra, rb))
            if not even:
                ab, fab = a ^ b, f0 + f[i] + f[j]
                for k in range(j, len(rel)):       # (_pbest inline)
                    sig, v = ab ^ rel[k][0], fab + f[k]
                    if v > (best[sig][0] if sig in best else NEG):
                        best[sig] = (v, (ra, rb, rel[k][1]))
    return _pkeep(best, lambda rs: functools.reduce(operator.add, rs, s_out))


def _det(r):
    """A deterministic value: no dependence on any Gaussian and a mean at its scale."""
    return r.kind in ("sca", "vec") and not r.dep and r.m >= r.s - 1e-9


def _exact_zero(r):
    """A record of an exact zero (not a spectral record, whose scale is NEG by construction)."""
    return r.kind not in SPECTRAL and float(r.top()) <= NEG / 2


def phi(s, m, dep, y, odd, even, transc):
    """phi of a value of scale s, mean m and dependences dep (Products.func; OM.func along each axis of an outer
    map): homogeneous of degree y (y s), or a transcendental read by its linear term (s); the mean an odd phi keeps,
    else one at its scale; each dependence through phi's slope, whose mean (lean, relative to its size) is its own
    unless phi is even and its slope odd: then the one it takes on an input of scale s with a mean m, E[sign(u)] ~
    m / s for a homogeneous phi and E[-sin(u)] ~ E[u] for cos while its input is small (cos(a x + a) x for a of
    n^-1/4), none for a centered input. Returns the scale, the mean and the dependences."""
    shift = ((1.0 if (transc or y is None) else y) - 1.0) * s
    lean = 0.0                                     # an odd or generic phi's slope has a mean of its own
    if even and transc:
        lean = m if float(m) < 0.0 else 0.0
    elif even:
        lean = m - s if float(m) < float(s) else 0.0
    out = s + shift
    slopes = {z: (d + shift, plus(plus(db, shift), lean)) for z, (d, db) in dep.items()}
    return out, plus(m, shift) if odd else out, slopes


def _dep_join(dst, src):
    """Dependences src joined into dst: each Gaussian's at the larger of its sizes (a sum's, a join's)."""
    for z, (d, db) in src.items():
        d0, db0 = dst.get(z, (NEG, NEG))
        dst[z] = (max(d0, d), max(db0, db))


class OM:
    """An elementwise function of an outer-product matrix (TP's outer nonlinearity, Adam's update):
    entry (i, j) a function of row i's and column j's factors. s: entry scale; rm, cm: the scale of
    an entry's mean over rows with the column held fixed, and over columns with the row held fixed;
    rdep, cdep: {z: (d, db)} dependences on fresh Gaussians along rows and along columns, db the
    size of the mean slope over that axis with the other index held fixed (a column sum keeps
    row i's own factors fixed, so sign(delta_i x_j) still sums coherently against x)."""

    __slots__ = ("s", "rm", "cm", "rdep", "cdep")

    def __init__(self, s=NEG, rm=NEG, cm=NEG, rdep=None, cdep=None):
        self.s, self.rm, self.cm = s, rm, cm
        self.rdep, self.cdep = dict(rdep or {}), dict(cdep or {})

    def shifted(self, c):
        sh = lambda x: plus(x, c)
        return OM(self.s + c, sh(self.rm), sh(self.cm), {z: (d + c, sh(db)) for z, (d, db) in self.rdep.items()},
                  {z: (d + c, sh(db)) for z, (d, db) in self.cdep.items()})

    def transposed(self):
        return OM(self.s, self.cm, self.rm, self.cdep, self.rdep)

    @staticmethod
    def of_outer(u, v):
        """u v^T: a row's factor u_i, a column's v_j."""
        return OM(u.s + v.s, plus(u.m, v.s), plus(u.s, v.m),
                  {z: (d + v.s, plus(db, v.s)) for z, (d, db) in u.dep.items()},
                  {z: (d + u.s, plus(db, u.s)) for z, (d, db) in v.dep.items()})

    @staticmethod
    def grouped(oms):
        """Outer maps merged by the axes along which they depend on a Gaussian (none, rows, columns, both), each group
        keeping its own mean: exp(M) = 1 + (exp(M) - 1) keeps its constant part apart from the part that varies, and
        exp(M) y, with y along the columns, keeps the constant part's y apart from M's. Maps of one group merge, and
        their mean is the largest of theirs (MATH.md §10: exp(M) M + M is read as centered)."""
        groups = {}
        for o in oms:
            groups.setdefault((bool(o.rdep), bool(o.cdep)), []).append(o)
        return [OM.merged(groups[k]) for k in sorted(groups)]

    @staticmethod
    def merged(oms):
        oms = [o for o in oms if o.s > NEG / 2]
        if not oms:
            return OM()
        out = OM(max(o.s for o in oms), max(o.rm for o in oms), max(o.cm for o in oms))
        for o in oms:
            _dep_join(out.rdep, o.rdep)
            _dep_join(out.cdep, o.cdep)
        return out

    def func(self, y=None, odd=False, even=False, transc=False):
        """phi of every entry, by the vector's rule (Products.func): an even phi's slope has the mean it takes on an
        input with a mean (records.phi), here a row's mean for what comes through the rows and a column's for the
        columns."""
        s, rm, rdep = phi(self.s, self.rm, self.rdep, y, odd, even, transc)
        _, cm, cdep = phi(self.s, self.cm, self.cdep, y, odd, even, transc)
        return OM(s, rm, cm, rdep, cdep)


class R:
    """A record: what the calculus knows about one value of the program, by kind.

      'sca'    no scaled axis: s, the log-size of the value in the size symbol, m, that of its mean (NEG where the
               mean is zero), and dep, its dependences on fresh Gaussians, z -> (d, db) (d: the size of the part
               that depends on z, db: of its mean derivative times z's size)
      'vec'    one scaled axis, wax (or 'slot', a scan's slots): s, m and dep per entry
      'pred'   a comparison: s and m its indicator's as a number, dep its step's, and outer [(v, threshold)] the
               value it steps in with the threshold it remembers (an exact zero R('sca'), the other operand, or None
               where a combination keeps none); name 'true'/'false' where it is decided, at a typical step or by
               whether the value it guards is an exact zero
      'mat'    two scaled axes: an initial matrix (name, its scale sig, src: value axis -> source axis), its learned
               outer products outer [(u, v)], u along value axis 0, and elementwise functions of them oms (Adam's
               update); flat where the matrix is raveled into one axis, nsc for a scaling along one axis
      'had'    an entrywise product of two matrices outer [(A, B)], kept whole for a sum over both axes (sq: a square)
      'stack'  an unrolled scan's per-step outputs, items
      SPECTRAL an eigendecomposition's records (spectral.py: sp, ev, tr)

    Every kind may carry terms, [(degree vector, record)], the value's part from each origin (MATH.md §5); a
    product keeps its factors and a deterministic scale c and a sum its summands, which a carry's increment reads
    (Loops.increment); one is d where the value is 1 + d (Interp.near_one, cancel_ones)."""

    __slots__ = ("kind", "s", "m", "dep", "wax", "name", "sig", "src", "outer", "factors", "c", "summands", "uid",
                 "oms", "nsc", "items", "par", "flat", "terms", "ops", "cases", "sp", "ev", "tr", "one", "one_site",
                 "sq", "val", "safe", "small", "nonneg", "neg_of", "of", "copy_of", "moved", "imap", "place", "logn",
                 "table", "side")

    def __init__(self, kind, s=NEG, m=NEG, dep=None, wax=None, name=None, sig=0.0, src=None, outer=None,
                 factors=None, c=0.0, summands=None, oms=None, nsc=None, flat=False, items=None, par=None, sq=False):
        self.kind, self.s, self.m, self.dep, self.wax = kind, s, m, dict(dep or {}), wax
        self.name, self.sig, self.src, self.outer = name, sig, src, list(outer or [])
        self.oms = list(oms or [])                # outer maps (elementwise functions of outer products)
        # a product keeps its factors (leaf or sum records) and a deterministic scale c, a sum its
        # terms, so a moment can pair a factor that two products share (Var(w) E[x y])
        self.factors, self.c, self.summands = factors, c, summands
        self.uid = next(_ids)                     # a permanent identity for memo keys (ids get reused)
        self.items = items                        # kind 'stack': the per-step records of an unrolled scan's output
        self.par = par                            # parity components (None: as records._par reads it)
        self.flat = flat                          # a matrix raveled into one merged axis (vdot)
        self.terms = None                         # [(degree vector, record)], the value's terms (MODE.terms)
        self.ops = None                           # a sum's two operands (MODE.terms): a carry's increment
        self.cases = None                         # a select's cases (MODE.terms): what each adds to a carry
        self.table = False                        # its cases each in entries of their own (table)
        self.side = None                          # kind 'pred': where the value holds, 'below' its threshold or 'above'
        self.sp, self.ev, self.tr = None, None, False   # spectral records (MATH.md §8): parts, span, transposed
        # a value known to be 1 + d (a literal 1, 1 - r, exp(g)): d, and the site of the exponential
        # whose output it is, which a scan's carry may compound instead (Interp.near_one)
        self.one, self.one_site = None, None
        # kind 'mat': the initial matrix scaled entrywise along a value axis, {axis: vector record}
        # (weight normalization's diag(g / |V_i|) V), applied where the matrix meets a vector
        self.nsc = nsc
        self.sq = sq                               # kind 'had': a record times itself (a square)
        # what is known exactly of the value, carried where a layout moves it: a scalar literal's value (val), a
        # numerical safeguard taken in its limit (safe, and small for an epsilon or a floor), a value that cannot be
        # negative (nonneg), and the record a negation negates (neg_of: -x's x, or the comparison that a not or an
        # inequality of positions negates, where it fails)
        self.val = self.neg_of = None
        self.safe = self.small = self.nonneg = False
        # the value this one is a piecewise polynomial of with coefficients, entry by entry (0.01 u, u / 100, u - 0.99
        # u, |u|, max(u, 0), u * u, a bfloat16 round trip of u: Interp.function_of_one), so that a select of such cases
        # by u's own step, or a sum of u with a nonlinear one, is one instruction of u (Terms._self_select,
        # Terms._one_value_sum)
        self.of = None
        self.copy_of = None                        # a copy's source, another array read at its scales (copied)
        # (lo, hi), the range over the entries of c where an entry is c log n beside a value of order one: the logarithm
        # of a value of scale n^s holds s log n (Interp's log rule), which sums add, a negation flips, a coefficient
        # scales, a select or a prefix sum spreads into a range, and an exponential turns into the factor n^c of its
        # largest entry, which a reading of the logarithm at order one would lose (exp(x - logsumexp(x)) is a softmax)
        self.logn = None
        self.moved = False                         # a copy whose entries were re-indexed: another variable too
        # where a copy's entries come from in its source (imap: the flat index of the source's entry each holds, -1 for
        # none), and where a placement's come from in its operands (place: the operand and entry each holds), read off
        # the program's own instruction on the indices (Interp.index_maps, Interp.placed): what entries of a loop's
        # carry a value holds (entries)
        self.imap = self.place = None

    def top(self):
        if self.kind == "stack":
            return max((r.top() for r in self.items), default=NEG)
        if self.kind == "had":
            return max((a.top() + b.top() for a, b in self.outer), default=NEG)
        if self.kind == "mat":
            return max([self.init_scale()] + [u.s + v.s for u, v in self.outer] + [o.s for o in self.oms])
        return self.s

    def init_scale(self):
        """A matrix's initial part, its entries' scale: its own (sig) times its scalings along value axes (weight
        normalization's g / |V_i|), NEG for a matrix with none."""
        return NEG if self.name is None else self.sig + sum(v.top() for v in (self.nsc or {}).values())


def transposed(r):
    """A matrix record with its two value axes exchanged (a transpose, an F-order ravel, the second side of a crossed
    contraction): its outer terms (v, u), its outer maps transposed, its initial matrix's source axes and scalings
    swapped."""
    return R("mat", name=r.name, sig=r.sig, src=tuple(reversed(r.src)) if r.src else None,
             outer=[(v, u) for u, v in r.outer], oms=[o.transposed() for o in r.oms],
             nsc={1 - k: v for k, v in r.nsc.items()} if r.nsc else None)


def shifted(r, c):
    """r times a deterministic scalar of scale c."""
    if c <= NEG / 2:
        return R(r.kind, wax=r.wax)
    dep = {z: (d + c, plus(db, c)) for z, (d, db) in r.dep.items()}
    if r.kind == "mat":
        out = R("mat", name=r.name, sig=r.sig + c, src=r.src, outer=[(shifted(u, c), v) for u, v in r.outer],
                oms=[o.shifted(c) for o in r.oms], nsc=r.nsc, flat=r.flat)     # 0.5 W.ravel() is raveled still
    elif r.kind == "had":
        out = R("had", outer=[(shifted(a, c), b) for a, b in r.outer], sq=r.sq)
    elif r.kind != "vec":
        out = R(r.kind, r.s + c, plus(r.m, c), dep, wax=r.wax)
    elif r.summands is not None:
        out = R("vec", r.s + c, plus(r.m, c), dep, wax=r.wax, summands=[shifted(t, c) for t in r.summands])
    else:
        fs, c0 = _fac(r)
        out = R("vec", r.s + c, plus(r.m, c), dep, wax=r.wax, factors=fs, c=c0 + c)
    if r.par is not None:
        out.par = {sig: sz + c for sig, sz in r.par.items()}
    if MODE.terms and r.terms:
        with _off():
            out.terms = [(dv, shifted(p, c)) for dv, p in r.terms]
    return out


def _osig(r):
    if isinstance(r, _Sum) and r.live is not None:
        # a sum of vectors and scalars, by its live summands: one is the sum itself, several a vector if any is one
        kind = "vec" if any(t.kind == "vec" for t, _ in r.live) else "sca"
        return (kind, frozenset(z.key for t, _ in r.live for z in t.dep))
    r = _built(r)
    return (r.kind, frozenset(z.key for z in r.dep))


class _Sum:
    """A sum of shifted records not yet added, [(record, shift)] (shift None: the record as it is): the
    sum's scale and the Gaussians it depends on are read off its summands, so merged_outer can rank a
    matrix product's candidate terms and build only the ones it keeps."""

    __slots__ = ("parts", "live", "out")

    def __init__(self, parts):
        self.parts, self.out = parts, None
        if all(r.kind in ("vec", "sca") for r, _ in parts):
            self.live = [(r, float(r.s) if sh is None else (float(r.s) + float(sh) if sh > NEG / 2 else NEG))
                         for r, sh in parts]
            self.live = [(r, s) for r, s in self.live if s > NEG / 2]
        else:
            self.live = None
            self.build()

    def build(self):
        if self.out is None:
            self.out = joined(*[r if sh is None else shifted(r, sh) for r, sh in self.parts])
        return self.out

    def top(self):
        return self.out.top() if self.live is None else max((s for _, s in self.live), default=NEG)


def _built(x):
    return x.build() if isinstance(x, _Sum) else x


def merged_outer(terms, keep=8):
    """Outer-product terms grouped by what their row and column records depend on, each group kept
    at its largest term (components with one factor set merge the same way),
    so a polynomial in a low-rank matrix (Newton-Schulz) stays a few terms."""
    best = {}
    for u, v in terms:
        k = (_osig(u), _osig(v))
        if k not in best or float(u.top()) + float(v.top()) > float(best[k][0].top()) + float(best[k][1].top()):
            best[k] = (u, v)
    return sorted(best.values(), key=lambda t: float(t[0].top()) + float(t[1].top()), reverse=True)[:keep]


def relaid(r, wax, kind=None):
    """r with its axes moved (a layout op): the same record, its parts kept, so moments still see a
    product's factors and a sum's terms. A stack (an unrolled scan's outputs) moves item by item."""
    if r.kind == "stack":
        return R("stack", items=[relaid(t, wax, kind) for t in r.items])
    if r.kind in ("mat", "had") or (wax == r.wax and kind in (None, r.kind)):
        # laid out so already, or a matrix, whose value axes are its own (its initial matrix, outer products and outer
        # maps, or the two factors of an entrywise product): a layout op on its other axes keeps it whole, where
        # rebuilding it from a vector's fields would leave an empty matrix (linear attention's state came out zero)
        return r
    out = R(kind or r.kind, r.s, r.m, r.dep, wax=wax, factors=r.factors, c=r.c, summands=r.summands, par=r.par)
    out.val, out.safe, out.small, out.nonneg, out.neg_of, out.logn = r.val, r.safe, r.small, r.nonneg, r.neg_of, r.logn
    out.cases, out.table = r.cases, r.table       # a join of alternatives moved is one of its cases still
    if out.kind == "pred":
        # a comparison moved keeps its step, its guard's name and the side of its threshold (a transpose: either)
        out.name, out.outer, out.side = r.name, r.outer, r.side
    if MODE.terms and r.terms:
        with _off():
            out.terms = [(dv, relaid(p, wax, kind)) for dv, p in r.terms]
    if r.one is not None:
        out.one = relaid(r.one, wax, kind) if r.one.kind in ("vec", "stack") else r.one
    out.one_site = r.one_site
    return out


def _joined_mats(rs, mats, parts=True, value_axes=None):
    """A sum with matrices among its records: a vector along one of the matrix's value axes (value_axes: the two, where
    the instruction tells them) the outer product of it and a constant along the other, keeping its mean and
    dependences (z[:, None], a softmax's row sums subtracted in its backward), and a scalar, or a vector whose axis is
    not told, a constant outer map of its scale; the matrices' outer terms and outer maps merged, and the initial
    matrix of the largest effective scale kept by name (two of them at one scale, or one plus its own transpose,
    refused)."""
    consts = [_added_map(r, value_axes) for r in rs if r.kind != "mat" and r.s > NEG / 2]
    atoms = [r for r in mats if r.name is not None]
    eff = R.init_scale
    a = max(atoms, key=eff) if atoms else None
    if a is not None and any(r.name == a.name and tuple(r.src) != tuple(a.src) for r in atoms):
        # an initial matrix plus its own transpose (a symmetric or skew parametrization): one record keeps one
        # orientation, so a later use in the other one would not pair
        raise Refused("a sum of an initial matrix and its own transpose")
    if a is not None and any(r.name != a.name and eff(r) > eff(a) - 1e-9 for r in atoms):
        # two different initial matrices at one scale: the sum keeps one name, so a later use of the other one
        # (A^T applied to (B + A) x) would not pair with it, and which one is kept would follow the operands' order
        raise Refused("a sum of two different initial matrices at one scale (a weight written as a sum of weights, as "
                      "a static hypernetwork's sum_k a_k W_k is, or a weight perturbed by a random matrix the program "
                      "draws, as weight noise and optax.add_noise's are): a record holds one initial matrix (MATH.md "
                      "§10). A perturbation of rank one (u v^T of two drawn vectors), noise on a vector parameter and "
                      "noise of a fixed shape over the batch size are read")
    nsc = None
    if a is not None:
        same = [r for r in atoms if r.name == a.name]
        if any(r.nsc for r in same):
            # one initial matrix scaled along its axes in each summand: diag(r1) V + diag(r2) V is
            # diag(r1 + r2) V, an unscaled summand's scale being one, and along two axes each axis
            # takes the sum of its scales (diag(r1) V diag(c1) + diag(r2) V diag(c2) at most
            # diag(r1 + r2) V diag(c1 + c2), entry by entry, which is what the exponents need)
            axes = sorted(set().union(*[set((r.nsc or {}).keys()) for r in same]))
            one = R("vec", 0.0, 0.0, wax=0)
            nsc = {ax: joined(*[shifted((r.nsc or {}).get(ax, one), (r.sig - a.sig) if ax == axes[0] else 0.0)
                                for r in same]) for ax in axes}
    oms = OM.grouped([o for r in mats for o in r.oms] + consts)
    out = R("mat", name=a.name if a else None, sig=a.sig if a else 0.0, src=a.src if a else (0, 1),
            outer=merged_outer([t for r in mats for t in r.outer]), oms=oms, nsc=nsc)
    if parts and len(rs) > 1:
        # a trained weight minus its start is its change
        out.summands = _capped([t for r in rs for t in _items(r)], value_axes)
    out.logn = _logs(rs) if parts else _either_logs(rs)
    return out


def _added_map(r, value_axes):
    """A scalar or a vector added to a matrix as an outer map: a vector along one of the value axes is the outer product
    of it and a constant along the other, a scalar (or a vector whose axis is not told) a constant of its scale."""
    if r.kind == "vec" and value_axes is not None and r.wax in value_axes:
        one = R("vec", 0.0, 0.0)
        return OM.of_outer(r, one) if value_axes.index(r.wax) == 0 else OM.of_outer(one, r)
    return OM(r.s, r.s, r.s)


def _logs(rs):
    """The log n that a sum of rs holds (R.logn), None where none of them holds one: the ranges added."""
    logs = [r.logn for r in rs if r.logn is not None]
    return (sum(lo for lo, _ in logs), sum(hi for _, hi in logs)) if logs else None


def _sentinel(r):
    """1 or -1 for a sentinel, a numerical safeguard above 1e6 in magnitude whose value the program fixes (a literal,
    or a constant array of one value), taken in its limit as an infinity of its sign, else 0 (a mask's bias,
    where(m, 0, -1e9), holds two values and is none)."""
    if not r.safe or r.small or r.val is None:
        return 0
    return 1 if r.val > 0 else -1


def _either_logs(rs):
    """The log n of one of rs in each entry (a select, a concatenation): the range over the cases, a case with none
    holding 0, None where none holds one. A sentinel case (-1e9, -inf) is a limit, no value of its own: the
    exponential of it is zero."""
    if all(r.logn is None for r in rs):
        return None
    live = [r.logn if r.logn is not None else (0.0, 0.0) for r in rs if not _sentinel(r)]
    return (min(lo for lo, _ in live), max(hi for _, hi in live)) if live else None


def _scaled_logs(logn, k):
    """A log n range times a constant k (k logarithms added, a coefficient): its ends swap for a negative k."""
    if logn is None:
        return None
    a, b = logn[0] * k, logn[1] * k
    return (min(a, b), max(a, b))


def _items(r):
    """A sum's summands, or the record itself."""
    return r.summands if r.summands is not None else [r]


def _fac(r):
    """A product's factors and its deterministic scale (R.factors, R.c), or the record itself at scale 0."""
    return (r.factors, r.c) if r.factors is not None else ([r], 0.0)


def _capped(summands, value_axes=None):
    """A sum's summands, at most MAX_SUMMANDS: a running scan's carries passed through and the largest, the rest one
    summand that pairs through its dependences, as every variable does (a dropped summand would take the pairings it
    carries with it: Newton-Schulz's later iterates, whose rows still lie along the inputs the update was computed
    from). value_axes: a matrix sum's, which place a vector in its tail as they place it in the sum (joined)."""
    if len(summands) <= MAX_SUMMANDS:
        return summands
    keep = [t for t in summands if t.uid in MODE.protect]
    rest = sorted((t for t in summands if t.uid not in MODE.protect), key=lambda t: float(t.top()), reverse=True)
    k = max(MAX_SUMMANDS - len(keep) - 1, 1)
    tail = rest[k:]
    if len(tail) > 1:
        tail = [joined(*[_flat(t) for t in tail], exact=False, value_axes=value_axes)]
    return keep + rest[:k] + tail


def _cancelled(rs):
    """The summands of a sum with each value and its own negation removed, x0 - (x0 + d) = -d exactly (the same record
    is the same value, and Interp.negated links a negation to it), or None where nothing cancels. A comparison's
    complement (1(p) + 1(not p) = 1) is no negation of a value."""
    value = lambda t: t.kind in ("vec", "sca", "mat")
    items = [t for r in rs for t in _items(r)]
    held = {id(t) for t in items}
    if not any(t.neg_of is not None and id(t.neg_of) in held for t in items):
        return None                               # no summand's negation among them
    gone = set()
    for i, t in enumerate(items):
        if i in gone or not value(t):
            continue
        j = next((j for j in range(i + 1, len(items)) if j not in gone and value(items[j])
                  and (items[j].neg_of is t or t.neg_of is items[j])), None)
        if j is not None:
            gone.update((i, j))
    return [t for i, t in enumerate(items) if i not in gone] if gone else None


def _joined(*rs, parts=True, value_axes=None):
    # a zero matrix (an empty record) adds nothing, and must not make the other terms matrices; parts: keep the
    # summands (a join of alternatives, or a sum's tail merged into one term, keeps none)
    rs = [r for r in rs if not (r.kind == "mat" and float(r.top()) <= NEG / 2)] or [R("sca")]
    mats = [r for r in rs if r.kind == "mat"]
    if mats:
        return _joined_mats(rs, mats, parts, value_axes)
    rs = [r for r in rs if r.s > NEG / 2]
    if not rs:
        return R("sca")
    if len(rs) == 1:
        return rs[0]
    vec = any(r.kind == "vec" for r in rs)
    out = R("vec" if vec else rs[0].kind, max(r.s for r in rs), max(r.m for r in rs),
            wax=next((r.wax for r in rs if r.wax is not None), None))
    if parts and vec and all(r.kind in ("vec", "sca") for r in rs):
        # a sum's terms, a scalar term broadcast along the vector's axis (a carry plus a rate times
        # (a fixed value minus the carry) keeps the carry's own term, so its decay is seen)
        out.summands = _capped([t if t.kind == "vec" else relaid(t, out.wax, "vec") for r in rs for t in _items(r)])
    # log a + log b + x holds the two logarithms' log n, and one of log a or log b the larger
    out.logn = _logs(rs) if parts else _either_logs(rs)
    for r in rs:
        _dep_join(out.dep, r.dep)
    if any(r.par is not None for r in rs):
        out.par = _pjoin(_par(r) for r in rs)
        _mean_part(out)
    return out


def joined(*rs, exact=True, value_axes=None):
    """A sum of records: every scale the larger, dependences merged (and terms, the union), a summand and its own
    negation cancelled and the summands kept (exact); exact=False joins without either (alternatives, either, or the
    summands past the cap, _capped). value_axes: a matrix sum's two value axes, which place its vectors."""
    rest = _cancelled(rs) if exact else None
    if rest is not None:
        if not rest:                              # x - x: an exact zero
            v = next((r for r in rs if r.kind == "vec"), None)
            return R("mat") if any(r.kind == "mat" for r in rs) else R("vec", wax=v.wax) if v is not None else R("sca")
        rs = rest
    out = _joined(*rs, parts=exact, value_axes=value_axes)
    if MODE.terms and any(r.terms for r in rs) and not any(out is r for r in rs):
        live = [r for r in rs if r.kind == "mat" or r.s > NEG / 2]
        out.terms = _pnorm([t for r in live for t in _parts(r)], exact)
    return out


def either(*rs, value_axes=None):
    """One of rs, whichever a branch, a select by a table of flags, a maximum or a comparison's side takes: the scales
    of the largest, the dependences and terms of all, its cases recorded and no summands, since it is no sum, and a
    record of its own even where one case alone is live (cond(p, x, 0) is not x). value_axes: as joined's."""
    out = joined(*rs, exact=False, value_axes=value_axes)
    if any(out is r for r in rs):
        out = _alias(out)
    out.summands, out.ops, out.cases, out.table = None, None, rs, False
    out.one = out.one_site = None
    # one of them in each entry: no value's negation or copy, and a literal only where every case is that literal
    out.neg_of = out.copy_of = out.of = None
    out.moved, out.imap, out.place = False, None, None
    if out.val is not None and any(r.val != out.val for r in rs):
        out.val = None
    return out


def table(*rs):
    """Each of rs in entries of its own, a table of a value's powers by exponents the program fixes (RoPE's base **
    (-arange(0, d, 2) / d), an activation's polynomial features, Interp._rule_pow): a family of values, one of them in
    each entry as either's, every one of them there. An instruction entry by entry on a table and values that are no
    table is each member's (Interp.apply), so that the reciprocal of its entry of power 0 is 1 whatever the base, and
    any other instruction reads it as one of its members (Interp.apply). A select's or a branch's cases are no table:
    one may be taken only where the program discards it (the guard of a safe division, where(m, a / where(m, d, 1),
    0))."""
    out = either(*rs)
    out.table = True
    return out
