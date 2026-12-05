"""Exact symmetries of a training program, by a scaling analysis of its instructions.

A symmetry is a direction in the space of hyperparameter exponents (the initialization scale of
every parameter and every hyperparameter) along which the program computes exactly the same loss,
such as a branch multiplier traded against the initialization, learning rate and epsilon of the
weights it multiplies. The principle cannot choose along a symmetry, so the gauge fixes it. Every
other direction changes the program, and the requirements either select a point along it or leave
an interval of answers (non-uniqueness, which AutoP reports).

Rescaling the hyperparameters by c^v leaves the loss unchanged exactly when every value x of the
program can be rescaled by c^(a_x) consistently with every instruction: a product adds exponents
(a_out = a_x + a_y), a quotient subtracts them, a sum, a comparison or a max needs its operands at
one exponent, a power y multiplies it by y, a layout or linear instruction keeps it, and the input
of a transcendental instruction (exp, tanh, log, ...) and every literal other than zero are
dimensionless (exponent 0). The loss is dimensionless. The solutions of this homogeneous linear
system, projected onto the hyperparameter exponents, are the symmetries. A numerical safeguard that
the program adds, selects or compares with (a normalization's epsilon, a mask's sentinel, a floor of
-inf) is part of its instruction and pins nothing, as in the principle (MATH.md §7): the scale of a
residual stream that only normalizations read is then a symmetry, which the gauge fixes. A literal of
order one (the 1 in 1 - beta^t) pins what it is added to.
"""
import numpy as np

from .trace import CALLS, call_jaxpr, evaluate, init_key, is_float, isdt
from .prims import COMPARE, HOMOGENEOUS, LINEAR as _LINEAR, PRODUCT, SAME, SUM, is_safeguard

# each output at its first operand's scale: the linear instructions, and maxima and sorts (a max pool over a window)
LINEAR = _LINEAR | {"reduce_max", "reduce_min", "sort", "cummax", "cummin", "reduce_window_max", "reduce_window_min"}
# operands at one exponent: the sums (but a split's pieces, LINEAR) and the maxima
EQUAL = (SUM - {"split"}) | {"max", "min", "clamp", "nextafter"}


class _System:
    def __init__(self, nfixed):
        self.n = nfixed               # unknowns 0..nfixed-1: the hyperparameter directions
        self.rows = []

    def new(self):
        self.n += 1
        return self.n - 1

    def eq(self, coefs):
        """sum_i c_i a_i = 0, with coefficient pairs [(unknown, c)] (None unknowns are exponent 0)."""
        row = {}
        for i, c in coefs:
            if i is not None and i is not SAFE and i is not ZERO_FREE:
                row[i] = row.get(i, 0.0) + c
        row = {i: c for i, c in row.items() if abs(c) > 1e-12}
        if row:
            self.rows.append(row)


ZERO_FREE = object()                  # a literal zero: scale-free, it pins nothing
SAFE = object()                       # a numerical safeguard, however it travels: part of its instruction


def _const_units(consts):
    """The unknowns of a jaxpr's closed-over constants, read as literals are (_literal): an array of zeros is
    scale-free (a BatchNorm's running mean at its start, which a program that never updates it subtracts as it is),
    an array of one numerical safeguard pins nothing (an epsilon the program closes over, which the calculus reads as a
    safeguard: Interp.constant), and any other constant has exponent 0 (as every one has where they are not at hand:
    _walk reads them as None)."""
    out = []
    for c in consts:
        try:
            a = np.asarray(c)
        except (TypeError, ValueError):               # a constant numpy cannot read (a typed PRNG key)
            out.append(None)
            continue
        number = a.size and isdt(a.dtype, np.number)
        one = number and isdt(a.dtype, np.floating) and np.all(a == a.flat[0])
        out.append(ZERO_FREE if number and not np.any(a) else
                   SAFE if one and is_safeguard(abs(float(a.flat[0]))) else None)
    return out


def _literal(v):
    """The unknown of a literal: ZERO_FREE for an exact zero, SAFE for a numerical safeguard, as the calculus reads
    one (prims.is_safeguard: an epsilon, a floor, a mask's sentinel; it pins nothing, also once passed into a call or
    laid out, as jnp.var's nan for too few samples is), None (exponent 0) otherwise."""
    x = np.asarray(v.val)
    if x.size and np.all(x == 0):
        return ZERO_FREE
    if x.size and all(is_safeguard(float(a)) for a in np.abs(np.asarray(v.val, dtype=np.float64)).ravel()):
        return SAFE
    return None


def _walk(jaxpr, sysm, env_in, consts_in=()):
    """Constraints of a jaxpr's instructions. env_in: the unknowns of its invars (and constvars).
    Returns the unknowns of its outvars."""
    def step(eqn, ins):
        name = eqn.primitive.name
        fl = [is_float(v) for v in eqn.invars]
        outs = [sysm.new() if is_float(v) else None for v in eqn.outvars]
        out = outs[0] if outs else None

        def same(a, b):
            if a is ZERO_FREE or b is ZERO_FREE or a is SAFE or b is SAFE:
                return
            sysm.eq([(a, 1.0), (b, -1.0)])

        if name in CALLS or name in ("scan", "while", "cond"):
            outs = _call(eqn, name, ins, outs, sysm) or outs
        elif name == "iota" or not any(is_float(v) for v in eqn.outvars) and name not in COMPARE:
            pass                         # positions, and what makes no float (a comparison ties its operands below)
        elif name in PRODUCT or name == "div":
            a, b = ins[0], ins[1]
            if a is ZERO_FREE or (b is ZERO_FREE and name != "div"):
                outs = [ZERO_FREE if o is not None else None for o in outs]   # a product with zero is zero
            else:
                sysm.eq([(out, 1.0), (a, -1.0), (b, 1.0 if name == "div" else -1.0)])
        elif name in EQUAL:
            # every float operand at the output's scale (a select's predicate is none), but a numerical safeguard the
            # program adds, selects or compares with (a normalization's epsilon, a mask's sentinel, a floor of -inf):
            # part of the instruction, it pins nothing (same), while a literal of order one (1 - beta^t's) sets a scale
            ops = [u for u, f in zip(ins, fl) if f]
            if name == "clamp":
                ops = [ins[1]]           # bounds are thresholds of the operand: pinned to its scale below
                same(ins[0], ins[1])
                same(ins[2], ins[1])
            elif ops and all(u is ZERO_FREE or u is SAFE for u in ops):
                # zeros and safeguards alone (zeros + zeros, a select of zeros) make a zero, or a safeguard
                outs = [(SAFE if SAFE in ops else ZERO_FREE) if o is not None else None for o in outs]
            for u in ops:
                same(u, out)
        elif name in SAME:
            # each operand passes through as its own output (device_put or an optimization barrier of several)
            outs = [u if o is not None and (u is ZERO_FREE or u is SAFE) else o for u, o in zip(ins, outs)]
            for u, o in zip(ins, outs):
                if o is not None and o is not u:
                    same(u, o)
        elif name in LINEAR or name == "split":
            src = next((u for u, f in zip(ins, fl) if f), None)
            if src is ZERO_FREE or src is SAFE:
                # a zero laid out (broadcast, reshaped) is still a zero: two carries that start from
                # one array of zeros (Adam's m and v) are not tied to one scale; a safeguard laid out is
                # still a safeguard
                outs = [src if o is not None else None for o in outs]
            else:
                for o in (outs if name == "split" else [out]):     # every piece of a split
                    same(src, o)
        elif name == "integer_pow" or name in HOMOGENEOUS or (
                name == "pow" and (y := getattr(eqn.invars[1], "val", None)) is not None and np.ndim(y) == 0):
            # x ** y, by a literal y (a homogeneous function by its degree), at y times x's exponent, a zero or a
            # safeguard passed on as itself (a varying exponent is a transcendental's, below)
            y = eqn.params["y"] if name == "integer_pow" else y if name == "pow" else HOMOGENEOUS[name]
            if ins[0] is ZERO_FREE or ins[0] is SAFE:
                outs = [ins[0] if o is not None else None for o in outs]
            else:
                sysm.eq([(out, 1.0), (ins[0], -float(y))])
        elif name in COMPARE:
            same(ins[0], ins[1])
        elif name == "eigh":             # eigenvectors are dimensionless, eigenvalues scale as the matrix
            sysm.eq([(outs[0], 1.0)])
            if ins[0] is not ZERO_FREE:
                sysm.eq([(outs[1], 1.0), (ins[0], -1.0)])
        else:                            # transcendental (or unknown, x ** y with y traced): dimensionless in and out
            for u in [x for x, f in zip(ins, fl) if f] + outs:
                sysm.eq([(u, 1.0)])
        return outs
    return evaluate(jaxpr, consts_in, env_in, step, lit=_literal)


def _call(eqn, name, ins, outs, sysm):
    P = eqn.params

    def tie(us, rs):
        # each unknown at the exponent of its value (a zero, scale-free, leaves it to the others)
        for u, r in zip(us, rs):
            if u is not None and r is not ZERO_FREE:
                sysm.eq([(u, 1.0), (r, -1.0)])
    if name in CALLS:
        jx, consts = call_jaxpr(eqn)
        res = _walk(jx, sysm, ins[max(len(ins) - len(jx.invars), 0):], _const_units(consts))
        # an output that is a zero or a safeguard is one still (it pins nothing)
        tie([None if r is SAFE else o for o, r in zip(outs, res)], res)
        return [r if o is not None and (r is ZERO_FREE or r is SAFE) else o for o, r in zip(outs, res)]
    if name == "scan":
        jx = P["jaxpr"].jaxpr
        nc, ncar = P["num_consts"], P["num_carry"]
        consts, carry, xs = ins[:nc], ins[nc:nc + ncar], ins[nc + ncar:]
        # the carry keeps one exponent across iterations: the body's carry in and out are tied to
        # the initial carry (an initial zero is scale-free: the body sets the exponent)
        cin = [sysm.new() if is_float(v) else None for v in jx.invars[nc:nc + ncar]]
        tie(cin, carry)
        res = _walk(jx, sysm, list(consts) + cin + list(xs), _const_units(P["jaxpr"].consts))
        tie(cin, res[:ncar])
        tie(outs, cin + res[ncar:])
    if name == "cond":
        for br in P["branches"]:
            tie(outs, _walk(br.jaxpr, sysm, ins[1:], _const_units(br.consts)))


def exact_symmetries(an, tol=1e-9):
    """The exact scaling symmetries of an analysis's program (its base-size trace): a basis
    (K x s, orthonormal columns, rows in the order of an.hypers) of the hyperparameter-exponent
    directions along which every instruction can be rescaled consistently with a dimensionless
    loss."""
    hidx = {k: i for i, k in enumerate(an.hypers)}
    K = len(hidx)
    sysm = _System(K)
    cj = an.pair.cj
    ins = []
    for role, name, kind in an.inputs:
        if role == "param":
            ins.append(hidx.get(init_key(name), ZERO_FREE if kind == "zero" else None))
        elif role == "hp":
            ins.append(hidx.get(f"hp:{name}"))
        else:
            ins.append(None)          # data: dimensionless
    outs = _walk(cj.jaxpr, sysm, ins, _const_units(cj.consts))
    sysm.eq([(o, 1.0) for o in outs[:1]])     # the loss is dimensionless
    A = np.zeros((len(sysm.rows), sysm.n))
    for r, row in enumerate(sysm.rows):
        for i, c in row.items():
            A[r, i] = c
    # the null space of A, projected onto the hyperparameter coordinates
    _, sv, vt = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(sv > tol * max(sv[0] if len(sv) else 1.0, 1.0)))
    P = vt[rank:, :K].T               # the null space's n - rank directions on the K hyperparameters
    u, s, _ = np.linalg.svd(P, full_matrices=False)
    return u[:, s > 1e-8]


def describe(basis, hypers, tol=1e-6):
    """Each symmetry as {hyperparameter: coefficient} in reduced row echelon form (few nonzeros,
    leading coefficient 1)."""
    M = basis.T.copy()
    r = 0
    for c in range(M.shape[1]):
        if r == M.shape[0]:
            break
        p = max(range(r, M.shape[0]), key=lambda i: abs(M[i, c]))
        if abs(M[p, c]) < tol:
            continue
        M[[r, p]] = M[[p, r]]
        M[r] /= M[r, c]
        for i in range(M.shape[0]):
            if i != r:
                M[i] -= M[i, c] * M[r]
        r += 1
    return [d for d in ({k: round(float(x), 3) for k, x in zip(hypers, row) if abs(x) > tol} for row in M) if d]
