"""A training program traced at two sizes, and its requirements at given exponents.

program_at(sizes) -> (fn, (params, data, hp)), fn(params, data, hp) the whole training program, returning a
loss of the trained parameters. The hyperparameters are the initialization scale of every parameter leaf
('init:<leaf>') and every scalar leaf of hp ('hp:<path>'); their exponents as the program writes them are
measured from the two traces. Program.run(theta) interprets the program on the calculus with every
exponent moved by theta from the program as written, and returns what the search reads (Ctx): the
requirements of the principle at every nonlinear instruction, each decay's rate at its own scale, and
the gauge (each parameter's first output)."""
import contextlib
import gc
import re
from collections import namedtuple

import jax.numpy as jnp
import numpy as np

from .calculus import D, MODE, Gen, Interp, NEG, R, Refused, Z
from .prims import EXPONENTIAL, OWN_SCALE
from .calculus.records import NonlinearExponent, _bare, _origin, hps, is_label
from .calculus.terms import decay_key
from .trace import RATIO, SEP, classify, init_key, is_lit, leaves, rms, smooth, snap, trace_pair, warn


# what the user is told where an evaluation reads nothing, by its outcome (Ctx.outcome)
TOLD = {"growing": "diverged", "refused": "refused", "no reading": "diverged", "no fixed point": "unsettled",
        "unsettled": "unsettled"}


class Lin:
    """An affine function of the exponents, c + sum v[k] theta[k]: one piece of a requirement."""
    __slots__ = ("c", "v", "_k", "_vt", "_vv")

    def __init__(self, c=0.0, v=None):
        self.c = float(c)
        self.v = {k: float(x) for k, x in (v or {}).items() if x != 0.0}
        self._k, self._vt, self._vv = None, None, 0.0

    @staticmethod
    def _new(c, v):
        """c a float, v a dict without zeros that nobody mutates (a Lin is immutable: v may be shared)."""
        o = object.__new__(Lin)
        o.c, o.v, o._k, o._vt, o._vv = c, v, None, None, 0.0
        return o

    def __neg__(self):
        return Lin._new(-self.c, {k: -x for k, x in self.v.items()})

    def __sub__(self, o):
        if not o.v:
            return Lin._new(self.c - o.c, self.v)
        v = dict(self.v)
        for k, x in o.v.items():
            y = v.get(k, 0.0) - x
            if y != 0.0:
                v[k] = y
            else:
                del v[k]
        return Lin._new(self.c - o.c, v)

    def val(self, th):
        if self._vt is th:
            return self._vv
        t = 0
        for k, x in self.v.items():
            t += x * th.get(k, 0.0)
        v = self.c + t          # in the order of the original sum, so ties resolve as they always have
        self._vt, self._vv = th, v
        return v

    def grad(self, idx):
        """The slopes as a vector over the exponents, idx {exponent: its position}."""
        g = np.zeros(len(idx))
        for k, x in self.v.items():
            g[idx[k]] = x
        return g

    def key(self):
        if self._k is None:
            self._k = (round(self.c, 9), tuple(sorted((k, round(x, 9)) for k, x in self.v.items())))
        return self._k

    def __repr__(self):
        return "Lin(" + " ".join([f"{self.c:+g}"] + [f"{x:+g}*{k}" for k, x in sorted(self.v.items())]) + ")"

    def __str__(self):
        """As a requirement's label reads it: -0.75 + init:w."""
        out = f"{self.c:g}" if self.c or not self.v else ""
        for k, x in sorted(self.v.items()):
            mag = "" if abs(x) == 1 else f"{abs(x):g} "
            out += (f" {'-' if x < 0 else '+'} " if out else ("-" if x < 0 else "")) + mag + k
        return out


# a requirement: the least of its affine pieces (Lin, in the offsets from the program as written) must be >= 0;
# label names it ('term:<instruction>:<origin>', 'scale:<instruction>', 'term:decay' or 'scale:decay')
# over: what each piece holds the term against, the name of another term of its instruction's input, or "" (the
# instruction's own scale, its input's level, or in a merged requirement the term's own origin)
Requirement = namedtuple("Requirement", "pieces label over")


# an instruction's output as a requirement's label names it: tanh#3, and eigh#4/span for one block of an
# eigendecomposition's
LABEL = r"[a-z_0-9]+#\d+(?:/\w+)?"


def term_origins(label):
    """A term's origins, from its label term:<instruction>:<origins>, and "" for any other requirement (a decay's
    label, term:decay:<exponent>, names an exponent, which may read init:w, and no origin)."""
    parts = label.split(":", 2)
    return parts[2] if parts[0] == "term" and len(parts) == 3 and parts[1] != "decay" else ""


def initial_only(origins):
    """A term made of initial weights (and earlier nonlinear outputs) alone: no learned change, gradient,
    hyperparameter or remainder among its origins."""
    os_ = origins.split(",")
    return any(o.startswith("init:") for o in os_) and all(o.startswith("init:") or is_label(o) for o in os_)


def learned(label):
    """Whether a requirement's term carries learning: every requirement but a term of the network at initialization
    alone, which the principle's order lets fall short first (by label, wherever the search stands)."""
    return not initial_only(term_origins(label))


class Ctx:
    """What the search reads from one interpretation at offsets th from the exponents as written: requirements,
    [Requirement]; gauge, {parameter: Lin of its first output's scale}; forward, the hyperparameters the network
    reads; shared, the optimizer's hyperparameters that scale the learned changes of several parameters, {hp:
    [parameters]}; where, {an instruction's label: where the program wrote it}; at, {a requirement's label: {where the
    program wrote one of its instructions: the requirement's pieces there}}."""

    def __init__(self, th):
        self.th = dict(th)
        self.requirements, self.gauge, self.forward, self.shared, self.where, self.at = [], {}, set(), {}, {}, {}
        self.over_steps = False                   # the size is the number of training steps (Interp.over_steps)
        self.stepped = 0                          # the calls of one gradient-taking body outside every loop
        # where it reads nothing: the interpreter's outcome (Interp.outcome), "refused" (an instruction the calculus
        # has no rule for) or "no reading" (an exponent outside its linear algebra), and the error the user is told
        self.outcome, self.error = None, ""

    def requirement(self, label):
        """The requirement a label names, as a user counts it: its degrees' marks dropped (a term carried past the cap,
        ~merged and ^*, is the term) and each instruction it names at the line the program wrote it (the loss inside the
        training step and once more at the end, max#2 and max#41, are one)."""
        label = label.removesuffix("~merged").replace("^*", "")
        return re.sub(LABEL, lambda m: self.where.get(m.group(0)) or m.group(0), label)

    def failing(self, label):
        """Where the program wrote the instructions at which a label's requirement falls short here, worst first: one
        label is read at several instructions (a softmax's max and its exponential, tanh(z) and tanh(z / n)), some of
        which hold."""
        worst = {w: min(min(p.val(self.th) for p in req.pieces) for req in reqs)
                 for w, reqs in self.at.get(label, {}).items()}
        return sorted((w for w, v in worst.items() if v < -1e-4), key=lambda w: (worst[w], w))

    def leading(self, label):
        """The term that a label's term falls short of where it falls shortest here, the one that leads its
        instruction's input (often the one that grew), or "" where it falls short of the instruction's own scale or
        holds. Of a tie a term comes before the input's level (Requirement.over), and of tied terms the first by name (a
        learned change dW before an initial value init and the data rest), whatever order the program wrote them in."""
        pieces = [(round(p.val(self.th), 6), name == "", name) for reqs in self.at.get(label, {}).values()
                  for req in reqs for p, name in zip(req.pieces, req.over)]
        worst = min(pieces, default=(0.0, True, ""))
        return worst[2] if worst[0] < -1e-4 else ""

    # nothing read at this point: every outcome but training that does not settle, whose requirements are read where
    # its steps stopped (TOLD calls cycling carries 'unsettled' too, and they are unread)
    unread = property(lambda self: self.outcome not in (None, "unsettled"))
    unsettled = property(lambda self: self.outcome == "unsettled")


@contextlib.contextmanager
def collector_paused():
    """Python's cyclic garbage collector paused for one evaluation. An evaluation allocates millions of exponents,
    which reference counting frees, and the collector, which runs after every 700 allocations, would scan the live
    ones again and again: about 40% of a transformer's evaluation. The records an evaluation leaves hold themselves (a
    value that is its own term, a Gaussian that is its own base), so they are collected once at its end, among the
    objects allocated since the pause. Evaluations in two threads at once stay correct: one's end switches the
    collector on again for the other."""
    if not gc.isenabled():
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect(0)


class Program:
    def __init__(self, program_at, base, symbol, scaled=None):
        self.pair, ab, as_, (whole_b, whole_s) = trace_pair(program_at, base, symbol, scaled)
        pb, db, hb = ab
        ps, _, hs = as_
        self.written, self.inputs, self.unused, self.positive = {}, [], [], set()
        jaxpr = self.pair.cj.jaxpr
        used = {id(v) for eqn in jaxpr.eqns for v in eqn.invars if not is_lit(v)}
        used |= {id(v) for v in jaxpr.outvars if not is_lit(v)}
        read = iter([id(v) in used for v in jaxpr.invars])     # an input no instruction reads is no hyperparameter
        drawn = {}                                # each initialization's leaf: its name, values at the two sizes
        for (name, xb), (_, xs) in zip(leaves(pb), leaves(ps)):
            kind = classify(xb)
            self.inputs.append(("param", name, kind))
            key = init_key(name)
            if not next(read):
                if key not in self.unused and key not in drawn:
                    self.unused.append(key)
            elif kind in ("gauss", "mean", "const"):
                drawn.setdefault(key, (name.split(SEP)[0], xb, xs))
                if key in self.unused:
                    self.unused.remove(key)
        for key, (name, xb, xs) in drawn.items():           # a leaf the program cuts into blocks read whole
            self.written[key] = _as_written(self.pair, key, whole_b.get(name, xb), whole_s.get(name, xs))
        for name, xb in leaves(db):
            next(read)
            self.inputs.append(("data", name, classify(xb)))
        for (name, xb), (_, xs) in zip(leaves(hb), leaves(hs)):
            self.inputs.append(("hp", name, classify(xb)))
            if not next(read):
                self.unused.append(f"hp:{name}")
                continue
            self.written[f"hp:{name}"] = snap(self.pair.exponent(abs(float(xb)), abs(float(xs))))
            if float(xb) > 0 and float(xs) > 0:
                self.positive.add(f"hp:{name}")   # cannot be negative: a comparison of it with a literal can be decided
        self.hypers = list(self.written)         # the hyperparameters, in the order of the inputs
        self.data_source = None                  # the data's one sample source, made where it is first read
        self._memo, self.refusals = {}, {}       # (refusals: each refusal's message, at its first point)

    def offsets(self, total):
        """The offsets from the exponents as written that give these total exponents."""
        return {k: total[k] - self.written[k] for k in self.hypers}

    def totals(self, theta):
        """The total exponents at offsets theta from the exponents as written."""
        return {k: self.written[k] + theta[k] for k in self.hypers}

    def interpret_at(self, theta, steady=False):
        """The interpreter and the program's outputs at offsets theta, each exponent carrying its own direction."""
        return interpret(self, {k: D(self.written[k] + theta[k], {k: 1.0}) for k in self.hypers}, steady=steady)

    def run(self, theta, steady=False):
        """The requirements at exponents user + theta. steady: training stepped to its steady state, where
        the verdict is judged (the search reads the traced steps)."""
        key = (tuple(round(theta[k], 9) for k in self.hypers), steady)
        if key not in self._memo:
            if len(self._memo) > 512:
                self._memo.clear()
            with collector_paused():
                self._memo[key] = self._run(theta, steady)
        return self._memo[key]

    def _run(self, theta, steady):
        th = {k: float(theta[k]) for k in self.hypers}
        ctx = Ctx(th)
        try:
            it, _ = self.interpret_at(th, steady)
        # Refused, or a point with no reading; any other error is a bug in the calculus, and raises
        except (NotImplementedError, NonlinearExponent) as err:
            ctx.outcome = "refused" if isinstance(err, Refused) else "no reading"
            ctx.error = str(err) if ctx.outcome == "refused" else f"{type(err).__name__}: {err}"
            if ctx.outcome == "refused":
                self.refusals.setdefault(ctx.error, th)    # (the search walks around it, autop names it on a miss)
            return ctx
        ctx.outcome, ctx.error = it.outcome, it.why if it.diverged else ""
        ctx.requirements = site_requirements(it, th, ctx.at, self.written)
        # the hyperparameters the network itself reads (a multiplier, LoRA's alpha): those of a site that no gradient
        # reaches, where the optimizer's own (a learning rate, an epsilon against sqrt(v)) never are
        grad = lambda k: k.startswith("grad:")
        ctx.forward = {k for _, r in it.sites.values() if not any(it.made_from(dv, grad) for dv, _ in r.terms or [])
                       for dv, _ in (r.terms or []) for k in dv if k.startswith("hp:")}
        # a learning rate or epsilon that several parameters' learned changes share (one optax.adamw for the model):
        # those that each parameter's first step reads, its update taken from the initial parameters, since a later
        # step's change moves with every rate whose change the gradient carries, and that move every term of it (an
        # objective's weight moves that objective's terms alone), other than the rate of a carry that is no parameter,
        # a moment's, which every parameter's moments keep alike, or a recurrent state's. api warns where a shared one
        # keeps a requirement from holding
        shared = {}
        for param, terms in it.first_change.items():
            moved = set.intersection(*[hps(part.top()) for _, part in terms]) if terms else set()
            for h in moved - ctx.forward - it.carry_rates:
                # (by leaf: the blocks of one leaf that the program cuts, fused Q, K and V or rotary halves, share its
                # hyperparameters by construction and are one parameter to the user)
                shared.setdefault(h, set()).add(param.split(SEP)[0])
        # and a decay's coefficient that several parameters share at rates of their own (one weight decay for layers
        # with learning rates of their own): a rate that each decays by alike (an EMA teacher's one momentum, one weight
        # decay times one learning rate) asks the same of each, which one value meets or none does
        rates = {}
        for param, rate in it.first_decay.items():
            for h in hps(rate) - ctx.forward:
                rates.setdefault(h, {})[param.split(SEP)[0]] = (round(float(rate), 6),
                                                                sorted((k, round(v, 6)) for k, v in rate.g.items()))
        for h, by in rates.items():
            if len({str(r) for r in by.values()}) > 1:
                shared.setdefault(h, set()).update(by)
        ctx.shared = {h: sorted(ps) for h, ps in sorted(shared.items()) if len(ps) > 1}
        ctx.where, ctx.over_steps, ctx.stepped = it.where, it.over_steps, max(it.stepped.values(), default=0)
        for p, sc in it.gauge.items():
            if float(sc) > NEG / 2:        # an output that is zero has no scale to fix
                # read at unit multipliers: the gauge fixes initializations, and a multiplier that
                # scales a parameter's input ((gamma x) W) shares a symmetry with it, which a reading
                # that holds the multiplier could not fix
                lin = _lin(sc, th)
                init = {k: v for k, v in lin.v.items() if k.startswith("init:")}
                ctx.gauge[p] = Lin(lin.c - sum(v * self.written[k] for k, v in lin.v.items() if k not in init), init)
        return ctx


def _lin(x, th):
    """An exponent (a calculus.D) at th as the Lin of its active piece."""
    g = getattr(x, "g", {}) or {}
    c = float(x) - sum(v * th[k] for k, v in g.items())
    return Lin(c, {k: v for k, v in g.items() if abs(v) > 1e-12})


def interpret(prog, absx, steady=False):
    """Interpret the traced program with the exponents absx (name -> D), every input carrying its term (one direction
    per input). steady: step training to its steady state. Returns the interpreter (its sites, decays and gauge) and
    the output records."""
    cj = prog.pair.cj
    args, gauge_in, data_uids, wides = [], {}, [], set()
    for (role, name, kind), v in zip(prog.inputs, cj.jaxpr.invars):
        # each input's direction for the terms: its hyperparameter, none for the data
        key = init_key(name) if role == "param" else f"hp:{name}" if role == "hp" else None
        ax = prog.pair.axes(v)
        wide = [i for i, x in enumerate(ax) if x > 1e-9]
        s = absx.get(key, D(0.0))
        if role == "param" and wide:
            wides.add(name)
        if role == "param":
            if kind == "zero":
                r = R("sca")              # a parameter started at zero (LoRA's B) has no initial term
            elif kind not in ("gauss", "mean") or not wide:
                r = R("sca", s, s)        # a constant, or a parameter with no scaled axis
            elif len(wide) >= 2:
                # three scaled axes: a block-diagonal factor (block, out, in), whose value axes are the
                # last two (the block axis is a batch axis of its products)
                r = R("mat", name=name, sig=s, src=tuple(wide[-2:]))
            else:
                z = Z(s)
                # a mean at full size where the initial vector has one (kind 'mean'), else centered
                r = R("vec", s, s if kind == "mean" else NEG, {z: (s, s)}, wax=wide[0])
                r.par = {frozenset([z]): s, **({frozenset(): s} if kind == "mean" else {})}
            gauge_in[r.uid] = name           # by the record's permanent id (Python ids are reused)
            args.append(r)
        elif role == "hp":
            args.append(R("sca", s, s))
            args[-1].nonneg = key in prog.positive
        elif kind == "zero":
            args.append(R("sca"))
        else:
            # data: one sample source, a mean part and a part centered in it (x and y of a sample pair)
            w = [i for i, x in enumerate(ax) if abs(x) > 1e-9]
            if prog.data_source is None:
                prog.data_source = Z(0.0)
            args.append(R("vec" if w else "sca", 0.0, 0.0, {prog.data_source: (0.0, 0.0)}, wax=w[0] if w else None))
            data_uids.append(args[-1].uid)
        if key is not None:
            args[-1].terms = [({key: 1.0}, _bare(args[-1]))]
    # the evaluation's switches (calculus.records.Mode), cleared when it ends; parity is on wherever a loop's length
    # grows (a stack over the depth, the training loop over the batch size, a scan over the context)
    MODE.terms, MODE.parity, MODE.protect = True, any(v > 1e-9 for v in prog.pair.length.values()), set()
    it = Interp(prog.pair, gauge_in, steady=steady)
    it.dset, it.wide, it.data_source = set(data_uids), frozenset(wides), prog.data_source
    try:
        out = it.eval(cj.jaxpr, [it.constant(v, c) for v, c in zip(cj.jaxpr.constvars, cj.consts)], args)
    except RecursionError:
        raise Refused("values nested deeper than the interpreter reads (hundreds of selects or pieces inside one "
                      "another in one step)") from None
    finally:
        MODE.terms, MODE.parity, MODE.protect = False, False, set()
    # a loop's step decay taken again (Interp.step_decays): an exponential of the same terms that depends on the same
    # Gaussians (a gate exp(-r lam z) of a datum z beside the decay exp(-r lam) is another input, which keeps its site,
    # though not beside exp(-r lam x_t): the data share one sample source, MATH.md §10)
    decays = {decay_key(r) for r in it.step_decays.values()} - {None}
    for key, (name, r) in list(it.sites.items()) if decays else ():
        if name in EXPONENTIAL | {"expm1"} and decay_key(r) in decays:
            del it.sites[key]
    return it, out


def _as_written(pair, key, xb, xs):
    """A parameter's scale as written, from its leaf at the two sizes: the growth of its root mean square, exact where
    it lands on a quarter (a normalized or an orthogonal draw, a table of exact scale) and a table's own where the leaf
    runs smoothly along an axis (positions, a linspace, log(1..N)). A draw's root mean square moves with its values,
    so where a draw begins with the same entries at the two sizes (one key or seed: numpy's and JAX's samplers fill
    the same first entries, and a draw scaled with the size is the same draw times a factor) the factor between them
    is the growth. Warns where a table grows, and where independent draws' root mean squares move it."""
    e = pair.exponent(rms(xb), rms(xs))
    if abs(4 * e - round(4 * e)) < 4e-4:
        return snap(e)
    if smooth(np.asarray(xb, np.float64), range(np.ndim(xb))):
        if abs(snap(e)) > 1e-9:
            warn(f"{key} starts as a fixed table (neighbouring entries close, no random draw), so its scale as "
                 f"written, size^{snap(e):+g}, is how the table's root mean square grows between the two traced "
                 f"sizes (log(1..N) grows as log N and reads as a power), and the answer's multiplier for it "
                 f"rescales the whole table (docs/GUIDE.md, Writing the program)")
        return snap(e)
    if c := _prefix_scale(xb, xs):
        return snap(pair.exponent(1.0, c))
    e = snap(e)
    if np.shape(xb) == np.shape(xs) and abs(e) > 1e-9:
        warn(f"{key} has one shape at both sizes and values that are not one rescaling of each other, so its scale as "
             f"written, size^{e:+g}, follows two random draws or entries that scale apart: draw it from a seed of its "
             f"own if the size should not change it, or give such entries leaves of their own (docs/GUIDE.md, "
             f"Writing the program)")
    elif (spread := _draw_spread(xb, xs)) > 0.1:
        warn(f"{key} is read from two independent random draws of {np.size(xb)} and {np.size(xs)} entries, whose "
             f"root mean squares alone move its scale as written, size^{e:+g}, by about {2 * spread:.2g} either way: "
             f"draw it with a key or seed of its own (and JAX's partitionable threefry, its default), in one draw of "
             f"its own shape (one drawn block by block or transposed puts its entries elsewhere at the two sizes), so "
             f"that its draws at the two sizes begin with the same entries and its scale is read exactly "
             f"(docs/GUIDE.md, Writing the program)")
    return e


def _prefix_scale(xb, xs):
    """The factor c where the scaled trace's leaf begins with the base trace's times c, its entries in order (one draw
    from one key or seed at two sizes: JAX's and numpy's samplers fill the same first entries, and a leaf the program
    scales with the size is the same draw times c, to within the rounding of its dtype), or None where it does not
    (another draw)."""
    a, b = np.ravel(np.asarray(xb, np.float64)), np.ravel(np.asarray(xs, np.float64))[:np.size(xb)]
    if a.size == 0 or a.size > np.size(xs) or rms(a) == 0:
        return None
    c = rms(b) / rms(a)
    tol = max(1e-3, 4 * float(jnp.finfo(np.asarray(xb).dtype).eps))      # bfloat16 rounds a draw times c apart
    return c if c > 0 and np.allclose(b, c * a, rtol=tol, atol=1e-12) else None


def _draw_spread(xb, xs):
    """The standard deviation of an exponent read from the root mean squares of two independent Gaussian draws,
    log(rms_s / rms_b) / log(RATIO): the log rms of n entries of mean m and variance v is off by about
    sqrt((v^2 / 2 + m^2 v) / n) / (m^2 + v), 1 / sqrt(2 n) where the draw is centered and less where a mean leads."""
    def var(x):
        x = np.asarray(x, np.float64)
        m, v = float(np.mean(x)), float(np.var(x))
        return (v * v / 2 + m * m * v) / (x.size * (m * m + v) ** 2) if m * m + v > 0 else 0.0
    return float(np.sqrt(var(xb) + var(xs)) / np.log(RATIO))


def _name(o):
    return ",".join(k if v in (1.0, 0.0) else f"{k}^{v}" for k, v in o)


def site_requirements(it, th, at=None, written=None):
    """The principle at every nonlinear instruction (MATH.md §5): every term t of its input at the
    instruction's scale, |t| ~ x_phi, which is 1 for an instruction with a scale of its own (a
    transcendental) and the input's order for a homogeneous one. A term is the largest part of
    one origin (_origin). The comparisons are written term against term, each an affine piece,
    so the solver's local model holds every piece of the input's maximum. at: where to note the places the program
    wrote each requirement's instructions, {label: {file:line (function): [its pieces there]}} (Result.sources).
    written: the exponents as written, with which each decay's requirements follow the sites' (MATH.md §6)."""
    reqs, seen = [], set()

    def add(u, vs, label, over=()):
        req = Requirement([u - v for v in vs], label, tuple(over) or ("",) * len(vs))
        key = (label, u.key(), tuple(sorted(v.key() for v in vs)))
        if key not in seen:
            seen.add(key)
            reqs.append(req)
        if at is not None and here:
            at.setdefault(label, {}).setdefault(here, []).append(req)

    lin = lambda x: _lin(x, th) if float(x) > NEG / 2 else Lin(-60.0)     # a level, -60 where it is exactly zero
    for key, (name, r) in it.sites.items():
        here = it.pair.lines[(key.eqn, key.path)]          # where the program wrote the instruction (Interp.where_of)
        top = r.top()
        if float(top) <= NEG / 2:
            continue
        best, merged = {}, {}
        for dv, p in (r.terms or []):
            o = _origin(dv, p)
            if o not in best or float(p.top()) > float(best[o].top()):
                best[o] = p
            # a part that holds terms merged into it past the cap (_pnorm) keeps each direction
            # at the level of the largest term that carried it: the lowest is a term of its own
            # (the gradient is one term, whatever its merged parts' levels; its marks are no directions)
            low = [] if o and str(o[0][0]).startswith("grad:") else [
                v.o for k, v in sorted(dv.items()) if not k.startswith("grad:") and isinstance(v, Gen)
                and float(v.o) < -1e-9]                 # in key order: a tie goes the same way every run
            if low and float(p.top()) > NEG / 2:
                lvl = p.top() + min(low, key=float)
                if o not in merged or float(lvl) < float(merged[o]):
                    merged[o] = lvl
        own = name in OWN_SCALE
        if len(best) < 2 and not own and not merged:
            continue
        T = _lin(top, th)
        terms = {o: lin(p.top()) for o, p in best.items()}
        for o, u in terms.items():
            if own:
                add(Lin(0.0), [u], f"scale:{name}:{_name(o)}")       # no term above the scale
                add(u, [Lin(0.0)], f"term:{name}:{_name(o)}")        # nor below it
            else:
                others = [q for q in terms if q != o]
                add(u, [terms[q] for q in others] + [T], f"term:{name}:{_name(o)}", [_name(q) for q in others] + [""])
        for o, lvl in merged.items():
            add(lin(lvl), [Lin(0.0)] if own else list(terms.values()) + [T], f"term:{name}:{_name(o)}~merged",
                () if own else [_name(q) if q != o else "" for q in terms] + [""])
        if own and not terms:
            add(T, [Lin(0.0)], f"term:{name}")       # the input not below the instruction's own scale
            add(Lin(0.0), [T], f"scale:{name}")      # nor above it
    for d, here in it.decays if written is not None else ():
        # a decay's implicit exponential exp(-r T) receives r T at its own scale, one requirement for the loops that
        # compound the same r T, labelled by the exponent of r T in the exponents a user passes (the offsets lin reads,
        # plus as written) and noted at each place the program wrote the instruction, or the loop, where it was found
        lin = _lin(d, th)
        label = Lin(lin.c - sum(x * written[k] for k, x in lin.v.items()), dict(lin.v))
        add(lin, [Lin(0.0)], f"term:decay:{label}")              # it forgets
        add(Lin(0.0), [lin], f"scale:decay:{label}")             # and remembers some
    return reqs
