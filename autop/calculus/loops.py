"""Loops: a scan of fixed length (the training loop, a fixed stack) step by step, to training's steady state;
a scan over a growing number of slots (layers in a depth analysis) at once, its carry the sum of its
increments; decays and their rate times the loop's length."""
import itertools
import re
from collections import namedtuple

import jax
import numpy as np

from ..prims import MOVES
from ..trace import CALLS, call_jaxpr, is_lit, program_file, reads_any, source_file, sub_jaxprs
from .records import (
    D, MODE, GENERIC, NEG, R, Refused, Rel, _alias, _bare, _dep_join, _dv_add, _dvkey, _gk, _off, _origin,
    _entry_parts, _parts, _pnorm, CROSS, PLACED, either, entries, holds_some, hps, joined, plus, relaid, shifted,
    summed)


STEADY_MAX = 12        # steps past the traced ones that training may take to reach its steady state

# what Loops.increment reads off a carry's new value: what it adds to the carry (None where the value is the carry
# passed through or decayed), the carry's decay (its rate and its term) and how a replaced carry is replaced
# ('fresh', 'max' or None), whether the carry's sign flips at some steps (Loops.flips), and its placed pieces when
# they decay differently (Loops.split), each an Increment of what it adds and its own decay's rate and term
Increment = namedtuple("Increment", "value rate term replaced flips parts", defaults=(None, False, None))
# a loop being evaluated (Interp.loops): where its body starts in Interp.path, the instructions of its body that read a
# value changing from step to step (loops.changing), whether its length grows, its instruction's and its body's ids (two
# scans can share one body), and its count of the training steps taken, traced and the steady state's repeats
# (Loops.unrolled's step), which draw afresh where the keys repeat or a slot's draw holds no key
Loop = namedtuple("Loop", "start moving grows scan body repeats")
REPLACED = ("a loop's carry kept in some alternatives and replaced by a value or an exact zero in others (a reset, a "
            "buffer or cache written along the loop, a shift register), so that how many iterations each holds "
            "decides the carry, which the loop does not size")
GROWS = ("a loop's carry plus a positive multiple of itself, (1 + f) c with f > 0 (c + c / 2, c + sigmoid(z) c), "
         "which grows geometrically over the loop")
COUPLING = ("A coupling flow is read written with masks, and an additive one (RevNet's) also as a tuple of halves or "
            "with .at[].add (docs/GUIDE.md, Writing the program)")
UNTRACED = ("a loop's new value that takes its carry's entries where no index map tells which (a prefix sum or maximum "
            "over a fixed axis, a lookup at an index the program computes, a coupling flow's carry rebuilt from its "
            "halves with concatenate or .at[].set), so that which of them accumulate is not known. " + COUPLING)
MOVED_OVER = ("a loop's new value that repeats some of its carry's entries and drops others (a piece moved over "
              "another, a lookup that fills), which the loop does not size")
TWICE = ("a loop's carry added to itself (c + c, c + roll(c, 1), c - rev(c), or a coupling flow's carry rebuilt from "
         "its halves with concatenate or .at[].set), which grows geometrically over the loop. " + COUPLING)
DEEP = ("a loop's new value nested deeper than the loop rule reads (hundreds of selects or pieces inside one another "
        "in one step)")
EXCHANGED = ("carries of a loop that each step replaces and that read one another in a cycle ((a, b) <- (b + x, "
             "a + x), (a, b) <- (2 b, a)), so that values circulate among them and accumulate or grow, which the loop "
             "does not size")
NOT_PASSED = ("a loop over a scaled length whose new carry is not the carry plus an increment: each step replaces the "
              "carry (a post-norm or plain stack over depth) or scales it by a factor not known as 1 + d (a gate of "
              "order one, sigmoid(nu) h + ..., forgets within a fixed number of steps). Handled are c + increment, "
              "(1 + d) c + increment and (1 + d)(c + increment) with 1 + d an exponential or one minus a rate "
              "(exp(-rate g) h, (1 - rate r) h, exp(-rate) (h + x)) and an increment that does not hold the carry at "
              "its own order ((1 + d)(c + c / 2) grows), selects that add to the carry where they are "
              "taken, and a random key it splits. A decay that should follow the size enters as its rate, and a "
              "coupling flow that swaps the halves of a tuple carry or gates both in one step is read written with "
              "masks (docs/GUIDE.md, Writing the program)")
SHRINKS = ("a loop whose number of steps shrinks as the size grows (the training loop at a fixed number of samples as "
           "the batch grows, B/m microbatches of m samples, chunks of a fixed budget), whose steps cannot be read as "
           "the size grows: trace the size the loop grows with (the batch's reciprocal b = 1/B for the training loop, "
           "docs/GUIDE.md), or keep its number of steps fixed")
STACKED = ("a loop over a scaled length whose carry an inner lax.scan or lax.map over a fixed axis rebuilds from its "
           "stacked outputs (a stack of layers decoded by a scan over the layers each step): write that inner loop "
           "with vmap or as a Python loop, which are read")
FLIPS = ("a loop's carry whose sign flips at some steps (c <- x - c, where(f, -c, c) + x) beside increments that share "
         "a mean across the steps: how much of that mean adds up depends on where the flips fall, which the loop does "
         "not size")


def _levels(r):
    """A record's sizes for a convergence test: its top, mean and dependences, a matrix's outer maps,
    and the level of each term."""
    lv = [round(float(r.top()), 6)]
    # sets: each step makes new Gaussians at the sizes it has made before, so counts keep growing
    if r.kind == "mat":
        lv += sorted({(round(float(o.s), 6), round(float(o.rm), 6), round(float(o.cm), 6)) for o in r.oms})
        lv += sorted({round(float(u.s) + float(v.s), 6) for u, v in r.outer})
    elif r.kind != "stack":
        lv += [round(float(max(r.m, NEG)), 6)] + sorted({round(float(d), 6) for d, _ in r.dep.values()})
    # a draw by its label without the number: each step's fresh draw is an origin of its own (Interp.drawn), at the
    # levels of the step before it
    lv += sorted({(re.sub(r"draw#\d+", "draw#", str(_origin(dv, p))), round(float(p.top()), 6))
                  for dv, p in (r.terms or [])})
    return tuple(lv)


def _added(node, c_in, depth=0):
    """The terms of the operands that a chain of sums adds to c_in (c + a + b: a transformer
    layer's two branches, and a select of such chains), or None if node is not such a chain."""
    if node is c_in:
        return []
    if depth > 8:
        return None
    if node.cases is not None:
        # a select adds what each of its cases adds (where(m, p - lr u, p): the update, where it is taken), every case
        # being the carry or a chain of sums from it
        added = [_added(c, c_in, depth + 1) for c in node.cases]
        return None if any(a is None for a in added) else [t for a in added for t in a]
    for i, op in enumerate(node.ops or ()):
        sub = _added(op, c_in, depth + 1)
        if sub is not None:
            od = node.ops[1 - i].terms
            return None if not od else sub + list(od)
    return None


def replaced_carries(jaxpr, n_consts, n_carry):
    """The carries of a scan's body that each iteration replaces instead of adding to, read from its data flow:
    {k: None} for a new value that does not read the carry (Adam's first moment with b1 = 0, the carry multiplied
    by a literal zero), {k: j} for a running maximum, the maximum of an operand that reads the carry and operand j
    that does not (AMSGrad's of the second moments, Adamax's of the decayed carry and |g|). A running minimum of
    positive values shrinks with the slots it remembers and stays refused. The flow is followed through calls and,
    conservatively (every output from every input), through nested loops and branches; a product with a literal
    zero cuts it. A random key split each step is replaced too, each step's its own (_random_key). Also returns which
    carries each new value reads (Loops.exchanged)."""
    zero = lambda v: is_lit(v) and np.size(v.val) and not np.any(np.asarray(v.val))

    def flow(jx, env, made):
        for eqn in jx.eqns:
            ins = [frozenset() if is_lit(v) else env.get(v, frozenset()) for v in eqn.invars]
            if eqn.primitive.name == "mul" and any(zero(v) for v in eqn.invars):
                outs = [frozenset()] * len(eqn.outvars)
            elif eqn.primitive.name in CALLS:
                sub, _ = call_jaxpr(eqn)
                inner = {}
                outs = flow(sub, dict(zip(sub.invars, ins[len(ins) - len(sub.invars):])), inner)
                made.update((v, inner[w]) for v, w in zip(eqn.outvars, sub.outvars) if not is_lit(w) and w in inner)
            else:
                outs = [frozenset().union(*ins)] * len(eqn.outvars)
                if eqn.primitive.name == "max":
                    made[eqn.outvars[0]] = ins          # the carries each operand of a maximum reads
            env.update(zip(eqn.outvars, outs))
        return [frozenset() if is_lit(v) else env.get(v, frozenset()) for v in jx.outvars]

    made = {}
    outs = flow(jaxpr, {v: frozenset([k]) for k, v in enumerate(jaxpr.invars[n_consts:n_consts + n_carry])}, made)
    replaced = {k: None for k, v in enumerate(jaxpr.invars[n_consts:n_consts + n_carry])
                if k not in outs[k] or _random_key(jaxpr, v)}
    for k, v in enumerate(jaxpr.outvars[:n_carry]):
        ops = None if is_lit(v) else made.get(v)
        if ops is not None and (k in ops[0]) != (k in ops[1]):
            replaced[k] = 1 if k in ops[0] else 0
    return replaced, {k: set(outs[k]) for k in range(n_carry)}


def moving(jx, changes, at=()):
    """The instructions of a loop's body that read a value changing from step to step, given which inputs of jx do (a
    stacked input's slice, a carry the body replaces): each as the calls and branches that lead to it from the body, as
    Interp.path extends them without a loop's steps, and its own id. Also which outputs of jx change. A value changes
    where an input of its instruction does, an inner loop's carry where its first or its new value does, and a branch's
    output where its predicate or the branch's own does."""
    var, found = {v for v, c in zip(jx.invars, changes) if c}, set()
    for eqn in jx.eqns:
        ins = [not is_lit(v) and v in var for v in eqn.invars]
        if ins[0] if eqn.invars and _bits(eqn.invars[0]) else any(ins):   # (a draw by its key alone: Interp.drawn)
            found.add(at + (id(eqn),))
        name, sub = eqn.primitive.name, set()
        if name in CALLS:
            j, _ = call_jaxpr(eqn)
            sub, outs = moving(j, ins[len(ins) - len(j.invars):], at + (id(eqn),))
        elif name == "cond":
            outs = [ins[0]] * len(eqn.outvars)
            for k, br in enumerate(eqn.params["branches"]):
                s, o = moving(br.jaxpr, ins[1:], at + (id(eqn), k))
                sub, outs = sub | s, [a or b for a, b in zip(outs, o)]
        elif name == "scan":
            nc, ncar = eqn.params["num_consts"], eqn.params["num_carry"]
            while True:                           # the carries' fixed point over the inner loop's steps
                sub, outs = moving(eqn.params["jaxpr"].jaxpr, ins, at)
                new = ins[:nc] + [a or b for a, b in zip(ins[nc:nc + ncar], outs)] + ins[nc + ncar:]
                if new == ins:
                    break
                ins = new
            outs = ins[nc:nc + ncar] + outs[ncar:]
        else:
            outs = [any(ins)] * len(eqn.outvars)
        found |= sub
        var.update(v for v, c in zip(eqn.outvars, outs) if c)
    return found, [not is_lit(v) and v in var for v in jx.outvars]


def _random_key(jx, v):
    """Whether jx reads v only as a random key, which holds no scale: a key array, or unsigned bits it reads only by
    wrapping them as a key or hashing them (jax.random.split of a uint32 key, threefry_2x32), through layouts and
    placements, calls, branches and loops, and where they hand it back unchanged (a key split inside a cond or an inner
    scan over micro-batches). A uint32 counter, which arithmetic reads, is no key, also where a cond resets it."""
    if jax.dtypes.issubdtype(v.aval.dtype, jax.dtypes.prng_key):
        return True
    if not jax.dtypes.issubdtype(v.aval.dtype, np.unsignedinteger):
        return False
    for eqn in jx.eqns:
        for i, w in enumerate(eqn.invars):
            if w is v and eqn.primitive.name not in ("random_wrap", "threefry2x32"):
                if eqn.primitive.name in MOVES | {"split"}:
                    inner = [(jx, o) for o in eqn.outvars]
                else:
                    # inside a call, a branch or a loop's body, and the key as it hands it back unchanged (a counter a
                    # cond resets passes through one branch), as the program reads it after
                    inner = _inner(eqn, i)
                    inner = inner and inner + [(jx, eqn.outvars[k]) for sub, u in inner for k in _handed_back(sub, u)
                                               if _bits(eqn.outvars[k])]
                if not inner or not all(_random_key(j, u) for j, u in inner):
                    return False
    return True


def _handed_back(jx, v):
    """The positions of jx's outputs that are v itself or v laid out (a branch or a loop's body handing it back), also
    through a call that hands it back (a jitted step returning its key, which JAX does not forward)."""
    same = {v}
    for eqn in jx.eqns:
        held = [i for i, w in enumerate(eqn.invars) if not is_lit(w) and w in same]
        if held and eqn.primitive.name in MOVES:
            same.update(eqn.outvars)
        elif held and eqn.primitive.name in CALLS:
            same.update(eqn.outvars[k] for i in held for sub, u in _inner(eqn, i) or () for k in _handed_back(sub, u))
    return [k for k, o in enumerate(jx.outvars) if not is_lit(o) and o in same]


def changing(jx, nc, ncar):
    """The instructions of a loop's body that read a value changing from step to step (moving), where a carry changes
    unless the body hands it back (through layouts and calls) or replaces it by a value that reads nothing changing (a
    constant key, the same from the second step on), and a stacked input's slice always does."""
    ch = [k not in _handed_back(jx, v) for k, v in enumerate(jx.invars[nc:nc + ncar])]
    while True:
        found, outs = moving(jx, [False] * nc + ch + [True] * (len(jx.invars) - nc - ncar))
        new = [c and o for c, o in zip(ch, outs)]
        if new == ch:
            return found
        ch = new


def _bits(v):
    """A variable of a key or of unsigned integers, which a key may be (a legacy uint32 key)."""
    dt = v.aval.dtype
    return jax.dtypes.issubdtype(dt, jax.dtypes.prng_key) or jax.dtypes.issubdtype(dt, np.unsignedinteger)


def _inner(eqn, i):
    """The variables of eqn's inner jaxprs that its operand i becomes, each inner jaxpr taking the instruction's last
    operands (a call's, each branch's after the branch index, a scan's body). None for any other instruction (a while
    loop: no program the calculus reads has one)."""
    if eqn.primitive.name not in CALLS and eqn.primitive.name not in ("cond", "scan"):
        return None
    at = [(sub, i - len(eqn.invars) + len(sub.invars)) for _, sub, _ in sub_jaxprs(eqn)]
    return [(sub, sub.invars[j]) for sub, j in at if j >= 0] or None


def _cycles(reads):
    """The keys that read one another in a cycle of two or more: each reaches another key that reaches it back
    through reads."""
    reach = {}
    for k in reads:
        seen, todo = set(), list(reads[k])
        while todo:
            j = todo.pop()
            if j in reads and j not in seen:
                seen.add(j)
                todo.extend(reads[j])
        reach[k] = seen
    return [k for k in reads if any(j != k and k in reach[j] for j in reach[k])]


def _feeding(jaxpr, need):
    """The ids of the instructions whose outputs reach jaxpr's outputs at the positions need, through calls, conds and
    inner scans, and the variables they read: in a loop's body those that make a carry's new value, where a factor near
    one times that carry decays it (Terms.near_one). A product that reaches only what a step outputs or another carry
    (an input's cotangent exp(s) ct in the backward scan of h = (1 - r) h + exp(s) u, summed into a parameter's
    gradient) is a product like any other."""
    want, out = {v for i, v in enumerate(jaxpr.outvars) if i in need and not is_lit(v)}, set()
    for eqn in reversed(jaxpr.eqns):
        hit = {k for k, v in enumerate(eqn.outvars) if v in want}
        if hit:
            out.add(id(eqn))
            want.update(v for v in eqn.invars if not is_lit(v))
            name = eqn.primitive.name
            if name in CALLS or name in ("cond", "scan"):
                # the instructions inside that reach the outputs wanted, and in an inner scan's body (a decay over a
                # step's micro-steps) those that reach its carries feeding them over its steps, its first outputs
                first, ncar = (eqn.params["num_consts"], eqn.params["num_carry"]) if name == "scan" else (0, 0)
                for _, sub, _ in sub_jaxprs(eqn):
                    while True:
                        ids, read = _feeding(sub, hit)
                        more = {k for k in range(ncar) if sub.invars[first + k] in read} - hit
                        if not more:
                            break
                        hit = hit | more
                    out |= ids
    return out, want

class Loops:
    """Interp's loops rules (a mixin of calculus.interp.Interp). A loop's new carry is read against the carry passed in
    by which of the carry's entries it holds, entry by entry (records.entries, holds_some):
      holding(f)       that summarized as 'once' (each entry once, negated or not), 'none', or None (unknown, repeated);
      only_entries(f)  f is carry entries and nothing added anywhere (a copy, a placement, alternatives of such);
      pure(f)          both: the carry itself, moved or negated;
      flips(f)         some entries are taken negated, so the carry's sign flips;
      passes_once(co)  refuses, naming why, a new value that does not hold the carry once;
      increment(co)    what the new value adds and how it decays the carry (split: through placements, spread, and
                       sums, summed_parts), from which the loop rule reads the carry over the steps."""

    # ------------------------------------------------------------------ scans
    def view(self, base, rel, eL):
        """The view rel of a slot Gaussian over the n^eL slots a carry holds: one view per memory, so that a carry
        that decays faster than its loop runs (rate r with r + e_L > 0) depends on the 1/r slots it remembers and not
        on every slot of the loop (Products.zcov overlaps two views over the shorter memory)."""
        g = getattr(eL, "g", None) or {}
        key = (base.key, rel, round(float(eL), 6), tuple(sorted((k, round(x, 9)) for k, x in g.items() if x)))
        if key not in self.rels:
            self.rels[key] = Rel(base, rel, eL)
        return self.rels[key]

    def replacement(self, c_in, co, j):
        """The new value of a carry that each iteration replaces (replaced_carries), as the value its slots hold, an
        Increment whose replaced says how. A value that does not read the carry is each slot's own ('fresh': it
        remembers one slot, memory). A running maximum is its other operand j's maximum over the slots remembered
        ('max', aggregated), their number set by the carry's decay inside the maximum, (1 - r) c read as c - r c and
        held by the loop rule as any decay is. None where co is not a maximum of the carry, passed through or
        decayed, and another value."""
        if j is None:
            return Increment(co, None, None, "fresh")
        ops = self.maxima.get(co.uid)
        if ops is None:
            return None
        a, b = ops[1 - j], ops[j]
        rate = term = None
        if a is not c_in and c_in.s > NEG / 2:
            try:
                inner = self.increment(c_in, a)
            except Refused:
                return None
            if inner.value is not None:
                return None                            # the operand adds to the carry
            rate, term = inner.rate, inner.term        # the carry's decay inside the maximum
        return Increment(b, rate, term, "max")

    def aggregated(self, r, eL, mode, kind="vec", wax="slot", replaced=None, short=False, flips=False):
        """The sum over a scan's slots of a per-slot record r, a carry's increments: mode 'prefix'
        (the forward carry at a slot holds the slots before it), 'suffix' (a reverse scan's carry
        holds the slots after it) or 'total' (the carry after the scan). A sum over slots is
        coherent where the slot-mean leads, as a sum over a width axis is. A dependence on a slot's
        own member becomes one on the slots the carry holds, at the same per-slot size. A
        dependence on other slots (through the carry) is summed over the slots between that both the
        carry and the view hold, coherent where its mean slope leads, on a view of the slots either holds.
        Past slots seen from a reverse carry, and future ones from a
        forward carry, include the current slot (a later slot's use of the stream depends on this
        slot's weights), so they become 'all'. A running maximum (replaced 'max', from increment) is not
        their sum but their maximum: of the slots' common scale (the maximum of many values of one scale is of
        that scale), each slot entering as in their average (a slot is the maximum in about one of them).
        short: the carry remembers fewer slots than its loop runs (Loops.memory, Loops.renewed), so its dependence on
        a slot's own member enters later covariances by the increment's part odd in that member, the first Hermite
        term: the even rest (Adam's g^2 in v) pairs with nothing that is odd there (the noise of g in m).
        flips: the carry's sign flips at some steps (Loops.flips), so that the increments add up with signs set by
        where the flips fall: their fluctuations as they would anyway (a sum of independent terms has the same size
        whatever their signs), their mean across the slots, or a mean slope, to anything between one slot's and all
        of them, which is refused where it leads."""
        if r is None or r.s <= NEG / 2:
            return R(kind, wax=wax if kind == "vec" else None)
        s, m = summed(eL, r.m, r.s), plus(eL, r.m)
        if flips and float(m) > 0.5 * float(eL) + float(r.s) + 1e-9:
            raise Refused(FLIPS)
        dep = {}
        own_to = {"prefix": "past", "suffix": "future", "total": "all"}[mode]
        for z, (d, db) in r.dep.items():
            base, rel = z.br
            if rel == "own":
                # the carry is the increments' sum: linear in this slot's increment with coefficient
                # 1, so the dependence on the slot enters later covariances at its full size
                new, nd, ndb, ev = own_to, d, d if base.slot else db, eL
                if short and base.slot and MODE.parity and r.par is not None:
                    odd = max((p for sig, p in r.par.items() if base in sig), key=float, default=NEG)
                    ndb = odd if float(odd) < float(d) else d
            else:
                new = rel if rel == own_to else "all"     # a view the carry's own slots do not hold includes them
                # the increments that see a slot through a view are those of the slots both hold (v's last 1/r2
                # steps seen from a weight that holds every step), and the carry depends on the slots either holds
                e_in, ev = (eL, z.eL) if float(eL) <= float(z.eL) else (z.eL, eL)
                nd, ndb = summed(e_in, db, d), plus(e_in, db)
                if flips and float(ndb) > 0.5 * float(e_in) + float(d) + 1e-9:
                    raise Refused(FLIPS)
                # the sum holds each of the n^ev slots' Gaussians at nd, so it is at least their random walk: a carry
                # that sums another's values (a weight's steps from SGD's momentum of noise drawn at each step) holds
                # each step's draw at the momentum's whole memory, where the increments' own scale sees one step
                s = max(s, plus(nd, 0.5 * ev))
            _dep_join(dep, {self.view(base, new, ev): (nd, ndb)})
        if replaced == "max":
            s = m = r.s
            dep = {k: (d - eL, db - eL if db > NEG / 2 else NEG) for k, (d, db) in dep.items()}
        out = R(kind, s, m, dep, wax=wax if kind == "vec" else None)
        if MODE.terms and r.terms:
            with _off():
                out.terms = _pnorm([(dv, self.aggregated(p, eL, mode, kind, wax, replaced, short, flips))
                                    for dv, p in r.terms])
        return out

    @staticmethod
    def flat(*rs, kind=None, wax=None):
        """A plain record joining rs (no parts kept): a carry between iterations."""
        rs = [r for r in rs if r is not None and r.s > NEG / 2]
        out = R(kind or "vec", wax=wax)
        for r in rs:
            out.s, out.m = max(out.s, r.s), max(out.m, r.m)
            _dep_join(out.dep, r.dep)
        if MODE.terms and any(r.terms for r in rs):
            with _off():
                out.terms = _pnorm([(dv, Loops.flat(p, kind=kind, wax=wax)) for r in rs for dv, p in _parts(r)])
        return out

    @staticmethod
    def renewed(rec, short):
        """A carry that remembers fewer slots than its loop runs (short, Loops.memory) has its fluctuation renewed
        within the loop, so that in the loop only its mean is a mean: its parity, and its terms', is even in its mean
        alone (a carry with no parity is even at its scale, which holds for one that keeps every slot, too slow for
        its own fluctuation to average out, and would make Adam's m at a fixed rate, the noise of its last steps, a
        mean of the update)."""
        if short and MODE.parity:
            for p in [rec] + [p for _, p in (rec.terms or [])]:
                p.par = {frozenset(): p.m} if p.m > NEG / 2 else {}
        return rec

    def exchanged(self, carry, outs):
        """Refuses carries that each step replaces (loops.replaced_carries) and that read one another in a cycle,
        (a, b) <- (b + x, a + x), (a, b, c) <- (c + x, a, b), (a, b) <- (2 b, a): their values circulate and accumulate
        or grow, which the reading of a replaced carry as fresh each step misses. A cycle whose new values only pass
        one another's entries on, (a, b) <- (b, a), (re, im) <- (-im, re), holds them as they are."""
        rep = set(self.replacing)
        own = {id(c): self.carry_codes[c.uid] for c in carry}
        if not all(self.only_entries(outs[k], own) for k in _cycles({j: self.reads[j] & rep for j in rep})):
            raise Refused(EXCHANGED)

    def holding(self, f, c_in, own, depth=0):
        """How f holds the carry c_in, from the carry's entries it takes (records.entries): 'once' where each of them
        once, negated or not (the carry, a re-indexing of it, pieces placed so as to cover it, alternatives each of
        which does: Loops.flips reads the signs), 'none' where none (a value computed from the carry is no entry of
        it), and None otherwise (some twice, some repeated or dropped, or unknown)."""
        e = entries(f, own, self.entries_memo)
        if e is None:
            # alternatives whose cases hold the carry's entries differently (a select between the carry and a
            # re-indexing of it): each case as it is taken, and a sum with one such summand beside values holding none
            parts = f.summands if f.summands is not None else f.cases
            if not parts or depth > 8:
                return None
            hs = [self.holding(t, c_in, own, depth + 1) for t in parts]
            if f.summands is None:
                return "once" if all(h == "once" for h in hs) else None
            return "once" if [h for h in hs if h != "none"] == ["once"] else None
        if not holds_some(e):
            return "none"
        return "once" if np.array_equal(np.sort(np.abs(e)), own[id(c_in)]) else None

    def pure(self, f, c_in):
        """f is the carry and nothing else: its entries the carry's, each once (Loops.holding: the carry, its
        negation, a re-indexing of it, pieces placed so as to cover it, alternatives each of which is), and nothing
        added to them anywhere (Loops.only_entries)."""
        own = {id(c_in): self.carry_codes[c_in.uid]}      # its entries, numbered across the carries (Loops.body)
        return self.holding(f, c_in, own) == "once" and self.only_entries(f, own)

    def only_entries(self, f, own, depth=0):
        """f is carry entries and nothing else: the carry, or a negation, a copy by a known index map, a placement or
        alternatives of values that are, with no summand anywhere."""
        if id(f) in own:
            return True
        if depth > 12 or f.summands is not None or (f.copy_of is not None and f.imap is None):
            return False
        parts = _entry_parts(f)
        return bool(parts) and all(self.only_entries(p, own, depth + 1) for p in parts)

    def entries_at(self, f, own, pos):
        """records.entries of f at the positions pos (all where None), None where f has fewer entries than pos reaches
        (a factor of another shape, such as a smaller piece of the carry that a summand contracts)."""
        e = entries(f, own, self.entries_memo)
        if pos is None or e is None or isinstance(e, int):
            return e
        return e[pos] if not len(pos) or e.size > int(np.max(pos)) else None

    @staticmethod
    def unwrapped(t, pos):
        """t read through its negations and re-indexings to what they negate or re-index: (that value, the positions in
        it of t's positions pos, the number of negations passed), so that rev(c) - rev(g c) reads g c in c's places. A
        re-indexing that fills some positions from elsewhere ends the walk."""
        negs = 0
        while True:
            if t.neg_of is not None:
                negs, t = negs + 1, t.neg_of
                continue
            if t.copy_of is not None and t.imap is not None:
                m = t.imap if pos is None else t.imap[pos]
                if np.all(m >= 0):
                    pos, t = m, t.copy_of
                    continue
            return t, pos, negs

    def flips(self, f, own, neg=False, depth=0):
        """f takes some of the carry's entries negated, at every step (c <- x - c) or in some of its alternatives
        (where(f, -c, c) + x): the carry's sign flips there, and what the steps add sums with signs (Loops.aggregated).
        neg: f is read under a negation."""
        e = entries(f, own, self.entries_memo)
        if e is None:
            return depth > 12 or any(self.flips(p, own, neg != (f.neg_of is not None), depth + 1)
                                     for p in _entry_parts(f))
        if not holds_some(e):
            return False
        e = e[np.abs(e) != CROSS]
        return bool(np.any(e > 0) if neg else np.any(e < 0))

    def increment(self, c_in, co, k=None):
        """What a carry's new value adds to the carry passed through (c + increment), as an Increment. The value takes
        the carry's entries once (Loops.passes_once: the carry, a re-indexing of it, pieces placed so as to cover it,
        alternatives each of which does), and what it adds to them and how it decays them are read through its
        structure (Loops.split). k: the carry's index in a slotted body, whose new value may replace it instead
        (replacement)."""
        if co is c_in:
            return Increment(None, None, None, None)
        if k in self.replacing:
            replaced = self.replacement(c_in, co, self.replacing[k])
            if replaced is not None:
                return replaced
        if c_in.s <= NEG / 2:
            return Increment(co, None, None, None)     # a carry started at zero: all of it is increment
        own = {id(c_in): self.carry_codes[c_in.uid]}
        try:
            with self.setting(split_memo={}, entries_memo={}):
                self.passes_once(co, c_in, own)
                parts = self.split(co, own)
                incs = [p.value for p in parts if p.value is not None]
                out = None if not incs else incs[0] if len(incs) == 1 else either(*incs)
                flips = out is not None and self.flips(co, own)
                terms = _added(co, c_in) if MODE.terms and out is not None and co.summands is not None else None
        except RecursionError:
            raise Refused(DEEP) from None
        if terms:
            # terms of c + a + ...: those of the operands added to the carry
            out = _bare(out) if any(out is t for t in co.summands) else out
            out.terms = _pnorm(terms)
        if len(parts) == 1:
            return Increment(out, parts[0].rate, parts[0].term, None, flips)
        # pieces that decay differently: each sums its increments over its own memory (Loops.held); the rate a
        # restarted iteration knows is the longest memory among those that add, none where one of them does not decay
        adding = [p for p in parts if p.value is not None] or list(parts)
        slow = None if any(p.rate is None for p in adding) else min(adding, key=lambda p: float(p.rate))
        return Increment(out, slow and slow.rate, slow and slow.term, None, flips, tuple(parts))

    def passes_once(self, co, c_in, own):
        """Refuses a new value that does not take the carry's entries once (Loops.holding), negated or not
        (Loops.flips), saying why: two at one place grow geometrically (c + c, c + roll(c, 1), c - rev(c)), some
        repeated beside others dropped is a piece moved over another, and entries that no index map tells or
        alternatives some of which replace the carry are not sized."""
        if self.holding(co, c_in, own) == "once":
            return
        e = entries(co, own, self.entries_memo)
        if e is None:
            # alternatives some of which replace the carry (a buffer written at the step's index is one), or entries
            # that no index map tells
            parts = co.summands if co.summands is not None else [co]
            raise Refused(REPLACED if any(t.cases and t.place is None for t in parts) else UNTRACED)
        if not holds_some(e):
            raise Refused(NOT_PASSED)
        if np.any(np.abs(e) == CROSS):
            raise Refused(TWICE)
        raise Refused(REPLACED if np.any(e == 0) else MOVED_OVER)

    def split(self, co, own, at=None):
        """What a value that takes the carry's entries adds to them and how it decays them, read through its structure
        at the positions at (all where None), once per value in a Loops.increment call: an Increment per placed piece (a
        piece remembers by its own decay), refused where a positive multiple of the carry is beside it (GROWS,
        Loops.positive_multiple). The carry's entries alone add nothing. A re-indexing reads as its source at the
        positions it takes, and a negation as what it negates (rev(c + x) adds rev(x), and ((1 - r) c)^T decays at r).
        A placement's pieces are read where they land, and alternatives case by case, as one part (Loops.spread).
        A sum passes the carry through its one summand that takes carry entries, read in turn, while each other summand
        is either the carry's entries in their places times a factor, a decay of every part whose rate is the largest
        such factor's scale, or what every part adds. Two summands that take the carry's entries, or one taking them
        out of the places they pass, grow geometrically and are refused."""
        # a chain of sums, each passing the carry through its lead, is walked down iteratively and folded back up, so
        # that a value nested hundreds of re-indexed additions deep (rev(... rev(c) + x ...) + x) costs no recursion
        chain = []
        while True:
            key = (id(co), None if at is None else at.tobytes())
            if key in self.split_memo:
                result = self.split_memo[key]
                break
            if self.only_entries(co, own):
                result = (Increment(None, None, None),)
                break
            if co.copy_of is not None and co.imap is not None:
                src = co.imap if at is None else co.imap[at]
                co, at = co.copy_of, np.unique(src[src >= 0])
                continue
            if co.neg_of is not None:
                co = co.neg_of
                continue
            if co.place is not None or co.cases:
                result = self.split_memo[key] = self.spread(co, own, at)
                break
            summands = co.summands if co.summands is not None else [co]
            ents = [(t, self.entries_at(t, own, at)) for t in summands]
            # the summands that take some of the carry's entries (alternatives of them where None)
            passed = [(t, e) for t, e in ents if e is None or holds_some(e)]
            if len(passed) != 1 or passed[0][0] is co:
                raise Refused(TWICE if len(passed) > 1 else UNTRACED)
            lead, ref = passed[0]
            chain.append((key, co, at, lead, ref, summands))
            co = lead
        for key, co, at, lead, ref, summands in reversed(chain):
            result = self.split_memo[key] = self.summed_parts(result, own, at, lead, ref, summands)
        return result

    def spread(self, co, own, at):
        """A placement's pieces where they land, each with its own parts, or alternatives case by case as one part: the
        cases' increments joined, entry by entry, the carry decaying at the largest rate any has."""
        parts = []
        if co.place is not None:
            tags, ops = co.place
            tags = tags if at is None else tags[at]
            for i, o in enumerate(ops):
                if np.any(tags // PLACED == i + 1):
                    parts += self.split(o, own, np.unique(tags[tags // PLACED == i + 1] % PLACED))
            return tuple(parts)
        # alternatives, each the carry's entries once plus what it adds where it is taken: one that drops some of them
        # replaces the carry there (alternatives inside a case are read in turn)
        for c in co.cases:
            e = self.entries_at(c, own, at)
            if isinstance(e, int) or (e is not None and not np.all((e != 0) & (np.abs(e) != CROSS))):
                raise Refused(REPLACED)
            parts += self.split(c, own, at)
        incs = [p.value for p in parts if p.value is not None]
        fast = max((p for p in parts if p.rate is not None), key=lambda p: float(p.rate), default=None)
        return (Increment(either(*incs) if incs else None, fast and fast.rate, fast and fast.term),)

    def summed_parts(self, below, own, at, lead, ref, summands):
        """A sum's parts from its lead's (below, Loops.split): each other summand is the carry's entries in their
        places times a factor (a decay of every part at the largest such factor's scale), a positive multiple of them
        (refused: GROWS), or what every part adds."""
        parts = below
        inc, rate, term = [], None, None
        lead_at, lead_pos, _ = self.unwrapped(lead, at)

        def in_place(f, pos):
            # f holds the carry's entries where the lead passes them (a join of alternatives as the lead: f is it)
            if f is lead_at and (pos is None) == (lead_pos is None) and (pos is None or np.array_equal(pos, lead_pos)):
                return True
            e = self.entries_at(f, own, pos)
            return ref is not None and holds_some(e) and (np.array_equal(e, ref) or np.array_equal(-e, ref))

        def operand(t, test, depth=0):
            # the carry an operand of an elementwise product, or of one such a product multiplies (a select's step
            # times a moment's decay r m)
            ops = self.operands.get(t.uid, ())
            return any(test(f) or (depth < 3 and operand(f, test, depth + 1)) for f in ops)

        for t in summands:
            if t is lead:
                continue
            # the summand through its negations and re-indexings, in the places of what they negate or re-index
            # (rev(c) - rev(g c) + x, ((1 - r) c)[::-1][perm] + x)
            s, pos, negs = self.unwrapped(t, at)
            here = lambda f, pos=pos: in_place(f, pos)
            takes = lambda f, pos=pos: holds_some(self.entries_at(f, own, pos))
            held = [f for f in (s.factors or []) if here(f)]
            # the carry times a factor: a deterministic rate, or an elementwise product with the
            # carry itself as an operand (in a fixed-width depth analysis a contraction W c is a
            # product too, and its flattened factors hold c: a matrix acting on the carry is no decay)
            direct = len(s.factors or []) == 1 or operand(s, here)
            if not held and ((len(s.factors or []) == 1 and takes(s.factors[0])) or operand(s, takes)):
                raise Refused(TWICE)              # the carry's entries times a factor out of their place
            if len(held) == 1 and float(held[0].top()) > NEG / 2 and direct:
                rr = s.top() - held[0].top() if len(s.factors) > 1 else s.c
                if self.positive_multiple(s, here, ref, own, pos, negs):
                    raise Refused(GROWS)
                if rate is None or rr > rate:
                    rate, term = rr, s
                continue
            inc.append(t)
        # what the other summands add lands in every part, and their decay (the largest) decays every part
        out = []
        for p in parts:
            adds = ([p.value] if p.value is not None else []) + inc
            faster = rate is not None and (p.rate is None or rate > p.rate)
            out.append(Increment(joined(*adds) if adds else None, rate if faster else p.rate,
                                 term if faster else p.term))
        return tuple(out)

    def positive_multiple(self, t, in_place, ref, own, pos=None, negs=0):
        """Whether a term of a carry's new value is the carry, entry for entry as it passes, times a factor known to be
        positive whose size no rate of the program sets (a positive literal, a nonnegative value such as a gate's
        sigmoid): beside the carry passed through it makes (1 + f) c, which grows geometrically over the loop, where
        c - r c and (1 - r) c decay. A factor of unknown sign (exp(g) - 1 of a recurrent state's exp(g) h) or set by a
        hyperparameter rate (whose loop rule holds r L at order one) is read as a decay. A negation counts once per
        sign it changes (-(-(c/2)) adds c/2)."""
        ops = self.operands.get(t.uid)
        if ops is None:
            return False
        for a, f in (ops, ops[::-1]):
            if in_place(a):
                break
        else:
            return False
        e = self.entries_at(a, own, pos)
        positive = (negs % 2 == 0) == (e is ref or np.array_equal(e, ref))   # -(f c) and f (-c) subtract f c
        v = f.val
        if v is not None:
            v = np.asarray(v)
            if not (np.all(v > 0) or np.all(v < 0)):
                return False
            positive = positive == bool(np.all(v > 0))
        elif not f.nonneg:
            return False
        # a rate that a hyperparameter of the program sets (hp:...), which the loop rule holds at r L of order one
        return positive and not hps(f.top())

    def loop_rate(self, c_in, co, held=None):
        """The rate r per step at which a fixed-length loop's carry decays: d of the new carry's variable as a
        linear function of the carry, u c + d c (held: Interp.hold), where d moves with a hyperparameter: (1 - r) c,
        c - r c, g + (1 - r) c (optax's momentum), c + r (g - c), a weight decay's p - lr wd p, (p - lr g) / (1 + lr wd)
        and h c for a bare hyperparameter h (u = 0) alike. Where the new carry holds the carry with no such factor, the
        largest r by which a part of its new value is a part of the carry times hyperparameters alone: a decay through
        another carry, as schedule-free's z decays through the parameters it shares its initial value with. None
        without a rate that moves with a hyperparameter. Over the loop the factors compound to exp(-r L), whose input
        r L is held at its own scale (MATH.md §6), as for a loop whose length grows, a bare hyperparameter's L log h at
        order one only with h of order one."""
        if not MODE.terms or co is c_in:
            return None
        d = (held or {}).get(c_in.uid, (0.0, None))[1]
        if d is not None and float(d) > NEG / 2 and hps(d):
            return d
        rate, base = None, {}
        for dv, p in ((c_in.terms or []) if co.terms else []):
            k = frozenset(dv)
            if float(p.top()) > NEG / 2 and (k not in base or float(p.top()) > float(base[k].top())):
                base[k] = p
        for dv, p in (co.terms if base else []):
            keys = frozenset(dv)
            if float(p.top()) <= NEG / 2:
                continue
            for k0, p0 in base.items():
                if k0 < keys and all(k.startswith("hp:") for k in keys - k0):
                    r = p.top() - p0.top()
                    if hps(r) and (rate is None or float(r) > float(rate) + 1e-9):
                        rate = r
        return rate

    def carried(self, held, c_in, inc, init, kind=None, wax="slot"):
        """A carry made of what it holds (its initial value where its memory keeps it, the increments its memory sums,
        the carry so far), its terms generic in its decay's rate (decayed) and its fluctuation renewed where its memory
        is shorter than its loop (renewed)."""
        return self.renewed(self.decayed(self.flat(*held, kind=kind, wax=wax), c_in, inc), not init)

    def decayed(self, rec, c_in, inc):
        """A decaying carry remembers min(L, 1/r) steps: with r L = Theta(1) (MATH.md §6) its value
        depends on the rate generically, so its parts are generic in the rate's directions (the terms of the decays of
        inc, an Increment, each placed piece's)."""
        ts = [p.term for p in (inc.parts or [inc]) if p.term is not None and p.term.terms]
        if not MODE.terms or not ts or float(rec.top()) <= NEG / 2:
            return rec
        own = {k for dv, _ in _parts(c_in) for k in dv}
        dirs = {k for t in ts for dv, _ in t.terms for k in dv} - own
        if dirs:
            g = {k: GENERIC for k in sorted(dirs)}   # in a fixed order: a tie between them goes the same way every run
            rec.terms = [(_dv_add(dv, g), p if p is not rec else _bare(rec)) for dv, p in _parts(rec)]
        return rec

    def held(self, inc, eL, mode, kind="vec", wax="slot", at=None):
        """A carry's increments summed over the slots its memory holds (Loops.memory, Loops.aggregated), each placed
        piece over its own (Increment.parts): (their sum, whether some piece's memory keeps the initial value)."""
        sums, init = [], False
        for p in inc.parts or (inc,):
            e, keep = self.memory(p.rate, inc.replaced, eL, at)
            init = init or keep
            sums.append(self.aggregated(p.value, e, mode, kind=kind, wax=wax, replaced=inc.replaced, short=not keep,
                                        flips=inc.flips))
        return (sums[0] if len(sums) == 1 else self.flat(*sums, kind=kind, wax=wax)), init

    def memory(self, r, replaced, eL, at=None):
        """A decaying carry (rate r per step) remembers min(L, 1/r) steps and forgets its initial value when r L ->
        infinity, and one replaced by a value that does not read it (replaced 'fresh', Increment) remembers one.
        With at, the loop's instruction, the decay's r L joins self.decays: a requirement that it is Theta(1), as a
        transcendental's input is (MATH.md §6)."""
        if replaced == "fresh":
            return 0.0, False
        if r is None or float(r) <= NEG / 2:
            return eL, True
        if at is not None:
            self.decays.append((r + eL, self.where_of(at)))
        return min(eL, -r), float(r) + float(eL) <= 1e-9

    @staticmethod
    def same(a, b):
        if abs(a.s - b.s) > 1e-9 or abs(max(a.m, NEG) - max(b.m, NEG)) > 1e-9 or set(a.dep) != set(b.dep):
            return False
        return all(abs(a.dep[z][0] - b.dep[z][0]) < 1e-9 and abs(a.dep[z][1] - b.dep[z][1]) < 1e-9 for z in a.dep)

    def scan(self, eqn, ins):
        P, eL = eqn.params, self.pair.length.get(id(eqn), 0.0)
        body, nc, ncar = P["jaxpr"], P["num_consts"], P["num_carry"]
        L, rev = int(P["length"]), bool(P.get("reverse", False))
        consts, carry0, xs = list(ins[:nc]), list(ins[nc:nc + ncar]), list(ins[nc + ncar:])
        bconsts = [self.constant(v, c) for v, c in zip(body.jaxpr.constvars, body.consts)]
        if eL < -1e-9:
            raise Refused(SHRINKS)
        bj = body.jaxpr
        loop = Loop(len(self.path), changing(bj, nc, ncar), eL > 1e-9, id(eqn), id(body), [0])
        with self.setting(loops=self.loops + (loop,), calls=self.calls + (eqn,)):  # (Interp.drawn, Interp.where_of)
            if eL <= 1e-9:
                return self.unrolled(eqn, body, bconsts, consts, carry0, xs, L, rev, ncar)
            replacing, reads = replaced_carries(bj, len(consts), ncar)
            with self.setting(_slot_data=[c.uid in self.dset for c in carry0], replacing=replacing,
                              reads=reads, slot_length=eL):
                return self.slotted(eqn, body, bconsts, consts, carry0, xs, eL, rev, ncar)

    def unrolled(self, eqn, body, bconsts, consts, carry, xs, L, rev, ncar):
        """A scan of fixed length (a training loop, a fixed stack of layers): the body once per
        step, in order, each step getting its own slice of a stacked input. In the training loop (the
        scan that carries the parameters) each parameter's carry keeps two terms after every step: its
        initial value, decayed where a step multiplies it by a rate made of hyperparameters alone, and its
        learned change, one term whatever computation made it (MATH.md §6)."""
        ys_by_t = {}
        start = list(carry[:ncar])                # each carry's initial value (a moment's zeros)
        params = {i: (self.parameter_of(c), list(c.terms)) for i, c in enumerate(carry[:ncar])
                  if MODE.terms and self.parameter_of(c) and c.terms}
        # a carry that starts from a parameter's value without being that parameter (a moving
        # average of the weights, Lookahead's slow weights) learns its own change: its own label,
        # so its increment (a rate times the parameter) is not read as its decay
        names = {}
        for i, (nm, init) in params.items():
            names[nm] = names.get(nm, -1) + 1
            if names[nm]:
                params[i] = (f"{nm}~{names[nm]}", init)

        def step(carry, xt, at=None, values=()):
            """The body on one step: its outputs, each carry's decay, and the carries after it (a trained
            parameter relabelled as its two terms, and a parameter still). values: each stacked input's slice's
            values where the program fixes them (an arange's step position, which a key folds in), or None."""
            with self.setting(path=self.path if at is None else self.path + (("step", id(body), at),),
                              step_carries=frozenset(c.uid for c in carry[:ncar]), carry_scaled={}):
                xt = [self.slice_of(x, v) for x, v in zip(xt, values or [None] * len(xt))]
                outs = self.eval(body.jaxpr, bconsts, consts + carry + xt)
                held = [self.marks(v, o) for v, o in zip(body.jaxpr.outvars[:ncar], outs[:ncar])]
            rates = [self.loop_rate(c, o, h) for c, o, h in zip(carry[:ncar], outs[:ncar], held)]
            self.carry_rates.update(h for i, r in enumerate(rates) if r is not None and i not in params for h in hps(r))
            new = list(outs[:ncar])
            for i, (name, init) in params.items():
                new[i] = self.two_terms(new[i], name, init)
                self.ponly.add(new[i].uid)        # a trained parameter is a parameter
                self.dset.discard(new[i].uid)
                # the first step's change, from the initial parameters: the hyperparameters its update itself reads
                # (a later step's moves with every rate whose change the gradient carries)
                self.first_change.setdefault(name.split("~")[0], [(dv, q) for dv, q in (new[i].terms or [])
                                                                   if any(k.startswith("dW:") for k in dv)])
                if rates[i] is not None:
                    self.first_decay.setdefault(name.split("~")[0], rates[i])
            self.loops[-1].repeats[0] += bool(params)     # (a training step taken: a draw afresh is new at the next)
            return outs, rates, new

        xvars = eqn.invars[len(eqn.invars) - len(xs):]
        fixed = [None if x.kind == "stack" else self.value_of(v, x) for v, x in zip(xvars, xs)]
        for t in (range(L - 1, -1, -1) if rev else range(L)):
            xt = [x.items[t] if x.kind == "stack" else x for x in xs]
            for x, xi in zip(xs, xt):
                if x.uid in self.gauge_in:
                    self.gauge_in[xi.uid] = self.gauge_in[x.uid]
            # the training loop's steps are one program (its last step, the steady state's, stands);
            # a fixed stack's steps are its layers
            last = carry
            outs, rates, carry = step(carry, xt, None if params else t, [None if f is None else f[t] for f in fixed])
            ys_by_t[t] = outs[ncar:]
        if params and L:
            kept = set(params) | {i for i, v in enumerate(body.jaxpr.outvars[:ncar]) if _bits(v)}
            carry, rates = self.steady_state(step, carry, xt, last, rates, kept, start, ncar)
        for i, (name, _) in params.items():
            # the trained parameter is the parameter to a later loop that trains it on (a second phase of training)
            self.gauge_in.setdefault(carry[i].uid, name.split("~")[0])
        if L:
            # a fixed length: each decaying carry's r L (L of order one) at its own scale
            self.decays.extend((r, self.where_of(eqn)) for r in rates if isinstance(r, D) and float(r) > NEG / 2)
        return carry + [R("stack", items=list(y)) for y in zip(*(ys_by_t[t] for t in range(L)))]

    def slice_of(self, x, value=None):
        """One step's slice of a stacked input that holds one record for every step (the data of a training loop, a
        sequence along a fixed axis): another array than the other steps' slices, so a copy of x (copied, the same
        random variable), computed from the data or the parameters as x is, with its values where the program fixes
        them (value: the step's position in an arange, which a key folds in)."""
        if x.kind not in ("vec", "sca", "mat"):
            return x
        c = self.copy(x)
        if value is not None:
            self.concrete[c.uid] = value
        for held in (self.ponly, self.dset, self.reparam):
            if x.uid in held:
                held.add(c.uid)
        if x.uid in self.gauge_in:
            self.gauge_in[c.uid] = self.gauge_in[x.uid]
        return c

    def steady_state(self, step, carry, xt, last, rates, kept, start, ncar):
        """The training loop at its steady state: its last step repeated until the carry stops changing (in the
        verdict's evaluation, self.steady), and then with every carry other than a parameter at its fixed point.
        step: the body on one step; last: the carries into the last step taken; kept: the carries that keep every
        step, the parameters and the keys (a key has no fixed point: one reset to its first value would draw the
        first steps' draws again, and hand the next loop a key these steps split); start: the carries' initial
        values. Returns the carries and the decays' rates after it."""
        if self.steady:
            # training is judged at its steady state: its steps repeat until the carry stops changing
            # (a fixed number of traced steps can stop short of it: an escape from a weak start climbs
            # a quarter power per step)
            for _ in range(STEADY_MAX):
                last = carry
                _, rates, carry = step(carry, xt)
                if all(_levels(a) == _levels(b) for a, b in zip(carry, last)):
                    break
            else:
                # no steady state: the exponents still change after the cap, so there is nothing to
                # judge here. The search still reads the requirements where the steps stopped (a walk
                # crosses such points on its way), and a final answer must settle (autop._violations)
                if not self.diverged:
                    self.outcome = "unsettled"
        # a steady state forgets its transients: every carry other than a parameter (a moment, a
        # moving average) holds what the steady state's own step gives it, its fixed point, however
        # large its first steps were, while a parameter keeps every step. The last step is evaluated
        # once with those carries at their initial values (a moment's zeros: each then holds its
        # increment, the fixed point's level at a rate of order one, as the loop rule has it in a
        # loop of fixed length) and once from the carries so made (a loop of growing length takes its
        # carries at their fixed point too, typical_parts)
        init = [last[i] if i in kept else start[i] for i in range(ncar)]
        if any(a is not b for a, b in zip(init, last)):
            with self.setting(decays=[]):
                outs, _, _ = step(init, xt)
            steady = [last[i] if i in kept else outs[i] for i in range(ncar)]
            outs, _, carry = step(steady, xt)
        return carry, rates

    @staticmethod
    def two_terms(c, name, init):
        """A parameter's carry as two terms: its initial value, decayed where a decay acts on it (the
        initial value times a rate made of hyperparameters alone, p - lr u - wd p or a coupled
        g + lam p, whatever the rate is called: the loop rule holds its r T), and its learned change
        (the rest, which also depends on the data)."""
        if c.kind == "stack" or not c.terms:
            return c
        ik = {k for dv, _ in init for k in dv}
        rest = [(dv, p) for dv, p in c.terms if not set(dv) <= ik]
        if not rest:
            return c
        decay = [p for dv, p in rest if ik & set(dv) and all(k in ik or k.startswith("hp:") for k in dv)]
        by_obj = {}
        for dv, p in rest:
            if not any(p is q for q in decay):
                g = _gk(dv)
                lab = f"dW:{name}" if g in (None, "grad:*", "grad:0") else f"dW:{name}@{g[5:]}"
                by_obj.setdefault(lab, []).append(p)
        with _off():
            parts = [(dv, joined(p, *decay) if decay else p) for dv, p in init]
            for lab, ps in by_obj.items():
                parts.append(({lab: 1.0}, joined(*ps)))
        return _alias(c, terms=_pnorm(parts))

    def slotted(self, eqn, body, bconsts, consts, carry0, xs, eL, rev, ncar):
        """A scan over a scaled number of slots (layers in a depth analysis): the body once, on every
        slot at once. Its stacked inputs are the current slot's members; the carry is the initial
        value plus the increments of the slots it holds (a fixed point, joined across iterates).
        A carry computed from the data stays data in the body (each record standing for it, so the
        gauge reads a parameter's first use there, as a looped stack's weights meet the stream).
        The body is read in four passes: to its carries' fixed point over the slots (Loops.fixed_point), to the terms
        of a typical slot's carry at that point (Loops.typical_parts), once more for the outputs and each carry's
        increment, and a last time with each carry as it stands through its slot where the loop also outputs per-slot
        values (Loops.body's through)."""
        for x in xs:
            for r in (x.items if x.kind == "stack" else [x]):
                for z in r.dep:
                    z.br[0].slot = True
        xsl = [relaid(x, "slot", "vec") if x.kind in ("vec", "stack") else x for x in xs]
        for x, xl in zip(xs, xsl):                # a parameter's slices are still that parameter
            if x.uid in self.gauge_in:
                self.gauge_in[xl.uid] = self.gauge_in[x.uid]
        self.dset.update(xl.uid for x, xl in zip(xs, xsl) if x.uid in self.dset)   # and the data's are data
        c0 = [relaid(c, "slot", "vec") if c.s > NEG / 2 else R("vec", wax="slot") for c in carry0]
        mode = "suffix" if rev else "prefix"
        carry = self.fixed_point(body, bconsts, consts, c0, xsl, eL, mode, ncar)
        pnames_all = {i: self.parameter_of(c) for i, c in enumerate(carry0[:ncar]) if self.parameter_of(c)}
        # the size is the number of training steps: the loop carries parameters and its steps compute an objective's
        # gradient, reading its seed, the gradient's mark, or calling a jitted step that does (trace.marked_gradients: a
        # loop that only starts from a parameter, a learned initial state, is no training), and nothing in the program
        # shrinks as it grows (over the batch size at a fixed budget, the batch does)
        if pnames_all and not self.pair.shrinks and (reads_any(body.jaxpr, self.pair.seed) or any(
                _gk(dv) for r in bconsts + consts for dv, _ in (r.terms or ()))):
            self.over_steps = True
        if MODE.terms and not self.diverged:
            carry = self.typical_parts(body, bconsts, consts, c0, carry, xsl, eL, mode, ncar, pnames_all)
        outs = self.body(body, bconsts, consts, carry, xsl)
        finals, through = [], {}
        for i, (c00, ci, co) in enumerate(zip(carry0, carry, outs[:ncar])):
            ow = self.wax(eqn.outvars[i])
            kind = "vec" if ow is not None else "sca"
            inc = self.increment(ci, co, i)
            if co is not ci and len(outs) > ncar:
                # the carry through this slot: the sum over the slots so far, of which this slot's own
                # increment is one summand, not a term of its own
                agg_p, init_p = self.held(inc, eL, mode)
                through[i] = self.carried((c0[i] if init_p else None, agg_p, ci), ci, inc, init_p)
                if MODE.terms and i in pnames_all and c0[i].terms and through[i].terms:
                    with _off():
                        base = [(dv, Loops.flat(p, wax="slot")) for dv, p in c0[i].terms]
                    through[i] = Loops.two_terms(through[i], pnames_all[i], base)
            tot, init = self.held(inc, eL, "total", kind=kind, wax=ow, at=eqn)
            out = self.carried((c00 if init else None, tot), ci, inc, init, kind=kind, wax=ow)
            if init and c00.s > NEG / 2 and tot.s > NEG / 2:
                out.summands = [c00, tot]            # the initial value passed through, plus the increments
            if MODE.terms and init and i in pnames_all and c00.terms and out.terms:
                out = Loops.two_terms(out, pnames_all[i], list(c00.terms))   # the trained parameter: two terms
            finals.append(out)
        if through:
            # the outputs read the carry through this slot (the sites they reach are recorded again)
            with self.setting(decays=[]):
                outs = self.body(body, bconsts, consts, carry, xsl, through=through)
        # the stacked outputs: per slot, a vector along the slots, a comparison staying one (a guard the forward
        # stack decided and its backward reads again)
        ys = [relaid(y, self.wax(v), None if y.kind == "pred" else "vec")
              for y, v in zip(outs[ncar:], eqn.outvars[ncar:])]
        return finals + ys

    def fixed_point(self, body, bconsts, consts, c0, xsl, eL, mode, ncar):
        """The carries a slotted body holds at its fixed point: each carry the initial value plus the aggregate of its
        increments over the slots, iterated until the carries repeat. Carries that rise again by the same steps, every
        one of them as before, or one past n^50, diverge (self.diverged), as do carries that stop settling: 40 passes
        without the largest move of a carry's scale falling below half the last move recorded (they cycle, or rise by
        unequal steps, which a reading's passes can do where the program holds a power of the size), while carries that
        settle slowly (a damped oscillation of Adam's moments and an average of the weights, schedule-free AdamW's)
        iterate on. The reading is the least fixed point: where a carry rose above the one found and came back on the
        way, the iteration runs again from the start with every carry's scale held at or below it (its start too), and
        the fixed point that run reaches is the reading unless its last pass met the bound or it stopped settling
        (carries that feed each other with a gain of one keep any level they are given, an overshoot's too). A carry
        whose loop forgets its start may fall below it. A carry started at zero shows no decay at
        the first iterate (all of it is increment, summed over the whole loop): once it holds something its decay is
        read, and where that decay remembers fewer slots than the loop runs the iteration starts again with it known,
        since the iterates join upward and a weight's step taken from a moment summed over too many slots (Adam's m at a
        fixed rate) would stay in every later iterate."""
        start = [self.flat(c, wax="slot") for c in c0]
        carry, tops, known = start, [], {}
        # a carry as a user finds it: its path in the scanned function's arguments where the program wrote that function
        # (c[1][0].mu['W0'], fori_loop's through JAX's wrapper, loop_carry[1]: not a library's loop, Flax's nn.scan nor
        # AutoP's rebuilt one), and whether it starts at zero (a moment, an accumulator). The names follow the carries
        # (trace.names_follow), and the scans jax.grad builds have none
        paths = getattr(getattr(body.jaxpr, "debug_info", None), "arg_names", None) or ()
        paths = paths[len(consts):] if program_file(source_file(body.jaxpr)) else ()
        path = lambda k: paths[k] if k < len(paths) else ""

        def named(k):
            zero = " (zero at the start)" if float(c0[k].top()) <= NEG / 2 else ""
            return f"carry {path(k)}{zero}" if path(k) else f"a carry{zero}"
        mark, since = float("inf"), 0     # the move last recorded (each below half the one before it) and its pass
        cap, hit = None, False            # a fixed point a carry overshot on the way, and whether the last pass hit it
        for p in itertools.count():
            outs = self.body(body, bconsts, consts, carry, xsl)
            self.exchanged(carry, outs)
            new, again = [], False
            # every carry past a zero start, or staying at zero (Adam's moments of a parameter no loss reads):
            # increments read whole
            read = all(float(c.top()) > NEG / 2 or float(o.top()) <= NEG / 2 for c, o in zip(carry, outs[:ncar]))
            for k, (c00, ci, co) in enumerate(zip(c0, carry, outs[:ncar])):
                try:
                    inc = self.increment(ci, co, k)
                except Refused as err:
                    err.carry = err.carry or (named(k) if path(k) else None)
                    raise
                if k in known and inc.replaced is None and ci.s <= NEG / 2:
                    inc = inc._replace(rate=known[k].rate, term=known[k].term)
                agg, init = self.held(inc, eL, mode)
                if c00.s <= NEG / 2 and k not in known and inc.replaced is None and inc.rate is not None \
                        and float(inc.rate) > NEG / 2:
                    known[k] = inc
                    again = again or not init
                base = c00 if init else None
                # a nonzero start the loop forgets (a carry above a zero start already moves down by the test below)
                forgets = not init and read and float(agg.top()) > NEG / 2
                if float(agg.top()) < float(ci.top()) - 1e-9 and (float(ci.top()) > float(c00.top()) + 1e-9 or forgets):
                    # the increments fall as the carry grows (SGD on a weight a norm makes scale-free,
                    # whose gradient goes as one over its size), or the carry still holds a start the loop
                    # forgets: the carry held by the last iterate lies above the fixed point, so it moves
                    # halfway back down
                    mid = shifted(agg, (ci.top() - agg.top()) / 2)
                    new.append(self.carried((base, mid), ci, inc, init))
                    continue
                new.append(self.carried((base, agg, ci), ci, inc, init))
            if again:
                carry, tops, mark, since = start, [], float("inf"), p
                continue
            # a carry over a growing number of slots holds no log n (R.logn): the slots' logarithms add up to a count
            # that follows the size, which no constant coefficient of log n is
            new = [_alias(r, logn=None) if r.logn is not None else r for r in new]
            if cap is not None:
                # iterating again from the start under the fixed point found: the least one below it in scale
                over = [float(r.s) > float(c.s) + 1e-6 for r, c in zip(new, cap)]
                new, hit = [c if h else r for r, c, h in zip(new, cap, over)], any(over)
            if all(self.same(a, b) for a, b in zip(new, carry)):
                if cap is None and any(x > float(c.s) + 1e-6 for t in [[float(r.s) for r in start]] + tops
                                       for x, c in zip(t, carry)):
                    # a carry overshot this fixed point on the way, at its start or a pass since (tops; a carry is
                    # flat, its s its top: an optimizer's moment that rose and came back, or a start the loop
                    # forgets), and carries that feed each other with a gain of one keep any level it gave them: the
                    # least fixed point below this one is the reading, iterated from the start held at it
                    cap, tops, mark, since = carry, [], float("inf"), p
                    carry = [c if float(s.s) > float(c.s) + 1e-6 else s for s, c in zip(start, carry)]
                    continue
                return cap if hit else carry
            tops.append([float(r.s) for r in new])
            move = max(abs(float(a.s) - float(b.s)) for a, b in zip(new, carry))
            if move < mark / 2:
                mark, since = move, p
            elif p - since >= 40:
                if cap is not None:
                    return cap
                break
            # growing, from the third pass on: past n^50, or the passes shift the carries by one rise again, so that
            # the same carries rise by the same steps each pass (a carry that lags another, a copy or an average of a
            # parameter, rises by equal steps while it catches up, and its source's rise has stopped)
            if len(tops) >= 3 and cap is None:
                rise = [[b - a for a, b in zip(t0, t1)] for t0, t1 in zip(tops[-3:], tops[-2:])]
                repeats = all(abs(x - y) < 1e-9 for x, y in zip(*rise))
                grow = [k for k, t in enumerate(tops[-1]) if t > 50 or (repeats and rise[1][k] > 1e-6)]
                if grow:
                    self.outcome = "growing"
                    self.why = (f"{named(grow[0])} of a loop over a growing length keeps growing (its scale "
                                f"{tops[-1][grow[0]]:+.2f} and rising by {rise[1][grow[0]]:.2f} each "
                                f"pass of AutoP's reading of the loop): its increments add up faster than anything "
                                f"holds it")
                    return new
            carry = new
        self.outcome = "no fixed point"
        last = tops[-8:]
        spread = [max(t[k] for t in last) - min(t[k] for t in last) for k in range(len(last[-1]))]
        k = max(range(len(spread)), key=spread.__getitem__)
        self.why = (f"the carries of a loop over a growing length find no fixed point, their moves no longer shrinking "
                    f"over 40 passes: {named(k)} had the scales {', '.join(f'{t[k]:+.2f}' for t in last[-6:])} "
                    f"over the last passes, so no reading holds at these exponents")
        return carry

    def body(self, body, bconsts, consts, carry, xsl, through=None):
        """A scan's body on every slot at once, its carries marked as running (never dropped from a
        sum, and the c of a (1 + d) c, near_one)."""
        MODE.protect.update(c.uid for c in carry)   # permanent ids: Python's are reused
        self.dset.update(c.uid for c, d in zip(carry, self._slot_data) if d)
        numbered = 0
        for c, v in zip(carry, body.jaxpr.invars[len(consts):]):
            # its entries, numbered across the carries from 1, as its new value's are read (records.entries)
            n = int(np.prod(v.aval.shape))
            self.carry_codes[c.uid] = np.arange(numbered + 1, numbered + n + 1, dtype=np.int64)
            numbered += n
        key = (id(body.jaxpr), len(carry))
        if key not in self.pair.feeding:
            self.pair.feeding[key] = tuple(frozenset(_feeding(body.jaxpr, {i})[0]) for i in range(len(carry)))
        with self.setting(carrying_records=list(carry), carrying={c.uid: i for i, c in enumerate(carry)},
                          feeding=self.pair.feeding[key]):
            outs = self.eval(body.jaxpr, bconsts, consts + list(carry) + list(xsl), through=through)
        if any(o.kind == "stack" for o in outs[:len(carry)]):
            raise Refused(STACKED)
        return outs

    def typical_parts(self, body, bconsts, consts, c0, carry, xsl, eL, mode, ncar, pnames=None):
        """The terms of a typical slot's carry: the least fixed point at the carry's converged
        size, from the initial value's parts and an unlabelled rest. The iterates before convergence
        are not slots: an early one (a carry still at its initial size) would label the fixed point
        with what only the first few slots see."""
        key = lambda r: sorted((_dvkey(dv), round(float(p.top()), 6)) for dv, p in _parts(r))
        learned = {}
        if pnames:
            # a parameter's rest is its learned change, at the size of the increments the converged
            # carry sums (below the carry where the initial value leads it)
            outs = self.body(body, bconsts, consts, carry, xsl)
            for i in pnames:
                inc = self.increment(carry[i], outs[i], i)
                learned[i], _ = self.held(inc, eL, mode)
        cur = []
        for ci_, (c00, c) in enumerate(zip(c0, carry)):
            r = _bare(c)
            with _off():
                base = [(dv, Loops.flat(p, wax="slot")) for dv, p in (c00.terms or [])] if c00.s > NEG / 2 else []
            # the rest keeps the gradient's marks its carry has (a backward pass through a stack of
            # tied blocks is the gradient all along)
            keys = {_gk(dv) for dv, _ in list(c.terms or []) + base} - {None}
            marks = {} if not keys else {(next(iter(keys)) if len(keys) == 1 else "grad:*"): GENERIC}
            rest = _bare(c)
            if ci_ in learned:
                a = learned[ci_]
                # the learned change's level below the carry's, a scale with its gradient (a float kept the
                # level and dropped the slope in the learning rate, as a gain's terms once did)
                rest = None if a.s <= NEG / 2 else shifted(rest, min(0.0, a.top() - c.top()))
            if base or marks:
                # (a carry started at zero that sums gradients, a moment, is the gradient's term too)
                r.terms = _pnorm(base + ([(marks, rest)] if rest is not None else []))
            cur.append(r)
        for _ in range(8):
            outs = self.body(body, bconsts, consts, cur, xsl)
            nxt = []
            for i, (c00, ci, co) in enumerate(zip(c0, cur, outs[:ncar])):
                inc = self.increment(ci, co, i)
                agg, init = self.held(inc, eL, mode)
                r = _alias(ci, terms=self.flat(c00 if init else None, agg, ci, wax="slot").terms)
                nxt.append(self.renewed(self.decayed(r, ci, inc), not init))
            if all(key(a) == key(b) for a, b in zip(nxt, cur)):
                return nxt
            cur = nxt
        return cur
