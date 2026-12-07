"""The search for exponents that meet the requirements.

Each requirement is the least of its affine pieces at the point where the program was interpreted
(Program.run), and the objective weighs every requirement's deficit, with a light gauge that breaks
exact ties. The search is a trust-region walk on the objective's linear model: a linear program
maximizes the model within a box around the point, and the step is taken where the exact objective
improves. The walk is local, so it starts from several points and keeps the best end."""
import contextlib
import signal
import sys
import threading
import time
from collections import namedtuple

import numpy as np
from scipy.optimize import linprog

from .calculus import MODE
from .program import TOLD, learned
from .trace import snap, warn

REQ = 100.0      # a requirement's weight
SOFT = 1.0       # a term let fall short (autop's shortfall search): below every requirement, above the gauge
GAUGE = 1e-3     # the gauge's weight, far below every requirement: it breaks ties
BOUND = 4.0      # every exponent moves at most this far from the program as written
PROX = 1e-3      # tie-break: the smallest move among equally good model steps, relative to the smallest weight
                 # (far below it, or a gauge move of many hyperparameters is never taken)
START = -2.0     # the corner of small initializations and small updates, where the first walk starts
MAX_STARTS = 32
# ends within this fraction of the best objective are at it: the gauge's lightest weights differ below it
TIE = 1e-4


# one item of the objective: its weight, its affine pieces (it holds where the least of them is at least 0), its label
Item = namedtuple("Item", "weight pieces label")
# a walk's end as solve keeps the best: the objective, the offsets from the program as written, their distance from it,
# and the reading there
End = namedtuple("End", "value theta near ctx")


def value(item, th):
    """An item's deficit at th: the least of its pieces (>= 0 where it holds)."""
    return min(l.val(th) for l in item.pieces)


class Stop(Exception):
    """The end a first Ctrl-C asks for (interrupts, MODE.stop), raised at the walk's next step, where solve keeps the
    best end found (and passes it on before any start has ended). The ranges read MODE.stop themselves and evaluate no
    further point. A second Ctrl-C is a KeyboardInterrupt, which nothing here catches."""


@contextlib.contextmanager
def interrupts():
    """While autop() solves, a first Ctrl-C asks it to end with what it has found: the search stops at its next step
    (Stop) with the best end found, met or not, and the ranges keep the points they followed (a Ctrl-C before the
    search's first start ends has nothing to keep, and autop() raises KeyboardInterrupt). A second Ctrl-C raises
    KeyboardInterrupt at once (one raised inside one of JAX's own callbacks is lost), and one within a second of the
    first is the same Ctrl-C (timeout -s INT signals the process and then its process group). In the main thread, where
    Python runs a signal's handler, and where SIGINT has Python's own handler or none (a background job's, which the
    shell ignores and kill -INT then reaches), not a handler of the program's own."""
    MODE.stop = False
    prev = signal.getsignal(signal.SIGINT)
    first = []                                    # (when the first Ctrl-C came)

    def handler(sig, frame):
        if not first:
            first.append(time.monotonic())
            MODE.stop = True
            print("autop: Ctrl-C: the search and the ranges end at their next step with what they have found (a "
                  "second Ctrl-C stops at once)", file=sys.stderr, flush=True)
        elif time.monotonic() - first[0] > 1.0:
            raise KeyboardInterrupt
    installed = (prev in (signal.default_int_handler, signal.SIG_IGN)
                 and threading.current_thread() is threading.main_thread())
    if installed:
        signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        if installed:
            signal.signal(signal.SIGINT, prev)
        MODE.stop = False


def weighted(ctx, hard=None):
    """The objective's items [Item]: every requirement at weight REQ, except, with
    hard (the shortfall search: whether a requirement's label is kept), those it does not keep, which weigh SOFT (an
    excess, a term above a transcendental's scale, is never let go), and each parameter's first output at unit scale,
    in order of first use from the input: weight 2^-i, so one earlier parameter outweighs any number of
    later ones (a gauge can trade one output's scale against several others')."""
    cache = ctx.__dict__.setdefault("_weighted", {})
    if hard not in cache:
        soft = lambda label: hard is not None and not hard(label) and not label.startswith("scale:")
        out = [Item(SOFT if soft(req.label) else REQ, req.pieces, req.label) for req in ctx.requirements]
        for i, (p, li) in enumerate(ctx.gauge.items()):
            w = GAUGE * 2.0 ** -i
            out += [Item(w, [li], f"G+:{p}"), Item(w, [-li], f"G-:{p}")]
        cache[hard] = out
    return cache[hard]


def objective(ctx, hard=None):
    """The exact objective at ctx.th: the weighted deficits, the gauge's among them, -inf where nothing is read."""
    return sum(t.weight * min(value(t, ctx.th), 0.0) for t in weighted(ctx, hard)) if not ctx.unread else -np.inf


def shortfalls(ctx, theta, hard=None):
    """The terms weighted as requirements that fail at theta, [(deficit, item)] (a deficit below 1e-4 is none: the
    exponents are snapped)."""
    return [(v, t) for t in weighted(ctx, hard) if t.weight == REQ and (v := value(t, theta)) < -1e-4]


def missing(ctx, theta, hard=None):
    """The requirements that fail at theta as the result counts them (Ctx.requirement), each at its worst copy:
    {requirement: (deficit, label)}."""
    out = {}
    for v, t in shortfalls(ctx, theta, hard):
        k = ctx.requirement(t.label)
        out[k] = min(out.get(k, (0.0, "")), (v, t.label))
    return out


def missed(ctx, theta, hard=None):
    """What fails at theta as a user reads it: how many requirements (missing), and the one that misses by most, its
    label (cut short), its deficit and where the program wrote an instruction at which it falls short (Ctx.failing)."""
    fails = missing(ctx, theta, hard)
    if not fails:
        return "none"
    d, label = min(fails.values())
    where = next(iter(ctx.failing(label)), "")
    return (f"{len(fails)} requirement{'s' * (len(fails) != 1)}, the worst "
            f"{label if len(label) <= 90 else label[:87] + '...'} by {d:+.3g}" + (f" (at {where})" if where else ""))


def model_step(ctx, hypers, theta, delta, hard=None):
    """The point that maximizes the objective's linear model within |theta' - theta|_inf <= delta, and the
    model's value there: variables theta' (K), one slack per term (J), each at most every piece of its
    term, and the move sizes (K) with |theta' - theta| <= d."""
    ts = weighted(ctx, hard)
    K, J = len(hypers), len(ts)
    lins, owner = [l for t in ts for l in t.pieces], [j for j, t in enumerate(ts) for _ in t.pieces]
    # a row per piece c + v . theta': its term's slack at most the piece, slack - v . theta' <= c
    idx = {k: i for i, k in enumerate(hypers)}
    At, bt = -np.array([l.grad(idx) for l in lins]).reshape(len(lins), K), np.array([l.c for l in lins])
    St = np.zeros((len(lins), J))
    St[np.arange(len(lins)), owner] = 1.0
    t0 = np.array([theta[k] for k in hypers])
    A = np.vstack([np.hstack([At, St, np.zeros((len(bt), K))]),
                   np.hstack([np.eye(K), np.zeros((K, J)), -np.eye(K)]),
                   np.hstack([-np.eye(K), np.zeros((K, J)), -np.eye(K)])])
    b = np.concatenate([bt, t0, -t0])
    c = np.concatenate([np.zeros(K), -np.array([t.weight for t in ts]), PROX * GAUGE * np.ones(K)])
    bounds = ([(max(-BOUND, theta[k] - delta), min(BOUND, theta[k] + delta)) for k in hypers]
              + [(-1e3, 0.0)] * J + [(0.0, None)] * K)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        return None, None
    return ({k: float(res.x[i]) for i, k in enumerate(hypers)},
            float(sum(t.weight * res.x[K + j] for j, t in enumerate(ts))))


def walk(run, hypers, hard=None, max_iter=200, log=None, start=None):
    """The trust-region walk from start (default: the corner of small initializations and updates), on the
    objective with the gauge. Returns the end (theta, its interpretation). log: a callable given each accepted step."""
    theta = dict(start) if start else {k: START for k in hypers}
    ctx = run(theta)
    if ctx.unread and start:
        # a start inside a runaway has no local model: bisect toward the corner for the converging point
        # closest to it
        lo, hi, corner = 0.0, 1.0, {k: START for k in hypers}
        at = lambda t: {k: theta[k] + t * (corner[k] - theta[k]) for k in hypers}
        for _ in range(6):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if run(at(mid)).unread else (lo, mid)
        theta = at(hi)
        ctx = run(theta)
    f = objective(ctx, hard)
    delta = 1.0
    for it in range(max_iter):
        if MODE.stop:
            raise Stop
        cand, mval = model_step(ctx, hypers, theta, delta, hard)
        if cand is not None:
            cand = {k: snap(v, 24, 1e-6) for k, v in cand.items()}
            if not all(abs(cand[k] - theta[k]) < 1e-7 for k in cand) and mval > f + 1e-6 * max(1.0, abs(f)):
                cctx = run(cand)
                fc = objective(cctx, hard)
                if fc > f + 1e-9 * max(1.0, abs(f)):
                    rho = (fc - f) / (mval - f)
                    if log is not None:            # each requirement at its worst copy, as the result counts them
                        d, dc = len(missing(ctx, theta, hard)), len(missing(cctx, cand, hard))
                        log(f"  search step {it}: {d} requirement{'s' * (d != 1)} missed before it and {dc} after")
                    theta, ctx, f = cand, cctx, fc
                    if rho > 0.75:
                        delta = min(2 * delta, 2 * BOUND)
                    continue                       # the step taken: the next from there
        if delta <= 1.0 / 48:
            break
        delta /= 2
    return theta, ctx


def _starts(prog, given):
    """The offsets from the program as written that the walks start from, in order: each point of given (total
    exponents) and then a seeded perturbation of each, the corner of small initializations and updates (None, walk's
    default), the program as written, and seeded random points without end."""
    H = prog.hypers
    warm = [{k: e.get(k, prog.written[k]) - prog.written[k] for k in H} for e in given]
    prng = np.random.default_rng(1)
    warm += [{k: v + float(prng.uniform(-0.5, 0.5)) for k, v in w.items()} for w in list(warm)]
    yield from warm
    yield None
    yield {k: 0.0 for k in H}
    rng = np.random.default_rng(0)
    while True:
        yield {k: float(rng.uniform(-2.0, 1.0)) for k in H}


def _interrupted(j, ends, best, hard, first, keeps):
    """The warning where a Ctrl-C ends the search in start j + 1: what the answer then is."""
    who, what = (("the search", "the answer") if first else
                 ("a search of the principle's order", "the point it offers, kept only where it improves the order,"))
    if ends:
        return (f"{who} was interrupted in start {j + 1}: {what} is the best of the {len(ends)} "
                f"end{'s' * (len(ends) != 1)} that met every requirement{keeps} so far, before a second end at its "
                f"value confirmed it")
    how = ({"refused": "which was refused", "unsettled": "whose training does not settle"}.get(
        TOLD.get(best.ctx.outcome), "which diverged") if best.value == -np.inf
        else f"missing {missed(best.ctx, best.theta, hard)}")
    return (f"{who} was interrupted in start {j + 1}: no end has met every requirement{keeps}, so {what} is the best "
            f"end found, {how}")


def _ended(ctx, theta, f, met, n, at, hard, first, keeps, warm):
    """How a start ended, for the log: what it reads where it reads nothing, what it misses, or, where it meets
    every requirement kept, how many of the n ends that meet are at the best value (at)."""
    if f == -np.inf or ctx.unsettled:
        return TOLD.get(ctx.outcome, "diverged") + (f" ({ctx.error})" if ctx.error else "")
    if not met:
        return f"missing {missed(ctx, theta, hard)}" + ("" if first else ", of the requirements it keeps")
    given = len({ctx.requirement(t.label) for t in weighted(ctx, hard)    # the ones it lets go short
                 if t.weight == SOFT and value(t, theta) < -1e-4}) if first else 0
    but = (f" but {given} term{'s' * (given != 1)} of the network at initialization alone, which "
           f"give{'s' * (given == 1)} way first" if given else "" if first else keeps)
    count = ("the first end that meets" if n == 1 else
             f"{at} of the {n} ends that meet {'is' if at == 1 else 'are'} at the best value")
    return (f"meeting every requirement{but} ({count}: two at the best value end the search"
            + (f" from start {warm} on" if warm else "") + ")")


def solve(prog, hard=learned, starts=(), log=None):
    """The best end of walks from several starts, as total exponents, and the ties: every end that meets each
    requirement it keeps at the best value. hard: the requirements it keeps (weight REQ), the others weighing SOFT;
    by default every requirement but the terms of the network at initialization alone, which the principle's order
    lets fall short first (µP's output at initialization). starts: total exponents to start from first (another
    program's answer, or where an earlier search stood), each confirmed by a walk from a seeded perturbation of it;
    then the corner of small initializations and updates, the program as written, and seeded random points (_starts),
    until two ends that meet every requirement kept reach the best value of the ends that meet. No end is trusted
    before one meets: the walk can stall where a requirement needs a coordinated move (Depth-muP to CompleteP), and
    its ends tie there. The search does not break a tie between limits: it reports what it found of the set. An
    interrupt (Ctrl-C, Stop) ends the search at the best end that meets, unconfirmed by a second, or where none has
    met at the best end found, and before any start has ended passes the Stop on."""
    H = prog.hypers
    first = hard is learned                         # (the search autop() runs first, not one of the order's)
    keeps = " that carries learning" if first else " it keeps"
    warm = 2 * len(starts)                          # the given starts and their perturbations
    best, ends, cut = None, [], False
    for j, start in zip(range(MAX_STARTS + warm), _starts(prog, starts)):
        try:
            theta, ctx = walk(prog.run, H, hard, log=log, start=start)
        except Stop:
            if best is None:
                raise                                 # nothing to keep: the caller stands where it stood
            warn(_interrupted(j, ends, best, hard, first, keeps))
            cut = True
            break
        f = objective(ctx, hard)
        met = not ctx.unread and not ctx.unsettled and not shortfalls(ctx, theta, hard)
        if met:
            ends.append((f, dict(theta)))
        # the ends that meet every requirement kept at the best value found: two end the search
        top = max((e[0] for e in ends), default=0.0)
        at = sum(1 for e in ends if e[0] >= top - TIE * max(1.0, abs(top)))
        if log is not None:
            log(f"search: start {j + 1} of at most {MAX_STARTS + warm} ended "
                + _ended(ctx, theta, f, met, len(ends), at, hard, first, keeps, warm))
        # the best end, and of ends equally good the one nearest the program as written (theta is the offset from
        # it), so that an exponent no requirement pins is where a walk from the program as written left it
        near = sum(abs(v) for v in theta.values())
        if best is None or f > best.value + 1e-9 * max(1.0, abs(f)) or (
                f > best.value - 1e-9 * max(1.0, abs(f)) and near < best.near - 1e-9):
            best = End(f, theta, near, ctx)
        # done once two ends that meet every requirement reach the best value found: ends that miss some can tie at a
        # stall that a later start leaves (a warm search that stalls with an epsilon short where a later start meets)
        if j + 1 >= warm and at >= 2:
            break
    top, ties = best.value, {}                      # the ends at the best value, one per point of the 1/24 grid
    for f, th in ends:
        if f < top - TIE * max(1.0, abs(top)):
            continue
        e = prog.totals(th)
        ties.setdefault(tuple(round(24 * e[k]) for k in H), e)
    return {"exponents": prog.totals(best.theta), "ties": list(ties.values()), "cut": cut}
