"""AutoP's front end: autop() and check(), the principle's order where nothing meets every requirement, and the
gauge and the answer set (the range of each exponent where the principle admits more than one answer).

    from autop import autop
    result = autop(program_at, base={"width": 64}, symbol="width")
    result.exponents      # {"init:W1": -0.5, "hp:lr/W1": -1.0, ...}: exponents of the size
    result.intervals      # {hyper: (lo, hi)}: the range over the answers and the directions the requirements
                          # leave free at the answer, other than those the gauge fixes (lo == hi: unique)
    result.symmetries     # exact symmetries of the program, fixed by the gauge
    result.unused         # parameter or hp leaves the program never reads (they get no exponent)
    result.meets          # whether result.exponents meet every requirement of the principle
    result.violations     # if not, the requirements they miss and by how much (as check() reports)
    result.leading        # under a short term's requirement, the term it falls short of (often the one that grew)
    result.warnings       # what autop() warned while it solved
    result.written        # the exponents of the program as written (measured from its two traces): a multiplier
                          # on top of the program, (size ratio)^(exponent - written), turns it into the answer
    result.apply(params, hp, ratio)   # the program's own trees at ratio times the base, scaled to the answer

    from autop import check
    check(program_at, base, symbol, {"init:W1": -0.5, ...})   # Check(meets, violations)

program_at(sizes) returns (fn, (params, data, hp)): fn(params, data, hp) is the whole training program,
which trains from the initial parameters `params` for a few steps (a scan; autop.cases.mlp.train is one)
and returns a loss of the trained parameters. The hyperparameters are the initialization scale of every
parameter leaf and every scalar leaf of hp. The program is traced at two sizes, and the calculus repeats
its training step until training reaches its steady state, where the requirements are judged.
"""
import math
import re
import textwrap
import time
from collections import namedtuple
from dataclasses import dataclass, field
from fractions import Fraction

import jax
import numpy as np
from scipy.optimize import linprog

from . import search
from .calculus import MODE, Refused
from .prims import COMPARE
from .program import LABEL, TOLD, Lin, Program, initial_only, learned, term_origins
from .symmetry import describe, exact_symmetries
from .trace import init_key, leaf_name, warn, warned


@dataclass
class Result:
    exponents: dict
    intervals: dict = field(default_factory=dict)
    symmetries: list = field(default_factory=list)
    answers: list = field(default_factory=list)
    unused: list = field(default_factory=list)      # inputs the program never reads, or that change nothing
                                                    # (an exact symmetry on their own): no exponent
    meets: bool = True      # whether the exponents meet every requirement
    violations: list = field(default_factory=list)  # if not: [(requirement, deficit)] at the exponents,
                                                    # the closest point the search reached
    written: dict = field(default_factory=dict)     # the exponents of the program as written
    sources: dict = field(default_factory=dict)     # an instruction the violations name (tanh#3) -> where the
                                                    # program wrote it, file:line (function)
    leading: dict = field(default_factory=dict)     # a short term's requirement -> the term it falls short of
    warnings: list = field(default_factory=list)    # what autop() warned while it solved, each once
    symbol: str = ""        # the size that grows, as autop() was given it: the n of the printed table

    def multipliers(self, ratio):
        """The factor on each hyperparameter of the program as written (an initialization's values, a learning
        rate) that gives the answer at ratio times the base size: ratio ** (exponent - written)."""
        return {k: ratio ** (e - self.written.get(k, 0.0)) for k, e in self.exponents.items()}

    def apply(self, params, hp, ratio):
        """params and hp of the program as written at ratio times the base size, scaled to the answer: each parameter
        leaf by its initialization's multiplier, each hyperparameter by its own, and a leaf with no exponent (one
        initialized at zero, one the program never reads) as it is."""
        m = self.multipliers(ratio)

        def scaled(tree, key):
            def leaf(path, x):
                k = key(leaf_name(path))
                return x * m[k] if k in m else x
            return jax.tree_util.tree_map_with_path(leaf, tree)
        return scaled(params, init_key), scaled(hp, lambda name: f"hp:{name}")

    def __repr__(self):
        """The answer as a table of powers of the size n: a row for each parameter, a column for its initialization
        scale and for each hyperparameter the program gives every parameter (hp:lr/W1 is row W1, column lr), and the
        other hyperparameters under it by name. 1 is no scaling, and a * marks an exponent the answers leave a range
        (Result.intervals), listed below the table."""
        cells, others = _layout(self.exponents)
        free = {k for k, (lo, hi) in self.intervals.items() if k in self.exponents and hi - lo > 1e-6}
        cell = lambda k: _power(self.exponents[k]) + "*" * (k in free)
        many = lambda n, what: f"{n} {what}{'s' if n != 1 else ''}"
        counts = f"({many(len(self.answers), 'answer')}, {len(self.symmetries)} exact symmetr" \
                 f"{'ies' if len(self.symmetries) != 1 else 'y'})"
        verdict = ("meets every requirement" if self.meets else
                   "no exponents meet every requirement, the closest point found")
        rows = [f"AutoP rule{_size(self.symbol)}: {verdict}", counts, ""]
        rows += _grid(cells, cell)
        if others:      # (their names aligned with the table's first column)
            w = max([len(k) - 3 for k in others] + [len(r) for _, r in cells.values()] + [9] * bool(cells))
            rows += ["", "  other hyperparameters"] * bool(cells)
            rows += [f"  {k.removeprefix('hp:'):<{w}}   {cell(k)}" for k in others]
        name = lambda k: " ".join(cells[k]) if k in cells else k.removeprefix("hp:")
        moves = lambda d: _wrap(", ".join(f"{name(k)} {_fraction(v, True)}".replace(" ", "\0")   # (no break in a move)
                                          for k, v in d.items() if abs(v) > 1e-6)).replace("\0", " ")
        if free:
            w = max(len(name(k)) for k in free)
            rows += ["", "  * not unique: every exponent of the range meets every requirement"]
            rows += [f"    {name(k):<{w}}   {_power(self.intervals[k][0])} to {_power(self.intervals[k][1])}"
                     for k in self.exponents if k in free]
        if self.symmetries and max(sum(abs(v) > 1e-6 for v in d.values()) for d in self.symmetries) <= 8:
            rows += ["", "  exact symmetries (fixed by the gauge), as shifts of the exponents:"]
            rows += [moves(d) for d in self.symmetries]
        elif self.symmetries:       # (a large model's would fill the screen)
            rows += ["", "  exact symmetries (fixed by the gauge): in .symmetries, each a shift of the exponents"]
        for i, b in enumerate(self.answers[1:]):
            rows += ["", f"  answer {i + 2} differs from answer 1 by:",
                     moves({k: b[k] - self.answers[0][k] for k in b})]
        if self.violations:
            rows += [""] + _missed(self.violations, self.sources, self.leading, 5)
        if self.unused:
            rows += ["", _wrap(f"unused (no exponent): {', '.join(self.unused)}", 2)]
        rows += [line for m in self.warnings for line in ["", _wrap(f"warning: {m}", 2)]]
        return "\n".join(rows)


@dataclass
class Check:
    meets: bool
    # [(requirement, deficit)]: a deficit < 0 is the exponent by which it fails
    violations: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)     # as Result.sources
    leading: dict = field(default_factory=dict)     # as Result.leading
    as_written: dict = field(default_factory=dict)  # the hyperparameters left out of the table, at their exponent as
                                                    # written
    symbol: str = ""                                # as Result.symbol

    def __repr__(self):
        """Each missed requirement on a row: the factor it is off by as a power of the size n (n^-1/2: too small by
        n^1/2), the term that leads its instruction's input, and where the program wrote the instruction."""
        n = sum(not isinstance(d, str) for _, d in self.violations)       # (an outcome leads, no requirement)
        first = any(_rank(r) < 2 for r, d in self.violations if not isinstance(d, str))
        told = [r for r, d in self.violations if isinstance(d, str)]
        count = f"{n} requirement{'s' * (n != 1)} missed" + (" (decays and excesses first)" if first else "")
        head = "meets every requirement" if not self.violations else ", ".join(told + [count] * (n > 0))
        rows = [f"Check{_size(self.symbol)}: {head}"]
        if self.violations:
            rows += [""] + _missed(self.violations, self.sources, self.leading, 12)
        if self.as_written:
            rows += ["", _wrap("left as written: " + ", ".join(
                f"{k} {_power(e)}" for k, e in self.as_written.items()), 2)]
        return "\n".join(rows)


def _size(symbol):
    """The size's name in a print's first line (", n = width")."""
    return f", n = {symbol}" if symbol else ", n = the size"


def _fraction(e, signed=False):
    """An exponent as a fraction (-1/2, 3/4, 1), or as a decimal where no fraction of denominator up to 48 is within
    1e-6 of it. signed: with its sign where positive (a shift: +1/2)."""
    f = Fraction(float(e)).limit_denominator(48)
    s = ((str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}") if abs(float(f) - e) < 1e-6
         else f"{e:.3g}")
    return "+" + s if signed and e > 0 else s


def _power(e):
    """An exponent as the power of the size n that it stands for: 1 (no scaling), n, n^-1/2, n^3/4."""
    return "1" if abs(e) < 1e-9 else "n" if abs(e - 1) < 1e-9 else f"n^{_fraction(e)}"


def _wrap(text, indent=4):
    """A long line folded at 100 columns, its later lines two further in."""
    return textwrap.fill(text, 100, initial_indent=" " * indent, subsequent_indent=" " * (indent + 2),
                         break_long_words=False, break_on_hyphens=False)


def _layout(keys):
    """Where each hyperparameter goes in Result's table: {key: (column, row)} for an initialization scale (column
    init) and for a hyperparameter that the program gives each parameter (hp:lr/W1: column lr, row W1, also for a
    parameter without an initialization scale, a bias that starts at zero), and the keys of the others in order."""
    leaves = sorted((k[5:] for k in keys if k.startswith("init:")), key=len, reverse=True)
    cells, rest = {f"init:{leaf}": ("init", leaf) for leaf in leaves}, []
    for k in keys:
        if k.startswith("hp:"):
            leaf = next((leaf for leaf in leaves if k.endswith("/" + leaf)), None)
            if leaf is None:
                rest.append(k)
            else:
                cells[k] = (k[3:-len(leaf) - 1], leaf)
    groups = sorted({c for c, _ in cells.values()} - {"init"}, key=len, reverse=True)
    others = []
    for k in rest:
        g = next((g for g in groups if k.startswith(f"hp:{g}/")), None)
        if g is None:
            others.append(k)
        else:
            cells[k] = (g, k[len(g) + 4:])
    return {k: cells[k] for k in keys if k in cells}, others


def _grid(cells, cell):
    """The table's rows: the parameters by name, the column init first and the learning rate next where the program
    names one lr, and - where a parameter has no such hyperparameter."""
    if not cells:
        return []
    at = {rc[::-1]: k for k, rc in cells.items()}
    names = sorted({r for _, r in cells.values()})
    cols = list(dict.fromkeys(c for c, _ in cells.values()))
    cols.sort(key=lambda c: (c != "init", c not in ("lr", "learning_rate")))
    table = [["parameter"] + cols] + [[r] + [cell(at[r, c]) if (r, c) in at else "-" for c in cols] for r in names]
    widths = [max(len(row[i]) for row in table) for i in range(len(cols) + 1)]
    return ["  " + "   ".join(f"{x:<{w}}" for x, w in zip(row, widths)).rstrip() for row in table]


def _moves(d):
    """A direction as it is printed: each exponent it moves and by how much (hp:lam +1, init:W -0.5)."""
    return ", ".join(f"{k} {v:+.3g}" for k, v in d.items() if abs(v) > 1e-6)


def _shown(label, k=4):
    """A requirement's label as it is printed: a term carried past the cap is the term (^*, ~merged), and past k
    origins the rest are counted (term:div:dW:a,dW:b,dW:c,dW:d,+9 more). Result.violations keeps the labels whole."""
    label = label.removesuffix("~merged").replace("^*", "")
    parts = label.split(":", 2)
    return f"{parts[0]}:{parts[1]}:{_few(parts[2], k)}" if len(parts) == 3 else label


def _few(origins, k=4):
    """A term's origins with those past the k-th counted (dW:a,dW:b,dW:c,dW:d,+9 more)."""
    o = origins.replace("^*", "").split(",")
    return ",".join(o) if len(o) <= k else f"{','.join(o[:k])},+{len(o) - k} more"


def _beside(name, lead):
    """The term that leads a short term's instruction, as printed beside it: whole where it prints apart from the short
    term, and otherwise by the origins each holds that the other does not (the same with init:v for rest)."""
    mine = name.removesuffix("~merged").split(":", 2)[-1]
    if _few(lead) != _few(mine):
        return _few(lead)
    a, b = mine.replace("^*", "").split(","), lead.replace("^*", "").split(",")
    gain, lose = [o for o in b if o not in a], [o for o in a if o not in b]
    return ("the same" + (f" with {_few(','.join(gain))}" if gain else "")
            + (f" for {_few(','.join(lose))}" if lose else ""))


def _missed(violations, sources, leading, k):
    """The first k violations as a table: each requirement, the factor it is off by as a power of the size (below one
    for a term that falls short, above one for a term above its instruction's scale, a scale: requirement), the term
    it falls short of where that term leads its instruction's input, and where the program wrote the instruction.
    An outcome (diverged, refused, unsettled) leads on a line of its own, and the instructions that the labels name
    follow with where the program wrote them (max#0 is at model.py:41)."""
    shown = violations[:k]
    rows = [f"  {name}: {d}" for name, d in shown if isinstance(d, str)]
    table = [[_shown(name), _power(-d if name.startswith("scale:") else d),
              _beside(name, leading[name]) if leading.get(name) else "", sources.get(name, "")]
             for name, d in shown if not isinstance(d, str)]
    if table:
        table.insert(0, ["requirement", "off by", "next to", "where"])
        keep = [i for i in range(4) if any(row[i] for row in table[1:])]
        widths = {i: max(len(row[i]) for row in table) for i in keep}
        rows += [""] * bool(rows)
        rows += ["  " + "   ".join(f"{row[i]:<{widths[i]}}" for i in keep).rstrip() for row in table]
    if len(violations) > k:
        rows.append(f"  and {len(violations) - k} more")
    named = dict.fromkeys(m for name, _ in shown for m in re.findall(LABEL, f"{name} {leading.get(name, '')}"))
    where = [f"  {m} is at {sources[m]}" for m in named if sources.get(m)]
    return rows + ([""] + where if where else [])


def _program(program_at, base, symbol, scaled):
    """The program traced at two sizes, ready to interpret. An instruction the calculus has no rule for
    is refused with an error naming it, never answered silently."""
    prog = Program(program_at, base, symbol, scaled=scaled)
    ctx = prog.run({k: 0.0 for k in prog.hypers})
    if ctx.outcome == "refused":
        raise Refused(f"the calculus does not handle this program: {ctx.error}")
    if ctx.over_steps:
        warn("the size is the number of training steps: the exponents keep each step's change at its scale at "
             "initialization, the same training in continuous time (finer steps along one trajectory, which "
             "more steps do not improve), while training that converges can take larger rates (docs/GUIDE.md, Over "
             "the number of training steps)")
    if ctx.stepped > 1:
        warn(f"the program calls one function that takes a gradient {ctx.stepped} times outside any loop (a jitted "
             f"training step in a Python loop): AutoP reads those steps as written, with no steady state, and each "
             f"step's update as the gradient's terms, so noise added in a step reads as data to the next step's "
             f"change. Write the training loop with jax.lax.scan (docs/GUIDE.md, Writing the program)")
    return prog


def _violations(prog, total):
    """The requirements that total misses, [(name, deficit)], worst first, led by what TOLD names where the
    evaluation has an outcome: 'diverged' (a carry that grows, no reading), 'refused' (an instruction the calculus
    refuses at these exponents) or 'unsettled' (carries that cycle, or training whose exponents never stop changing).
    Judged at training's steady state: its steps repeat until the exponents stop changing. Where no reading holds, the
    decays' requirements still follow, since a decay's r T is its rate's exponent and its loop's length alone."""
    th = prog.offsets(total)
    ctx = prog.run(th, steady=True)
    viol = [(t.label, round(v, 3)) for v, t in search.shortfalls(ctx, th)]
    if ctx.outcome is not None:
        head = (TOLD[ctx.outcome], ctx.error or "training reaches no steady state")
        decays = [v for v in viol if v[0].startswith(("term:decay:", "scale:decay:"))]
        return [head] + sorted(decays, key=lambda v: v[1])
    return sorted(viol, key=lambda v: v[1])


def _report(prog, total, viol):
    """The violations as a user reads them, and where the program wrote them (Result.sources). Each requirement once, at
    its worst: one requirement is read at several places (a softmax's max and its exponential, a normalization's square
    and its division), and the copies of one line of the program (the loss inside the training step and once more at
    the end, max#2 and max#41) are one, named by its worst copy. Sources: where the program wrote each instruction that
    the reported violations name by its output (tanh#3, and eigh#4/span for one block of an eigendecomposition's), and
    under each violation's label the instructions where it fails. Leading: under a short term's label, the term that
    leads its instruction's input where it falls shortest (Ctx.leading). An evaluation's outcome (diverged, refused or
    unsettled, with its reason in place of a deficit) leads as _violations gives it."""
    head = [v for v in viol if isinstance(v[1], str)]
    viol = [v for v in viol if not isinstance(v[1], str)]
    ctx = prog.run(prog.offsets(total), steady=True)
    copies = {}                                   # one requirement at one line, whatever its degrees (Ctx.requirement)
    for lab, d in viol:
        copies.setdefault(ctx.requirement(lab), []).append((lab, d))
    worst = {k: min(cs, key=lambda v: (v[1], v[0])) for k, cs in copies.items()}   # (as search.missing)
    keys = sorted(worst, key=lambda k: (_rank(worst[k][0]), worst[k][1], worst[k][0]))
    reported = head + [worst[k] for k in keys]
    leading = {lab: lead for lab, _ in reported if (lead := ctx.leading(lab))}
    named = {m for lab in [lab for lab, _ in reported] + list(leading.values()) for m in re.findall(LABEL, lab)}
    sources = {m: ctx.where[m] for m in sorted(named) if ctx.where.get(m)}
    for k in keys:                     # where the requirement and its copies fall short, the worst first (Ctx.failing)
        failing = dict.fromkeys(w for c, _ in sorted(copies[k], key=lambda v: v[1]) for w in ctx.failing(c))
        if failing:
            sources[worst[k][0]] = ", ".join(failing)
    return reported, sources, leading


def _found(reported, shown=4):
    """What a point misses as the result lists it (_report's violations): its outcome where it has one (diverged,
    refused or unsettled, with the reason), and the number of requirements it misses with the first shown of them."""
    head = next((f"is {name} ({d})" for name, d in reported if isinstance(d, str)), None)
    reqs = [f"{_shown(name)} by {d:+.3g}" for name, d in reported if not isinstance(d, str)]
    miss = reqs and f"misses {len(reqs)} requirement{'s' * (len(reqs) != 1)}" + (
        f": {', '.join(reqs[:shown])}{', ...' if len(reqs) > shown else ''}" if shown else "")
    return ", and ".join(x for x in (head, miss) if x)


def _conflict(prog, total):
    """Where no exponents meet every requirement: requirements that no move of the exponents near total meets together,
    as a sentence ("" where a move would), among those the principle's order holds (the network at initialization's
    terms fall short by design, as µP's output at initialization does, so an answer that misses only them gets none).
    Near total each piece of a requirement is affine in the exponents, c + v.d, >= 0 where it holds, and where no move d
    keeps every piece, a nonnegative combination of pieces has no slope and a negative value (Farkas): the linear
    program's vertex names a few, two where both pull one combination of exponents opposite ways (a coupling flow's
    scale, which must reach its tanh's and decay over the depth, or one learning rate shared by layers that want
    different ones). The pieces hold near total only (a decay's memory min(L, 1/r) changes piece across its kink), so
    the claim is local, and the search's ends far from an answer can make it where an answer exists."""
    th = prog.offsets(total)
    H = list(prog.hypers)
    ctx = prog.run(th, steady=True)
    pieces = [(req.label, li) for req in ctx.requirements if learned(req.label) for li in req.pieces]
    if not pieces:
        return ""
    A = [[li.v.get(k, 0.0) for _, li in pieces] for k in H] + [[1.0] * len(pieces)]
    r = linprog([li.val(th) for _, li in pieces], A_eq=A, b_eq=[0.0] * len(H) + [1.0], bounds=(0, None), method="highs")
    if r.status != 0 or r.fun > -1e-6:
        return ""
    used = [pieces[i] for i in np.flatnonzero(r.x > 1e-9)]
    first = {}
    for name, li in used:
        first.setdefault(name, li)
    # each where the program wrote the instruction whose piece the certificate holds (a label read at several, some
    # of which hold)
    names = []
    for name, li in first.items():
        places = [w for w, reqs in ctx.at.get(name, {}).items()
                  if any(abs(q.val(th) - li.val(th)) < 1e-9 and q.v == li.v for req in reqs for q in req.pieces)]
        names.append(f"{_shown(name)} (at {places[0]})" if places else _shown(name))
    # the directions the pieces move with, past float noise (a gradient of 2^-31 beside one of 1/3)
    moved = [v for v in ({k: c for k, c in li.v.items() if abs(c) > 1e-6} for _, li in used) if v]
    if not moved:
        return f"no hyperparameter moves {names[0]}, and a multiplier where it is computed would"
    elif len(names) == 1:
        return (f"{names[0]} cannot hold at any nearby exponents, its bounds asking opposite moves of "
                f"{Lin(0.0, moved[0])}, and a multiplier where it is computed would let it")
    elif len(names) == 2:
        return (f"{names[0]} and {names[1]} ask opposite moves of {Lin(0.0, moved[0])}, so no nearby exponents meet "
                f"both, and a hyperparameter that moves one of them alone would (a multiplier where one is computed, "
                f"or a shared one split)")
    else:
        return (f"{', '.join(names[:-1])} and {names[-1]} cannot all hold at any nearby exponents, and a "
                f"hyperparameter that moves one of them alone would let them")


def _rank(label):
    """Where a missed requirement is listed, smaller first: a decay's (its rate times its loop's length, a requirement
    on hyperparameters alone) and an input above its instruction's scale (an excess), since a miss of either moves what
    is computed after it, then a short term, and last a short term of the network at initialization alone, which the
    principle's order lets give way first. A short epsilon or clipping threshold is a short term: what it is compared
    with may be what grew."""
    parts = label.split(":", 2)
    if len(parts) == 3 and parts[1] == "decay":
        return 0
    return 1 if parts[0] == "scale" else 2 if learned(label) else 3


def check(program_at, base, symbol, exponents, scaled=None):
    """Whether the exponents {hyperparameter: exponent of the size} meet every requirement of the
    principle at the steady state of training, and which requirements they miss. A hyperparameter left
    out keeps the exponent it has in the program as written (Check.as_written lists them), which is measured from the
    initial values at the two traced sizes and is noisy for a small parameter drawn after others whose size changes:
    pass every exponent that matters. Requirement names: 'term:<instruction>:<origin>' is a term
    of a nonlinear instruction's input (its factors: 'init:W', 'dW:W' for the learned change, an
    earlier instruction's output 'tanh#3', 'const' for a hyperparameter added on its own), and the
    deficit is the exponent by which it falls short of the input, whose leading term Check.leading names (printed
    beside it, "next to dW:W2,tanh#0"); 'scale:<instruction>' is the
    input of a transcendental off its own scale; 'term:decay:<exponent>' and 'scale:decay:<exponent>' are a
    decay's rate times the length of its loop, or a deviation from one times the count it is raised to ((1 - r) ** S),
    whose exponent, written in the exponents passed here (-0.5 + init:w), falls below or rises above 0."""
    prog = _program(program_at, base, symbol, scaled)
    unknown = [k for k in exponents if k not in prog.hypers]
    if unknown:
        raise ValueError(f"not hyperparameters of the program: {unknown} (they are: {prog.hypers})")
    total = {k: exponents.get(k, prog.written[k]) for k in prog.hypers}
    viol = _violations(prog, total)
    reported, sources, leading = _report(prog, total, viol)
    return Check(meets=not viol, violations=reported, sources=sources, leading=leading,
                 as_written={k: prog.written[k] for k in prog.hypers if k not in exponents}, symbol=symbol or "")


# ---------------------------------------------------------------- the shortfall order (where nothing meets)

# the principle's order on what a point misses, compared as a tuple, smaller first: the terms above a
# transcendental's scale, the short terms other than the network at initialization, and the total shortfall
Order = namedtuple("Order", "excess later total")


def shortfall(v):
    """The principle's order on the requirements a point misses, v = [(name, deficit)] as _violations gives
    them, smaller first: terms above a transcendental's scale, short terms other than the network at
    initialization (program.initial_only, FORMULATION.md Q14), the total shortfall."""
    # a term above a transcendental's scale (an excess, the network diverging there) outweighs any number
    # of short ones: shrinking the exponents always removes it
    if v and isinstance(v[0][1], str):
        return Order(math.inf, 0, 0.0)
    over = {lab for lab, _ in v if lab.startswith("scale:")}
    # a term is its product, wherever it is read: one short at a softmax's max and at its exp, or at a
    # normalization's square and its division, is one term, at its worst shortfall
    short = {}
    for lab, d in v:
        if lab not in over:
            key = term_origins(lab) or lab
            short[key] = min(short.get(key, 0.0), d)
    # the network at initialization gives way first: the fewest terms other than it fall short, and every short
    # term by the least
    later = sum(1 for k in short if not initial_only(k))
    return Order(len(over), later, -sum(short.values()))


def _shortfall_search(prog, res, phase, log, cut=False):
    """Where no exponents keep every term at its instruction's scale, the network at initialization gives way first:
    no term exceeds its scale, the fewest other terms fall short, and every short term by the least. The search
    already weighs the terms of the network at initialization alone below every other requirement (search.solve,
    program.learned), so where its point has a term above its scale, it is searched again with every term free to
    fall short (a weight below every requirement and above the gauge), kept where the order improves. cut: a Ctrl-C
    came during the first search, which warned of it where it ended the search (res["cut"]) and is warned of here
    where it came as the last start ended, and a later one skips the route not yet run, with a warning."""
    best = res["exponents"]
    viol = _violations(prog, best)
    if not viol or cut:
        if viol and not res["cut"]:
            warn("autop() was interrupted as the search's last start ended: its answer stands, and the "
                 "principle's order and the diagnosis of the conflict that follow it are skipped")
        return res                                # (an interrupt keeps where the search stands)
    # what the point misses, as the result will list it, so that a program can be fixed before the principle's order
    # has run
    conflict = "" if isinstance(viol[0][1], str) else _conflict(prog, best)
    phase(f"no exponents meet every requirement (the best point found {_found(_report(prog, best, viol)[0])})"
          + (f": {conflict}. The" if conflict else ": the") +
          " principle's order decides, the network at initialization giving way first")
    if not shortfall(viol).excess:
        return res                                # the search's point stands
    try:
        if MODE.stop:
            raise search.Stop
        phase("searching again from where the search stands, with no term above its instruction's scale")
        cand = search.solve(prog, hard=lambda label: False, starts=[best], log=log)["exponents"]
    except search.Stop:                           # a Ctrl-C before it or before its first start ended
        warn(f"a Ctrl-C cut the principle's order short before its search ended a start: the answer is the best point "
             f"found before it, which {_found(_report(prog, best, viol)[0], 0)}")
        return res
    now = _violations(prog, cand)
    a, b = shortfall(now), shortfall(viol)
    said = [lambda o, v: {"diverged": "a divergence", "refused": "a refusal",
                          "unsettled": "a loop that does not settle"}[v[0][0]]
            if o.excess == math.inf else "no term above its scale" if o.excess == 0 else
            "1 term above its scale" if o.excess == 1 else f"{o.excess} terms above their scale",
            lambda o, v: f"{o.later or 'no'} short term{'s' * (o.later > 1)} other than the network at initialization",
            lambda o, v: f"a shortfall of {o.total:.3g} in all"]
    # the first of the order's three counts on which the two points differ decides, and a tie keeps where the search
    # stands
    k = next((i for i in range(3) if a[i] != b[i]), None)
    phase(f"not kept: the point it found ties the one it searched from ({', '.join(f(a, now) for f in said)})"
          if k is None else f"{'kept' if a < b else 'not kept'}: the point it found has {said[k](a, now)}, where the "
          f"one it searched from has {said[k](b, viol)}")
    return {**res, "exponents": cand, "ties": None} if a < b else res


# ---------------------------------------------------------------- the gauge and the answer set

def _gauge_project(prog, total, basis):
    """The answer moved along the program's exact symmetries until each parameter's first-use output
    reads Theta(1), in order of first use from the input: the search weighs the gauge lightly, and on
    the flat direction a symmetry leaves it can stop short of it. Kept only where it still meets."""
    if not basis.size:
        return total
    H = list(prog.hypers)
    idx = {k: i for i, k in enumerate(H)}
    x = np.array([total[k] for k in H], dtype=float)
    user = np.array([prog.written[k] for k in H], dtype=float)
    ctx = prog.run(prog.offsets(total))
    B = basis
    for li in ctx.gauge.values():
        gb = li.grad(idx) @ B
        if not gb.size or float(np.max(np.abs(gb))) < 1e-9:
            continue
        val = li.val(dict(zip(H, x - user)))
        x = x - B @ (val * gb / float(gb @ gb))
        B = B @ np.linalg.svd(gb[None, :])[2][1:].T       # the directions that keep this reading
    # an exact symmetry that no first-use output sees (weight normalization's scale of V, LoRA's alpha against B's
    # step) keeps the initializations and the hyperparameters the network reads where the program puts them (every
    # multiplier at one), the optimizer's own (its steps, its epsilons) following along it: the gauge decides only
    # what moves a first-use output
    ii = [idx[k] for k in H if k.startswith("init:") or k in ctx.forward]
    Bi = B[ii, :]
    if Bi.size and float(np.max(np.abs(Bi))) > 1e-9:
        t, *_ = np.linalg.lstsq(Bi, user[ii] - x[ii], rcond=None)
        x = x + B @ t
    moved = {k: float(np.round(x[idx[k]], 9)) + 0.0 for k in H}
    if max(abs(moved[k] - total[k]) for k in H) < 1e-9:
        return total
    # kept where no more terms fall short than at the search's answer (moves along exact symmetries keep
    # every term; the check guards the projection's linear model)
    before, after = _violations(prog, total), _violations(prog, moved)
    short = lambda v: (len(v), -sum(d for _, d in v)) if not v or not isinstance(v[0][1], str) else (math.inf, 0.0)
    return moved if short(after) <= short(before) else total


# the instructions that compare, whose requirements the gauge walk leaves to the exact check on a second try
COMPARED = set(COMPARE) | {"max", "min", "clamp", "select_n"}
CUTS = 4         # the moves the gauge walk tries for one reading, each keeping the pieces the earlier ones broke


def _gauge_walk(prog, total):
    """An answer that meets every requirement moved along directions that a comparison breaks only where every
    requirement still holds (global-norm clipping breaks the layers' rescalings, its threshold following the
    gradient's norm along them), toward each parameter's first-use output at Theta(1), in order of first use: the
    search weighs a late parameter's gauge too lightly to move it there, and _gauge_project moves along exact
    symmetries alone. A reading that no such move zeroes (a readout's under muP) stays where it is."""
    if _violations(prog, total):
        return total
    idx = {k: i for i, k in enumerate(prog.hypers)}
    x, done = dict(total), []
    for p in list(prog.run(prog.offsets(x)).gauge):
        ctx = prog.run(prog.offsets(x))
        li = ctx.gauge.get(p)
        if li is not None and abs(li.val(ctx.th)) > 1e-6:
            x = _walk_one(prog, ctx, x, li, [ctx.gauge[q] for q in done if ctx.gauge.get(q) is not None], idx)
        done.append(p)
    return x


def _walk_one(prog, ctx, x, li, kept, idx):
    """The least move |d|_1 from x that zeroes the reading li and keeps the readings kept, where every requirement
    still holds: each requirement's pieces that hold with equality at x are kept to first order (then without the
    comparisons', whose first-order model at one layer misses a global norm's others), and a move that breaks a piece
    of the traced steps is tried again with that piece kept (a cut: a move of the initializations alone switches
    which term is a query's largest, and the rates must move with them). x where no move up to CUTS tries meets
    every requirement at the steady state."""
    H, th = list(idx), ctx.th
    tight = [(l.grad(idx), t.label.split(":")[1] in COMPARED) for t in ctx.requirements
             for l in t.pieces if abs(l.val(th)) < 1e-6]
    eq = np.array([li.grad(idx)] + [q.grad(idx) for q in kept])
    beq = np.array([-li.val(th)] + [0.0] * len(kept))
    for keep in (lambda c: True, lambda c: not c):
        A = [g for g, c in tight if keep(c)]
        b = [0.0] * len(A)
        for _ in range(CUTS):
            # d = u - v with u, v >= 0, A d >= b
            Am = np.array(A) if A else np.zeros((0, len(H)))
            r = linprog(np.ones(2 * len(H)), A_ub=np.hstack([-Am, Am]), b_ub=-np.array(b),
                        A_eq=np.hstack([eq, -eq]), b_eq=beq, bounds=[(0, search.BOUND)] * (2 * len(H)), method="highs")
            if r.status != 0:
                break
            d = r.x[:len(H)] - r.x[len(H):]
            moved = {k: float(np.round(x[k] + d[idx[k]], 9)) + 0.0 for k in H}
            mth = prog.offsets(moved)
            cut = [l for t in prog.run(mth).requirements for l in t.pieces if l.val(mth) < -1e-6]
            if not cut:
                if not _violations(prog, moved):
                    return moved
                break                             # the traced steps hold where the steady state does not: no cut
            A += [l.grad(idx) for l in cut]
            b += [-l.val(th) for l in cut]
    return x


GRID, FAR = 24, 8


def _extend(prog, a, b, opens):
    """The farthest point past b on the line from a through b up to which the line meets every requirement: a search
    can end inside an interval of non-uniqueness, and the line through two of its answers reaches the interval's
    end. The steps put the exponent that moves most on the grid of 1/GRID, so an end on that grid is reached exactly:
    steps that double, up to FAR units of that exponent, then bisection between the last that met and the first that
    did not. Where the farthest step still meets, the interval runs on and the direction joins opens. After a Ctrl-C
    (MODE.stop) no point is evaluated, and the line ends at the last that met."""
    d = {k: b[k] - a[k] for k in a}
    kmax = max(d, key=lambda k: abs(d[k]))
    sgn = 1 if d[kmax] > 0 else -1
    k0 = int((np.floor if sgn > 0 else np.ceil)(b[kmax] * GRID + sgn * 1e-6))

    def at(i):
        x = (k0 + sgn * i) / GRID                 # on the grid exactly (an integer over the grid's count)
        t = (x - b[kmax]) / d[kmax]
        p = {k: b[k] + t * d[k] for k in a}
        p[kmax] = x
        return p
    lo, hi = 0, 1
    while _followed(prog, at(hi)):
        if hi == FAR * GRID:
            opens.append(d)
            return [at(hi)]
        lo, hi = hi, min(2 * hi, FAR * GRID)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if _followed(prog, at(mid)) else (lo, mid)
    return [at(lo)] if lo else []


def _followed(prog, total):
    """Whether a point the ranges follow meets every requirement, unless a Ctrl-C (MODE.stop) has ended them: after
    one no point is evaluated, so each line ends at the last point that met and the ranges keep the points followed."""
    return not MODE.stop and not _violations(prog, total)


def _free_directions(prog, total, basis):
    """The directions in which the exponents can leave the answer without breaking a requirement to
    first order, other than the exact symmetries (basis) and any direction that moves a parameter's
    first-use output (the gauge decides those): the extreme rays of the cone that the tight requirements
    leave, found by one linear program per exponent and sign. A direction is only a candidate: _extend
    runs the program along it."""
    H = list(prog.hypers)
    idx = {k: i for i, k in enumerate(H)}
    th = prog.offsets(total)
    ctx = prog.run(th)
    rows = [l.grad(idx) for t in ctx.requirements for l in t.pieces if abs(l.val(th)) < 1e-6]
    A = np.array(rows) if rows else np.zeros((0, len(H)))
    # a direction along which a parameter's first-use output moves is the gauge's to fix (an exact
    # symmetry, or one that a comparison breaks only where every requirement still holds, as a
    # clipping threshold that follows the gradient's norm): free directions keep every gauge reading and stand
    # orthogonal to every exact symmetry. A direction that keeps the readings only together with a symmetry's move
    # is left out: orthogonality to the unseen symmetries alone let the linear programs choose corners that lean on
    # the seen ones and do not extend, and opened an unseen symmetry as ranges where rounding made it look seen
    fix = [li.grad(idx) for li in ctx.gauge.values()] + list(basis.T)
    eq = {"A_eq": np.array(fix), "b_eq": np.zeros(len(fix))} if fix else {}
    out = {}
    for i in range(len(H)):
        for sgn in (1.0, -1.0):
            c = np.zeros(len(H))
            c[i] = -sgn
            r = linprog(c, A_ub=-A, b_ub=np.zeros(len(A)), bounds=[(-1, 1)] * len(H), method="highs", **eq)
            if r.status == 0 and -r.fun > 1e-6:
                out.setdefault(tuple(np.round(r.x, 3)), {k: float(r.x[idx[k]]) for k in H})
    return list(out.values())


def autop(program_at, base, symbol, scaled=None, log=None):
    """Solve the principle for program_at at the steady state of training. base: the sizes of the first
    trace; symbol: the size that grows (by a factor of 2 in the second trace), or scaled: the sizes of the
    second trace (the batch symbol b = 1/B moves the batch size and the number of steps together).
    log: a callable given a line for each phase and each search step as they happen (log=print).
    The steps: trace the program (_program), search for exponents that meet every requirement, where none
    do let the network at initialization give way first (_shortfall_search), find the exact symmetries and
    put each answer on the gauge (_answers), and collect the range of the answers (_answer_set)."""
    t0 = time.time()

    def phase(what):
        if log is not None:
            log(f"[{time.time() - t0:7.1f} s] {what}")
    with warned() as said:
        phase("tracing the program at two sizes and reading it as written (an inner loop of fixed length is read "
              "step by step, which can take minutes)")
        prog = _program(program_at, base, symbol, scaled)
        phase(f"traced at two sizes: {len(prog.hypers)} hyperparameters")
        shared = prog.run({k: 0.0 for k in prog.hypers}).shared
        if shared:
            phase("shared by the learned changes or decays of several parameters: " + "; ".join(
                f"{h} ({', '.join(ps[:4])}{', ...' if len(ps) > 4 else ''})" for h, ps in shared.items()) +
                ". Where they want different exponents no exponents meet every requirement, and the search runs a "
                "second time, several times slower (docs/GUIDE.md, Writing the program)")
        with search.interrupts():
            try:
                res = _solved(prog, phase, log)
            except search.Stop:
                raise KeyboardInterrupt("autop() was interrupted before its search's first start ended") from None
    res.warnings, res.symbol = said, symbol or ""
    return res


def _solved(prog, phase, log):
    """autop's phases from the search on. A first Ctrl-C (search.interrupts) ends the search with the best end found and
    skips the principle's order's search after it, and the ranges keep the points followed."""
    res = search.solve(prog, log=log)
    cut = MODE.stop      # a Ctrl-C during the first search, whose best point may then lie anywhere
    phase("searched")
    res = _shortfall_search(prog, res, phase, log, cut)
    edge = [k for k, t in prog.offsets(res["exponents"]).items() if abs(t) > search.BOUND - 1e-6]
    if edge:
        warn(f"the search stopped at its bound, {search.BOUND:g} from the program as written, on {', '.join(edge[:4])}"
             f"{', ...' if len(edge) > 4 else ''}: an answer there is where the search ran out of room, which no "
             f"requirement may pin, so write the program nearer the answer you expect and check() it")
    basis = exact_symmetries(prog)
    phase(f"{basis.shape[1]} exact symmetries")
    H = list(prog.hypers)
    # a hyperparameter that is an exact symmetry on its own changes nothing (the learning rate and
    # epsilon of a parameter whose gradient is stopped, HuggingFace BART's final logits bias): like an
    # input no instruction reads, it gets no exponent
    noeffect = [k for k, x in zip(H, (basis ** 2).sum(1)) if x > 1 - 1e-9]
    best, answers = _answers(prog, res, basis)
    phase(f"{len(answers)} answer{'s' if len(answers) != 1 else ''} put on the gauge")
    for i, a in enumerate(answers):
        phase(f"answer {i + 1}: " + ", ".join(f"{k} {e:+.3g}" for k, e in a.items() if k not in noeffect))
    intervals = _answer_set(prog, best, answers, basis, phase)
    phase("ranges of the answers found")
    viol = _violations(prog, best)
    # (best whole: the inputs that change nothing leave it below)
    reported, sources, leading = _report(prog, best, viol)
    initial = viol and all(not isinstance(d, str) and not learned(lab) for lab, d in viol)
    phase("meets every requirement" if not viol else f"meets no exponents: the best point found {_found(reported, 0)}"
          + (", each a term of the network at initialization alone, which gives way first by design (as µP's output at "
             "initialization does): training meets every requirement" if initial else ""))
    if viol and not isinstance(viol[0][1], str):
        # a shared learning rate, epsilon or decay that enters a requirement the answer misses: the compromise it can
        # only take
        th = prog.offsets(best)
        ctx = prog.run(th, steady=True)
        missed = {k for _, t in search.shortfalls(ctx, th) for li in t.pieces for k in li.v}
        for h, ps in ctx.shared.items():
            if h in missed:
                warn(f"{h} scales the learned changes or decays of {len(ps)} parameters ({', '.join(ps[:4])}"
                     f"{', ...' if len(ps) > 4 else ''}) and enters a requirement that no exponents meet: a "
                     f"hyperparameter shared by parameters that want different exponents can only take a "
                     f"compromise, so give each its own (docs/GUIDE.md, Writing the program)")
        if not cut and (conflict := _conflict(prog, best)):
            warn(f"no exponents meet every requirement: {conflict}")
    if viol and prog.refusals:
        warn(f"the calculus refuses the program at {len(prog.refusals)} kind{'s' * (len(prog.refusals) > 1)} of point "
             f"the search tried and walked around, so the answer's miss may come from what it refuses there: "
             f"{next(iter(prog.refusals))}")
    keep = [i for i, k in enumerate(H) if k not in noeffect]
    u, sv, _ = np.linalg.svd(basis[keep], full_matrices=False)
    sym = describe(u[:, sv > 1e-6], [H[i] for i in keep])
    for d in [best, intervals] + answers:
        for k in noeffect:
            d.pop(k, None)
    return Result(exponents=best, intervals=intervals, symmetries=sym, answers=answers,
                  unused=list(prog.unused) + noeffect, meets=not viol, violations=reported,
                  written={k: prog.written[k] for k in best}, sources=sources, leading=leading)


def _answers(prog, res, basis):
    """The search's answer and its distinct answers (two that differ only along an exact symmetry are one), each
    meeting every requirement at the steady state where some do (the search's ties are judged at its traced steps,
    and one can tie there without settling where the verdict looks), and the answer alone where none does, all on
    the gauge exactly."""
    H = list(prog.hypers)

    def apart(a, b):
        d = np.array([b[k] - a[k] for k in H])
        d = d - basis @ (basis.T @ d)
        return float(np.max(np.abs(d))) > 1e-6

    answers = []
    for a in res["ties"] or [res["exponents"]]:
        if all(apart(a, b) for b in answers):
            answers.append(a)
    met = [a for a in answers if not _violations(prog, a)]
    best = res["exponents"]
    if met and all(apart(best, a) for a in met):
        best = met[0]                         # the search's best tie does not settle; one that does
    answers = met or [best]
    on = lambda a: _gauge_walk(prog, _gauge_project(prog, a, basis))
    best, kept = on(best), []
    for a in map(on, answers):
        if all(apart(a, b) for b in kept):
            kept.append(a)                    # answers that the walk brought to one point are one
    return best, kept


def _answer_set(prog, best, answers, basis, log):
    """Each hyperparameter's range over the answer set: every answer, the segments between two answers whose interior
    points meet every requirement and their extensions past either answer, and, from the answer, every direction the
    requirements leave free to first order (other than the exact symmetries and the gauge's directions), as far along
    it as every requirement holds. An end that no extension reached runs on (an infinite end). log: given a line
    before the segments and the free directions are followed, and one as each segment and direction ends, since each
    can take a dozen evaluations. An interrupt (Ctrl-C) keeps the points followed so far."""
    pts, opens = [dict(a) for a in answers], []
    hint = "(a Ctrl-C ends the ranges at the points followed so far)"
    if len(answers) > 1:
        log(f"{len(answers)} answers: the segments between them followed to where a requirement breaks {hint}")
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            a, b = answers[i], answers[j]
            mids = [{k: a[k] + t * (b[k] - a[k]) for k in a} for t in (0.25, 0.5, 0.75)]
            n, held = len(opens), all(_followed(prog, m) for m in mids)
            if held:
                pts += mids
                pts += _extend(prog, a, b, opens) + _extend(prog, b, a, opens)
            log(f"answers {i + 1} and {j + 1} ({_moves({k: b[k] - a[k] for k in a})}): " + (
                "cut by the interrupt" if MODE.stop else "a point between them breaks a requirement" if not held else
                "the line through them holds between them and " + ("ends past both", "runs on past one",
                                                                   "runs on past both")[len(opens) - n]))
    if _followed(prog, best):
        free = _free_directions(prog, best, basis)
        if free:
            log(f"{len(free)} direction{'s' * (len(free) != 1)} leave the answer free to first order: each followed to "
                f"where a requirement breaks, at most {FAR} units of the exponent it moves most {hint}")
        for i, d in enumerate(free):
            n, far = len(opens), _extend(prog, {k: best[k] - d[k] for k in best}, best, opens)
            k = max(d, key=lambda k: abs(d[k]))
            log(f"direction {i + 1} of {len(free)} ({_moves(d)}): " + ("runs on" if len(opens) > n else
                f"holds to {(far[0][k] - best[k]) / d[k] if far else 0.0:.3g} times it") +
                (", cut by the interrupt" if MODE.stop else ""))
            pts += far
    if MODE.stop:
        warn("the ranges were interrupted: each spans only the points followed before the interrupt, so an end may lie "
             "farther than it shows")
    intervals = {k: (float(min(p[k] for p in pts)), float(max(p[k] for p in pts))) for k in prog.hypers}
    for d in opens:
        for k, v in d.items():
            if abs(v) > 1e-9:
                lo, hi = intervals[k]
                intervals[k] = (lo, np.inf) if v > 0 else (-np.inf, hi)
    return intervals

