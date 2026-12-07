"""Fused projections: a weight whose output the program cuts into blocks along an axis that grows (Q, K
and V computed by one matrix and split, K and V narrower under grouped-query attention, each head's q, k
and v side by side as GPT-NeoX stores them, a gated unit's gate and value in one matrix) is one weight per
block. The rows of an initial matrix are independent, so the blocks of W x are independent vectors, but a
slice keeps nothing that tells the calculus so: it reads a slice as the vector it was cut from, which made
q . k of a fused projection coherent (n instead of n^1/2) and paired the gradient of q with v.

The program is traced again with each such leaf given as its blocks, and every value that carries the cut
axis held as its blocks (Blk), each block computed from its own leaf. The blocks are joined only where the
program contracts or reduces that axis (a sum over the blocks) and, as a last resort, where an instruction
has no block rule: a value joined there reads as it did uncut, and a weight joined there (sorted along the
cut axis) is refused, its blocks being two initial matrices to the calculus. The blocks of a leaf keep its one
hyperparameter (trace.init_key), so the program and its hyperparameters are the user's: only the calculus sees
blocks. Every rule is an identity of the program's values, so the re-traced program computes what the original
does.

An axis cut into blocks is laid out as (outer, inner): `outer` groups (1 for contiguous blocks, the number
of heads for an interleaved layout), each holding every block's entries in turn, block b's `sizes[b]` of
them. Block b's array holds its entries of every group, so its length along the axis is outer * sizes[b]."""
import functools
from collections import namedtuple

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax
from jax.extend import source_info_util

from .prims import COMPARE, HOMOGENEOUS, LOGIC, SAME, TRANSCENDENTAL
from .trace import CALLS, SEP, bind as _bind, call_jaxpr, evaluate, is_lit, sub_jaxprs

ELEMENTWISE = TRANSCENDENTAL | set(HOMOGENEOUS) | set(COMPARE) | set(LOGIC) | {
    "add", "sub", "mul", "div", "rem", "pow", "max", "min", "neg", "asin", "acos", "acosh", "atanh", "atan2",
    "lgamma", "digamma", "integer_pow", "convert_element_type", "select_n", "add_any", "is_finite", "floor", "ceil",
    "round", "clamp", "copy", "copy_p", "nextafter", "reduce_precision", "real", "imag", "conj"}
# instructions that drop axes (reductions, and a squeeze of axes of length one), with how two blocks' results combine
# where the cut axis is dropped (None: they do not, an argmax's positions)
REDUCE = {"reduce_sum": lax.add, "reduce_max": lax.max, "reduce_min": lax.min, "reduce_prod": lax.mul,
          "reduce_and": lax.bitwise_and, "reduce_or": lax.bitwise_or, "argmax": None, "argmin": None, "squeeze": None}


class Blk:
    """A value whose axis ax is cut into blocks (module docstring): blocks[b] is block b's array."""
    __slots__ = ("blocks", "ax", "outer")

    def __init__(self, blocks, ax, outer=1):
        self.blocks, self.ax, self.outer = list(blocks), ax, int(outer)

    @property
    def sizes(self):
        return tuple(int(np.shape(b)[self.ax]) // self.outer for b in self.blocks)


class _NoRule(Exception):
    pass


def _cut(x, ax, sizes, outer=1):
    """A plain array's blocks along ax, laid out as (outer, inner)."""
    if outer == 1:
        return list(jnp.split(x, list(np.cumsum(sizes)[:-1]), axis=ax))
    sh = list(np.shape(x))
    inner = sh[ax] // outer
    y = jnp.reshape(x, sh[:ax] + [outer, inner] + sh[ax + 1:])
    parts = jnp.split(y, list(np.cumsum(sizes)[:-1]), axis=ax + 1)
    return [jnp.reshape(p, sh[:ax] + [outer * s] + sh[ax + 1:]) for p, s in zip(parts, sizes)]


def _whole(x):
    """x joined from its blocks where it is cut, the one array they cut (where an instruction has no block rule, a
    dot_general contracting a cut operand on its right, a scan's stacked inputs, the program's outputs)."""
    if not isinstance(x, Blk):
        return x
    if x.outer == 1:
        return lax.concatenate(x.blocks, x.ax)
    sh = list(np.shape(x.blocks[0]))
    parts = [jnp.reshape(b, sh[:x.ax] + [x.outer, s] + sh[x.ax + 1:]) for b, s in zip(x.blocks, x.sizes)]
    y = lax.concatenate(parts, x.ax + 1)
    return jnp.reshape(y, sh[:x.ax] + [x.outer * sum(x.sizes)] + sh[x.ax + 1:])


def _bounds(sizes):
    return [0] + [int(c) for c in np.cumsum(sizes)]


def _flat(vals):
    """vals as one list of arrays, each Blk's blocks in its place, and each value's layout: None, or (block lengths,
    axis, outer), as r_scan keeps a carry's."""
    return ([b for v in vals for b in (v.blocks if isinstance(v, Blk) else [v])],
            [(v.sizes, v.ax, v.outer) if isinstance(v, Blk) else None for v in vals])


def _unflat(xs, st):
    it = iter(xs)
    return [next(it) if s is None else Blk([next(it) for _ in s[0]], s[1], s[2]) for s in st]


# instructions whose output is an exact zero where their first operand is one (a quotient, a layout, a sum over entries)
ZERO_KEEPS = {"div", "neg", "convert_element_type", "copy", "copy_p", "reduce_precision", "sharding_constraint",
              "broadcast_in_dim", "reshape", "transpose", "squeeze", "expand_dims", "slice", "dynamic_slice", "gather",
              "rev", "reduce_sum", "cumsum"}


class Runner:
    """Evaluates a jaxpr on values some of which are Blk. sigs: the block lengths of the cut axes (their
    inner part), which tell a concatenation of such pieces (the gradient flowing back into a split) to
    stay blocks."""

    def __init__(self, sigs):
        self.sigs = set(sigs)
        # the exact zeros this run made (the zero blocks of a padded gradient: rows no output reads) and the values that
        # instructions make zero from them, by identity, each kept so that no other array takes its id
        self.zeros = {}

    def zero(self, shape, dtype):
        z = jnp.zeros(shape, dtype)
        self.zeros[id(z)] = z
        return z

    def bind(self, eqn, args, **over):
        """The instruction on these operands (_bind), but where an exact zero among them makes its output zero (a
        product with it, a quotient or a layout of it, a sum of zeros) that zero, the other operands unread, and a
        sum with one zero the other summand: a value that meets only the zero gradient of rows no output reads (the
        statistics of a LayerNorm's unread rows) is then no part of the program, which trace.trace_pair prunes."""
        z = [id(a) in self.zeros for a in args]
        if not any(z):
            return _bind(eqn, args, **over)
        name = eqn.primitive.name
        if (name in ("mul", "dot_general") or (name in ZERO_KEEPS and z[0]) or (name == "select_n" and all(z[1:]))
                or (name in ("add", "add_any", "sub", "concatenate") and all(z))
                or (name == "pad" and z[0] and np.ndim(args[1]) == 0 and not isinstance(args[1], jax.core.Tracer)
                    and float(args[1]) == 0.0)):
            outs = jax.eval_shape(lambda *a: tuple(_bind(eqn, list(a), **over)), *args)
            return [self.zero(o.shape, o.dtype) for o in outs]
        if name in ("add", "add_any") and len(args) == 2 and sum(z) == 1:
            other = args[z.index(False)]
            o, = jax.eval_shape(lambda *a: tuple(_bind(eqn, list(a), **over)), *args)
            if tuple(np.shape(other)) == tuple(o.shape) and jnp.result_type(other) == o.dtype:
                return [other]
        return _bind(eqn, args, **over)

    def run(self, jaxpr, consts, args):
        return evaluate(jaxpr, consts, args, lambda eqn, vals: _folded(eqn, vals) or self.step(eqn, vals))

    # ------------------------------------------------------------------ one instruction
    def step(self, eqn, ins):
        name = eqn.primitive.name
        if not any(isinstance(x, Blk) for x in ins):
            # pieces with a cut axis's block lengths concatenated (the gradient flowing back into a split): blocks
            if name == "concatenate" and tuple(int(np.shape(x)[eqn.params["dimension"]]) for x in ins) in self.sigs:
                return [Blk(list(ins), eqn.params["dimension"])]
            return [self.pad(eqn, ins)] if name == "pad" else self.bind(eqn, ins)
        # a call that only runs its jaxpr (jax.checkpoint's remat, a custom derivative's primal) is run on the blocks,
        # and a sharding constraint passes them on (a jit has its own rule, r_pjit)
        rule = (self.elementwise if name in ELEMENTWISE else self.reduce if name in REDUCE
                else (lambda eqn, ins: self.run(*call_jaxpr(eqn), ins)) if name in CALLS - {"pjit", "jit"}
                else (lambda eqn, ins: [ins[0]]) if name == "sharding_constraint"
                else getattr(self, "r_" + name, None))
        try:
            if rule is not None:
                return rule(eqn, ins)
        except _NoRule:
            pass
        return self.step(eqn, [_whole(x) for x in ins])

    # ------------------------------------------------------------------ rules
    def elementwise(self, eqn, ins):
        b0 = next(x for x in ins if isinstance(x, Blk))
        ax, key = b0.ax, (b0.sizes, b0.outer)
        args = []
        for x in ins:
            if isinstance(x, Blk):
                if x.ax != ax or (x.sizes, x.outer) != key:
                    raise _NoRule
                args.append(x.blocks)
            elif np.ndim(x) == 0 or np.shape(x)[ax] == 1:
                args.append([x] * len(b0.blocks))  # a scalar, or a value broadcast along the cut axis: every block's
            else:
                args.append(_cut(x, ax, b0.sizes, b0.outer))
        per = [self.bind(eqn, list(bs)) for bs in zip(*args)]
        return [Blk(outs, ax, b0.outer) for outs in zip(*per)]

    def reduce(self, eqn, ins):
        x, = ins
        axes = tuple(eqn.params.get("axes", eqn.params.get("dimensions")))
        if x.ax in axes and REDUCE[eqn.primitive.name] is None:
            raise _NoRule
        per = [self.bind(eqn, [blk])[0] for blk in x.blocks]
        if x.ax in axes:
            with source_info_util.user_context(eqn.source_info.traceback):     # the blocks joined where the program
                return [functools.reduce(REDUCE[eqn.primitive.name], per)]       # wrote the reduction
        return [Blk(per, x.ax - sum(1 for a in axes if a < x.ax), x.outer)]

    def _cum(self, eqn, ins):
        x, = ins
        if eqn.params["axis"] == x.ax:
            raise _NoRule
        return [Blk([self.bind(eqn, [b])[0] for b in x.blocks], x.ax, x.outer)]

    r_cumsum = r_cumprod = r_cummax = r_cummin = r_cumlogsumexp = _cum

    def resized(self, eqn, x, args, param, pos, size):
        """The instruction on each block of x (beside the operands args), entry pos of its parameter param (a shape, a
        slice's limits or sizes) set to size(s), s the block's length along the cut axis (its inner part)."""
        p = list(eqn.params[param])
        return [self.bind(eqn, [b] + args, **{param: tuple(p[:pos] + [size(s)] + p[pos + 1:])})[0]
                for b, s in zip(x.blocks, x.sizes)]

    def r_broadcast_in_dim(self, eqn, ins):
        x = ins[0]
        if any(isinstance(d, Blk) for d in ins[1:]):
            raise _NoRule
        oax = tuple(eqn.params["broadcast_dimensions"])[x.ax]
        return [Blk(self.resized(eqn, x, list(ins[1:]), "shape", oax, lambda s: x.outer * s), oax, x.outer)]

    def r_transpose(self, eqn, ins):
        x, = ins
        perm = tuple(eqn.params["permutation"])
        return [Blk([self.bind(eqn, [b])[0] for b in x.blocks], perm.index(x.ax), x.outer)]

    def r_rev(self, eqn, ins):
        x, = ins
        dims = tuple(eqn.params["dimensions"])
        if x.ax in dims and x.outer != 1:
            raise _NoRule
        per = [self.bind(eqn, [b])[0] for b in x.blocks]
        return [Blk(per[::-1] if x.ax in dims else per, x.ax, x.outer)]

    def r_reshape(self, eqn, ins):
        x = ins[0]
        if len(ins) > 1 or eqn.params.get("dimensions") is not None:
            raise _NoRule
        sizes, outer, a = x.sizes, x.outer, x.ax
        M = sum(sizes)
        old = list(np.shape(x.blocks[0]))
        old[a] = outer * M
        new = list(eqn.params["new_sizes"])
        before = int(np.prod(old[:a]))
        per = lambda axis, size_of: self.resized(eqn, x, [], "new_sizes", axis, size_of)
        # the output axes the cut axis becomes, a group whose product is its length (_group)
        group = list(range(*g)) if (g := _group(old, a, new)) else []
        if group:
            last = group[-1]
            pre = int(np.prod([new[j] for j in group[:-1]]))
            if len(group) == 1:                        # the cut axis kept whole
                return [Blk(per(last, lambda s: outer * s), last, outer)]
            if pre == outer and new[last] == M:        # (outer, inner): the blocks along the inner axis
                return [Blk(per(last, lambda s: s), last, 1)]
            # (outer, K, rest): the blocks are the K positions of an axis of their own
            for k, jk in enumerate(group):
                if (int(np.prod([new[j] for j in group[:k]])) == outer and new[jk] == len(x.blocks)
                        and len(set(sizes)) == 1 and int(np.prod([new[j] for j in group[k + 1:]])) == sizes[0]):
                    return [Blk(per(jk, lambda s: 1), jk, 1)]
        # the cut axis merged with the axes around it into one output axis j: the old axes lo..hi - 1 it is made of
        acc, j = 1, None
        for jj, s in enumerate(new):
            if acc <= before < acc * s:
                j = jj
                break
            acc *= s
        g = _group(new, j, old) if j is not None else None
        if g and g[0] <= a < g[1]:
            pre = int(np.prod(old[g[0]:a]))
            post = int(np.prod(old[a + 1:g[1]]))
            if post == 1:                              # the cut axis the fastest: (pre * outer, inner)
                return [Blk(per(j, lambda s: pre * outer * s), j, pre * outer)]
            if set(sizes) == {1} and outer == 1:       # single positions with an inner part after them
                return [Blk(per(j, lambda s: pre * post), j, pre)]
        raise _NoRule

    def r_slice(self, eqn, ins):
        x, = ins
        st, li = list(eqn.params["start_indices"]), list(eqn.params["limit_indices"])
        if any(s != 1 for s in eqn.params.get("strides") or ()):
            raise _NoRule
        a = x.ax
        if st[a] == 0 and li[a] == x.outer * sum(x.sizes):
            return [Blk(self.resized(eqn, x, [], "limit_indices", a, lambda s: x.outer * s), a, x.outer)]
        return [self.blocks_between(x, st, li)]

    @staticmethod
    def blocks_between(x, st, li):
        """The blocks of x that a slice from st to li covers along the cut axis (each one whole there), sliced along the
        others; a slice that cuts through a block has no rule."""
        a, bd = x.ax, _bounds(x.sizes)
        if x.outer != 1 or st[a] not in bd or li[a] not in bd or li[a] <= st[a]:
            raise _NoRule
        lo, hi = bd.index(st[a]), bd.index(li[a])
        per = []
        for b in x.blocks[lo:hi]:
            st2, li2 = list(st), list(li)
            st2[a], li2[a] = 0, int(np.shape(b)[a])
            per.append(lax.slice(b, tuple(st2), tuple(li2)))
        return per[0] if len(per) == 1 else Blk(per, a)

    def r_split(self, eqn, ins):
        x, = ins
        axis, sizes = eqn.params["axis"], [int(s) for s in eqn.params["sizes"]]
        if axis != x.ax or x.outer != 1:
            raise _NoRule
        bd = _bounds(x.sizes)
        outs, pos = [], 0
        for s in sizes:
            if pos not in bd or pos + s not in bd:
                raise _NoRule
            lo, hi = bd.index(pos), bd.index(pos + s)
            outs.append(x.blocks[lo] if hi - lo == 1 else Blk(x.blocks[lo:hi], x.ax))
            pos += s
        return outs

    def pad(self, eqn, ins):
        """The transpose of a slice of whole blocks: zeros around a piece, kept as blocks."""
        x, val = ins
        cfg = [tuple(c) for c in eqn.params["padding_config"]]
        moved = [i for i, c in enumerate(cfg) if c != (0, 0, 0)]
        if len(moved) == 1 and cfg[moved[0]][2] == 0 and min(cfg[moved[0]][:2]) >= 0 and np.ndim(val) == 0 and \
                not isinstance(val, jax.core.Tracer) and float(val) == 0.0:      # zeros known when it is traced
            d = moved[0]
            lo, hi, _ = cfg[d]
            m = int(np.shape(x)[d])
            for sig in self.sigs:
                bd = _bounds(sig)
                if bd[-1] == lo + m + hi and lo in bd and lo + m in bd:
                    i, j = bd.index(lo), bd.index(lo + m)
                    pieces = _cut(x, d, sig[i:j]) if j - i > 1 else [x]
                    sh = list(np.shape(x))
                    blocks = [pieces[k - i] if i <= k < j else self.zero(sh[:d] + [s] + sh[d + 1:], x.dtype)
                              for k, s in enumerate(sig)]
                    return Blk(blocks, d)
        return self.bind(eqn, ins)[0]

    def r_pad(self, eqn, ins):
        x, val = ins
        if isinstance(val, Blk) or tuple(eqn.params["padding_config"][x.ax]) != (0, 0, 0):
            raise _NoRule
        return [Blk([self.bind(eqn, [b, val])[0] for b in x.blocks], x.ax, x.outer)]

    def r_dynamic_slice(self, eqn, ins):
        x, idx, ss = ins[0], list(ins[1:]), list(eqn.params["slice_sizes"])
        if ss[x.ax] == x.outer * sum(x.sizes) or any(isinstance(i, (Blk, jax.core.Tracer)) for i in idx):
            raise _NoRule
        # a part of the cut axis at starts known when the program is traced (X[-1], whose start JAX computes from
        # literals, folded in run): the blocks it covers, as a static slice's
        shape = [x.outer * sum(x.sizes) if k == x.ax else d for k, d in enumerate(np.shape(x.blocks[0]))]
        return [self.blocks_between(x, *_clamped(idx, shape, ss))]

    def r_dot_general(self, eqn, ins):
        (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
        lc, rc, lb, rb = list(lc), list(rc), list(lb), list(rb)
        lhs, rhs = ins
        if isinstance(lhs, Blk):
            x, other, xc, oc, xb, ob, left = lhs, rhs, lc, rc, lb, rb, True
        else:
            x, other, xc, oc, xb, ob, left = rhs, lhs, rc, lc, rb, lb, False
        a = x.ax
        # block by block, each times the other operand's part along the axis the product pairs with the cut one (pa:
        # contracted or a batch axis; its own block where it is cut alike there), or all of it along a free axis
        pa = oc[xc.index(a)] if a in xc else ob[xb.index(a)] if a in xb else None
        if not (isinstance(other, Blk) and (other.ax, other.sizes, other.outer) == (pa, x.sizes, x.outer)):
            other = _whole(other)              # (both cut otherwise, a product of two blocked matrices: one joined)
        parts = other.blocks if isinstance(other, Blk) else [other] * len(x.blocks) if pa is None else _cut(
            other, pa, x.sizes, x.outer)
        per = [self.bind(eqn, [p_x, p] if left else [p, p_x])[0] for p_x, p in zip(x.blocks, parts)]
        if a in xc:                            # the blocks' parts summed, their exact zeros left out
            per = [p for p in per if id(p) not in self.zeros] or per[:1]
            return [sum(per[1:], per[0])]
        return [Blk(per, _out_axis(eqn, 0 if left else 1, a), x.outer)]

    def r_pjit(self, eqn, ins):
        """A jitted function on blocks, run as a jitted function of the blocks."""
        cj = eqn.params["jaxpr"]
        fl, st = _flat(ins)
        box = {}

        def f(*xs):
            outs = self.run(cj.jaxpr, list(cj.consts), _unflat(list(xs), st))
            fo, box["st"] = _flat(outs)
            return fo

        f.__name__ = str(eqn.params.get("name", "f"))
        # the function it runs is the program's, or a library's whose instructions are where the program calls it: JAX
        # is told its source (older JAX reads __fun_sourceinfo__, newer JAX __fun_debug_info__, whose names of the
        # function's arguments are not those of f's)
        info = getattr(cj.jaxpr, "debug_info", None)
        f.__fun_sourceinfo__ = getattr(info, "func_src_info", None)
        if info is not None:
            f.__fun_debug_info__ = info._replace(arg_names=None)
        with source_info_util.user_context(eqn.source_info.traceback):     # where the program wrote the call
            return _unflat(list(jax.jit(f)(*fl)), box["st"])

    r_jit = r_pjit                       # pjit's name in newer JAX

    def r_scan(self, eqn, ins):
        P = eqn.params
        nc, ncar, cj = P["num_consts"], P["num_carry"], P["jaxpr"]
        consts, init, xs = list(ins[:nc]), list(ins[nc:nc + ncar]), list(ins[nc + ncar:])
        xs = [_whole(x) if isinstance(x, Blk) and x.ax == 0 else x for x in xs]
        xst = [(x.sizes, x.ax - 1, x.outer) if isinstance(x, Blk) else None for x in xs]
        cst = _flat(init)[1]                     # each carry's layout: None, or (block lengths, axis, outer)

        def as_blk(v, s):
            if s is None:
                return v
            if isinstance(v, Blk):
                if (v.sizes, v.ax, v.outer) == s:
                    return v
                v = _whole(v)
            return Blk(_cut(v, s[1], s[0], s[2]), s[1], s[2])

        def body(cst, box):
            def g(cf, xf):
                outs = self.run(cj.jaxpr, list(cj.consts), consts + _unflat(cf, cst) + _unflat(xf, xst))
                oc = list(outs[:ncar])
                for i in range(ncar):
                    if cst[i] is None and isinstance(oc[i], Blk):
                        box.setdefault("grow", {})[i] = (oc[i].sizes, oc[i].ax, oc[i].outer)
                        oc[i] = _whole(oc[i])
                    else:
                        oc[i] = as_blk(oc[i], cst[i])
                fy, box["y"] = _flat(outs[ncar:])
                return _flat(oc)[0], fy
            return g

        xf, _ = _flat(xs)
        x0 = [jax.ShapeDtypeStruct(np.shape(v)[1:], v.dtype) for v in xf]
        for _ in range(4):
            # the carries' layouts tried until none grows into blocks, the last trial's carries what the loop starts
            # with
            box = {}
            cf, _ = _flat([as_blk(c, s) for c, s in zip(init, cst)])
            jax.eval_shape(body(cst, box), [jax.ShapeDtypeStruct(np.shape(v), v.dtype) for v in cf], x0)
            if not box.get("grow"):
                break
            for i, s in box["grow"].items():
                cst[i] = s
        else:
            raise _NoRule
        with source_info_util.user_context(eqn.source_info.traceback):     # where the program wrote the loop
            cout, ys = lax.scan(body(cst, box), cf, xf, length=P["length"], reverse=P["reverse"], unroll=P["unroll"])
        ys_st = [(s[0], s[1] + 1, s[2]) if s is not None else None for s in box["y"]]
        return _unflat(list(cout), cst) + _unflat(list(ys), ys_st)


# ---------------------------------------------------------------------- finding the cuts

# a leaf to cut: its axis, laid out as (outer, the cut axis, inner), and the blocks' bounds along the cut axis at the
# base size and at the scaled one
Cut = namedtuple("Cut", "axis base scaled outer")
def _part(eb, es, vals):
    """(axis, bounds at base, at scaled) of the piece of one axis that a split, a slice or a dynamic slice takes, every
    other axis whole: pieces of an axis that grows that grow with it (a split's, or a slice's: a fused projection's
    blocks), or a part of an axis that does not grow, its bounds the base's at both sizes (a slice's, or a dynamic
    slice's at starts known when the program is traced, X[-1]; vals: the base instruction's operands where known then,
    literals and the index arithmetic _folded reads, else None). None otherwise."""
    name = eb.primitive.name
    if name not in ("split", "slice", "dynamic_slice") or is_lit(eb.invars[0]):
        return None
    shb, shs = eb.invars[0].aval.shape, es.invars[0].aval.shape
    if name == "split":
        sb, ss = [int(s) for s in eb.params["sizes"]], [int(s) for s in es.params["sizes"]]
        tb, ts = sum(sb), sum(ss)
        if len(sb) >= 2 and tb != ts and all(x * ts == y * tb and x > 0 for x, y in zip(sb, ss)):
            return eb.params["axis"], _bounds(sb), _bounds(ss)
        return None
    if name == "slice":
        if any(s != 1 for s in eb.params.get("strides") or ()):
            return None
        (stb, lib), (sts, lis) = [(e.params["start_indices"], e.params["limit_indices"]) for e in (eb, es)]
    else:
        if any(x is None for x in vals[1:]):
            return None
        (stb, lib), (sts, lis) = [_clamped(vals[1:], sh, e.params["slice_sizes"]) for sh, e in ((shb, eb), (shs, es))]
    part = [i for i, (x, y) in enumerate(zip(shb, shs)) if (stb[i], lib[i], sts[i], lis[i]) != (0, x, 0, y)]
    if len(part) != 1:
        return None
    i, x, y = part[0], shb[part[0]], shs[part[0]]
    if x == y:
        return i, sorted({0, stb[i], lib[i], x}), sorted({0, stb[i], lib[i], x})
    if name == "slice" and stb[i] * y == sts[i] * x and lib[i] * y == lis[i] * x and lib[i] > stb[i]:
        return i, sorted({0, stb[i], lib[i], x}), sorted({0, sts[i], lis[i], y})
    return None


def _clamped(starts, shape, sizes):
    """A dynamic slice's starts, clamped as lax's are, and its limits."""
    st = [int(min(max(int(np.asarray(x)), 0), d - z)) for x, d, z in zip(starts, shape, sizes)]
    return st, [a + z for a, z in zip(st, sizes)]


def _folded(eqn, vals):
    """A scalar integer instruction of values known when the program is traced (the normalization JAX writes for a
    negative index, select_n(lt(-1, 0), -1, add(-1, n))), evaluated then, else None."""
    if eqn.primitive.name not in INDEX_ARITH or any(v.aval.shape != () or not (
            np.issubdtype(v.aval.dtype, np.integer) or v.aval.dtype == np.bool_) for v in eqn.outvars) or any(
            isinstance(a, (Blk, jax.core.Tracer)) for a in vals):
        return None
    with jax.ensure_compile_time_eval():
        return _bind(eqn, vals)


# scalar integer arithmetic, as an index computed from literals is written
INDEX_ARITH = (*COMPARE, "add", "sub", "mul", "neg", "rem", "max", "min", "select_n", "convert_element_type")


def _origins(eqn, ins):
    """Which leaf axes reach each axis of each output, and how: ins[i] is {(leaf, leaf axis, axis, outer,
    inner)}, the leaf axis laid out as (outer, this axis, inner): the axis holds it whole (1, 1), or one factor of
    a reshape that split it (the heads outside, a block's entries inside)."""
    name, P = eqn.primitive.name, eqn.params
    nout = len(eqn.outvars)
    if name in SAME and len(ins) == nout:
        return [set(i) for i in ins]              # each operand passes through as its own output
    if name in ELEMENTWISE or name in ("cumsum", "cumprod", "cummax", "cummin", "cumlogsumexp", "rev"):
        return [set().union(*ins)] * nout          # (a cumulative op or a reversal: its operand's axes)
    if name in REDUCE:
        axes = tuple(P.get("axes", P.get("dimensions")))
        return [{(l, la, a - sum(1 for r in axes if r < a), o, i) for l, la, a, o, i in ins[0] if a not in axes}]
    shape = list(eqn.invars[0].aval.shape) if eqn.invars and hasattr(eqn.invars[0], "aval") else []
    if name in ("split", "concatenate", "slice", "pad", "dynamic_slice"):
        # a piece of an axis, or an axis made of pieces (one whose length the instruction changes), is no leaf's axis:
        # its origins stop there
        return [{t for t in set().union(*ins) if v.aval.shape[t[2]] == shape[t[2]]} for v in eqn.outvars]
    if name == "broadcast_in_dim":
        bd = tuple(P["broadcast_dimensions"])
        return [{(l, la, bd[a], o, i) for l, la, a, o, i in ins[0]}]
    if name == "transpose":
        perm = tuple(P["permutation"])
        return [{(l, la, perm.index(a), o, i) for l, la, a, o, i in ins[0]}]
    if name == "reshape":
        new = list(P["new_sizes"])
        out = set()
        for l, la, a, o, i in ins[0]:
            j, k = _group(shape, a, new) or (0, 0)      # the axis kept whole, or split into factors
            for jj in range(j, k):
                if new[jj] > 1:           # (an axis of size 1 holds none of it: Flax's (1, 1, n) scale)
                    out.add((l, la, jj, o * int(np.prod(new[j:jj])), i * int(np.prod(new[jj + 1:k]))))
        return [out]
    if name == "dot_general":
        return [{(l, la, ax, o, i) for side in (0, 1) for l, la, a, o, i in ins[side]
                 if (ax := _out_axis(eqn, side, a)) is not None}]
    return [set()] * nout


def _group(shape, a, new):
    """(j, k): the axes j..k - 1 of a reshape to new that axis a of shape becomes, starting where it starts and of sizes
    whose product is its length (the axis kept whole, or split into factors), else None."""
    before, acc = int(np.prod(shape[:a])), 1
    for j, s in enumerate(new):
        if acc == before:
            prod, k = 1, j
            while k < len(new) and prod < shape[a]:
                prod *= new[k]
                k += 1
            return (j, k) if prod == shape[a] else None
        if acc > before:
            return None
        acc *= s
    return None


def _out_axis(eqn, side, a):
    """The output axis of a dot_general that axis a of operand side (0, 1) becomes: the batch axes first, then the left
    operand's free axes, then the right's; None for a contracted axis."""
    (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
    c, b = (lc, lb) if side == 0 else (rc, rb)
    if a in b:
        return list(b).index(a)
    free = [i for i in range(len(eqn.invars[side].aval.shape)) if i not in c and i not in b]
    if a not in free:
        return None
    return len(lb) + (0 if side == 0 else len(eqn.invars[0].aval.shape) - len(lc) - len(lb)) + free.index(a)


def find_cuts(cjb, cjs, pb, ps):
    """The parameter leaves to cut: for each split (or slice) of an axis that grows into pieces that grow
    with it, the leaves whose axes reach that axis whole or as its inner part (through layout ops,
    elementwise ops, products and calls), cut there at the pieces' bounds (the union over every such
    split). pb, ps: (name, array) leaves at the two sizes. Returns {leaf: Cut}."""
    found = {}

    def walk(jb, js, ins):
        env, known = dict(zip(jb.invars, ins)), {}
        get = lambda v: set() if is_lit(v) else env.get(v, set())
        for eb, es in zip(jb.eqns, js.eqns):
            ins_e = [get(v) for v in eb.invars]
            vals = [v.val if is_lit(v) else known.get(v) for v in eb.invars]
            if not any(x is None for x in vals):
                known.update(zip(eb.outvars, _folded(eb, vals) or ()))
            part = _part(eb, es, vals)
            for l, la, a, o, i in (ins_e[0] if eb.invars else ()):
                nb, ns = np.shape(pb[l][1])[la], np.shape(ps[l][1])[la]
                if nb % o or ns % o or part is None or part[0] != a:
                    continue
                # the leaf's blocks: the pieces of an axis that grows times the inner factor, for a leaf axis that
                # grows, or the K positions of one that does not, read position by position: a leaf axis (stacked layers
                # indexed one by one, a DenseGeneral kernel's (n, 3, n) Q, K and V), whose positions are independent
                # draws, or a factor between the heads and a block's entries (BLOOM's (heads, 3, head dim)): each
                # position a block
                _, bb, bs = part
                fixed = bb == bs
                if nb == ns and not (fixed and (o, i) == (1, 1)):
                    continue
                per = lambda n, k: n // (o * k) if n % (o * k) == 0 else 0
                ib, is_ = per(nb, bb[-1]), per(ns, bs[-1])
                if not ib or not is_ or (fixed and nb != ns and ib == is_):
                    continue                      # (each position's block of a leaf axis that grows must grow with it)
                lb_, ls_ = [b * ib for b in bb], [b * is_ for b in bs]
                prev = found.get(pb[l][0])
                if prev is None or (prev.axis, prev.outer) == (la, o):
                    ob, os_ = (prev.base, prev.scaled) if prev else ([], [])
                    found[pb[l][0]] = Cut(la, sorted(set(ob) | set(lb_)), sorted(set(os_) | set(ls_)), o)
            subs = list(zip(sub_jaxprs(eb), sub_jaxprs(es)))
            nm = eb.primitive.name
            if nm == "scan" and subs:
                (_, jbb, _), (_, jss, _) = subs[0]
                nc, ncar = eb.params["num_consts"], eb.params["num_carry"]
                xs = [{(l, la, a - 1, o, i) for l, la, a, o, i in t if a > 0} for t in ins_e[nc + ncar:]]
                carry = ins_e[nc:nc + ncar]
                for _ in range(3):
                    outs = walk(jbb, jss, ins_e[:nc] + carry + xs)
                    new = [c | t for c, t in zip(carry, outs[:ncar])]
                    if new == carry:
                        break
                    carry = new
                outs = carry + [{(l, la, a + 1, o, i) for l, la, a, o, i in t} for t in outs[ncar:]]
            elif subs and nm in CALLS and len(subs[0][0][1].invars) == len(eb.invars):
                # a call: its jaxpr takes the instruction's inputs (a scatter's combining function, a
                # loop's condition, a sort's comparator are not calls)
                (_, jbb, _), (_, jss, _) = subs[0]
                outs = walk(jbb, jss, ins_e)
            else:
                outs = _origins(eb, ins_e)
            env.update(zip(eb.outvars, outs))
        return [get(v) for v in jb.outvars]

    # a leaf's axis of size one is no axis to cut (a (1, n) token broadcast over the batch would carry it there)
    ins = [{(i, a, a, 1, 1) for a, d in enumerate(v.aval.shape) if d > 1} if i < len(pb) else set()
           for i, v in enumerate(cjb.jaxpr.invars)]
    walk(cjb.jaxpr, cjs.jaxpr, ins)
    # a cut must give the same number of blocks at both sizes, each growing with the axis
    return {k: c for k, c in found.items() if len(c.base) == len(c.scaled) and len(c.base) > 2}


def rewrite(cj, args, leaves, cuts, scaled):
    """The program traced by cj, taking (params, data, hp) with each cut leaf given as its blocks (a flat
    dict of parameters, the blocks named <leaf>#blk<b>), and its new arguments, cut at the scaled trace's bounds
    where scaled, else at the base trace's."""
    params, data, hp = args
    p2, lay = {}, {}
    for name, x in leaves:
        if name in cuts:
            c = cuts[name]
            la, bd, outer = c.axis, c.scaled if scaled else c.base, c.outer
            sizes = tuple(int(y - x_) for x_, y in zip(bd[:-1], bd[1:]))
            lay[name] = (la, sizes, outer)
            for b, piece in enumerate(_cut(np.asarray(x), la, sizes, outer)):
                p2[f"{name}{SEP}{b}"] = np.asarray(piece)
        else:
            p2[name] = x
    sigs = {s for _, s, _ in lay.values()}
    sigs |= {(1,) * len(s) for s in sigs if len(set(s)) == 1}
    runner = Runner(sigs)

    def fn2(p2, data, hp):
        ins = []
        for name, _ in leaves:
            if name in cuts:
                la, sizes, outer = lay[name]
                ins.append(Blk([p2[f"{name}{SEP}{b}"] for b in range(len(sizes))], la, outer))
            else:
                ins.append(p2[name])
        ins += jax.tree_util.tree_leaves((data, hp))
        outs = [_whole(o) for o in runner.run(cj.jaxpr, list(cj.consts), ins)]
        return outs[0] if len(outs) == 1 else tuple(outs)

    return fn2, (p2, data, hp)
