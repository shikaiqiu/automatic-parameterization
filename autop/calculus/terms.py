"""Terms and sites (MATH.md §5): a product multiplies its operands' terms, a sum collects them, and a
nonlinear instruction records the terms of its input as a site and makes its output one fresh term."""

import os
import re
from collections import namedtuple

from jax.extend import source_info_util

from ..trace import is_float, snap
from ..prims import DECIDED, EXPONENTIAL, LAYOUT, LINEAR, OWN_SCALE, PRODUCT, SUM
from .records import (
    SPECTRAL, MODE, GENERIC, NEG, D, R, REST, _alias, _bare, _carried, _dv_add, _dv_merge, _dv_scale, _dvkey, _factor,
    _gk, _lead, _off, _origin, _parts, _pnorm, either, is_label, joined, shifted)


# instructions whose output is in each entry one of its operands' (records.either), whose parts never cancel
ALTERNATIVES = {"select_n", "concatenate", "pad", "dynamic_update_slice", "scatter", "split"}

# a site: the call path to the instruction, the instruction, which of its inputs, and the block of a fused weight
SiteKey = namedtuple("SiteKey", "path eqn input part")


class Terms:
    """Interp's terms rules (a mixin of calculus.interp.Interp)."""

    def _compounding(self, eqn, ins):
        """The instructions Interp reads as a compounding, a fresh term with no site whose d t is a decay's requirement:
        a cumulative product near one along a growing axis, a power of a value near one by a deterministic count (a
        traced count, the step count per slot in a loop of growing length, or a literal that grows), and integer_pow by
        an exponent that grows."""
        name = eqn.primitive.name
        if ins[0].one is None:
            return False
        if name == "cumprod":
            return self.summed(eqn) > 1e-9
        if name == "pow":
            t = ins[1]
            return t.kind in ("sca", "vec") and not t.dep and not t.terms and (
                self.literal_exponent(eqn, ins) is None or float(t.s) > 1e-9)
        return name == "integer_pow" and self._growth(eqn, ins) > 1e-9

    def degrees(self, eqn, ins, outs):
        """Each output's terms from its inputs' (MATH.md §5): a product's terms multiply, a sum's add
        up, a linear op acts on each term, and a nonlinear instruction is a site, whose output is one
        fresh term. Each term is a record the calculus evaluates, so a contraction sizes each term by
        its own structure."""
        if not any(r.terms for r in ins):
            name = eqn.primitive.name
            if name in OWN_SCALE and ins and ins[0].kind in ("vec", "sca") and float(ins[0].top()) > NEG / 2:
                # a transcendental of a value that no hyperparameter reaches (positions at a fixed
                # RoPE scale) still receives it at its own scale, or the program cannot meet it
                self.site(eqn, 0, ins[0], name)
            return
        if any(r.kind in SPECTRAL for r in list(ins) + list(outs)):
            return                                # spectral records carry terms in their parts
        # an output that is an input (a product with exactly one, a reshape) is the same value: its terms stay the
        # ones it has, so that a parameter's part is one record wherever the parameter is read
        same = [(o, o.terms) for o in outs if any(o is r for r in ins)]
        if len(same) == len(outs):
            return
        if not self.nonlinear(eqn, ins, outs):
            self._degrees(eqn, ins, outs)
        for o, t in same:
            o.terms = t

    # ------------------------------------------------------------------ sites (MATH.md §5)
    def nonlinear(self, eqn, ins, outs):
        """Record the instruction's sites, and return whether its outputs are fresh terms (True) or take their terms
        from the linear rules (False, Terms._degrees). An instruction with no scale of its own (homogeneous, or the
        logarithm) is read by what its inputs are made of (_alone):
          coefficients  its sites compare its input's terms as any site does, and its output is a coefficient with
                        the directions of the coefficients it is made of (schedule-free's running maximum of the
                        learning rate and its power, a warmup's min(1, t / W), and as a fresh term schedule-free's
                        averaging weight lr^2 / sum lr^2, compounded with the average it weighs at every step)
          parameters    no site: it is part of a reparametrized parameter (a weight's norm, a gain times a direction,
                        a log of a norm), whose initial value and learned changes are its terms where it meets the
                        data or an activation
        A scale of its own is 1 wherever it is (exp(A_log)'s input still meets it), and a cumulative product near one
        is a compounding, one fresh term whose decay is a requirement of its own (Interp.decays), even of
        coefficients (1 - r over the positions)."""
        name = eqn.primitive.name
        own = name in OWN_SCALE or (name == "pow" and self.literal_exponent(eqn, ins) is None)
        alone = None if own or self._compounding(eqn, ins) else self._alone(eqn, ins)
        if alone == "coefficients":
            self._nonlinear(eqn, ins, outs, relabel=False)
            return False
        if alone == "parameters":
            if self._nonlinear(eqn, ins, outs, record=False):
                self.reparam.update(o.uid for o in outs)
            return False
        return self._nonlinear(eqn, ins, outs)

    def _alone(self, eqn, ins):
        """What every float input of an instruction is made of, where that decides how it is read: "coefficients"
        (hyperparameters, literals and step counts, with no Gaussian source), "parameters" (the parameters alone, with
        coefficients beside them, one input at least made of parameters), else None (the data, an activation, a
        mix)."""
        fl = [ins[i] for i, v in enumerate(eqn.invars) if is_float(v)]
        if not fl or any(r.uid in self.dset for r in fl):
            return None
        if all(not r.dep and r.uid not in self.ponly for r in fl):
            return "coefficients"
        if any(r.uid in self.ponly for r in fl) and all(
                r.uid in self.ponly or (not r.dep and not r.terms) for r in fl):
            return "parameters"
        return None

    def _nonlinear(self, eqn, ins, outs, record=True, relabel=True):
        """Whether an instruction is nonlinear, and where it is: record its input as a site and make each output one
        fresh term (the linear stretch that the input's terms came from ends here). Nonlinear: every instruction that
        is not linear in each input (a layout op, a sum, a product, a comparison), a division in its denominator when
        the denominator has several terms, and a value times a function of that value alone (x rsqrt(mean x^2), a
        normalization), which is a nonlinear function of the value. record=False only classifies (no site, no fresh
        term); relabel=False records the sites and leaves the outputs' terms to the linear rules."""
        site = self.site if record else (lambda *a: None)
        fresh = self.fresh if record and relabel else (lambda *a: None)
        drop = self.drop_inner if record else (lambda inner: None)
        name = eqn.primitive.name
        data = [i for i, v in enumerate(eqn.invars) if is_float(v)]
        if name in ("gt", "lt", "ge", "le"):
            self._comparison_site(eqn, ins, outs, data, site)
            return False                          # the output stays a test
        if not any(is_float(v) for v in eqn.outvars):
            return False
        u = (self._self_select(ins) if name == "select_n" else
             self._one_value_sum(ins, outs) if name in ("add", "sub", "add_any") else None)
        if u is not None:
            # u times a step of u (a leaky ReLU where(u >= 0, u, a u), a ReLU or |u| written with where), or a sum of
            # functions of u alone, one of them nonlinear ((z + |z|) / 2, 0.01 z + 0.99 relu(z)): one nonlinear
            # instruction of u, as max(u, 0) and relu(z) are, whose sites the comparison or the nonlinear summands hold
            fresh(eqn, outs, [u])
            return True
        if name in PRODUCT or name == "div":
            return len(data) == 2 and self._product_site(eqn, ins, outs, data, site, fresh, drop)
        if name in LINEAR or name in SUM:
            return False
        if self._compounding(eqn, ins):
            fresh(eqn, outs, [])
            return True                           # a compounding: its d t is a decay's requirement (Interp.decays)
        if name == "pow" and self.literal_exponent(eqn, ins) is not None:
            data = data[:1]                       # x ** y with a literal y: the exponent is not data
        if name in ("max", "min", "atan2") and len(data) == 2:
            # one input made of both operands: min(1, c / |g|) compares the clipping threshold with the
            # gradient's norm (a ReLU's max(x, 0) is x's terms alone, its 0 no term), a safeguard in
            # its limit; atan2(y, x), an angle, compares y with x
            self.joint_site(eqn, data[0], [ins[i] for i in data if not ins[i].safe], name, site)
        else:
            for i in data:
                if ins[i].terms:
                    site(eqn, i, ins[i], name)
        fresh(eqn, outs, [ins[i] for i in data])
        if name in EXPONENTIAL and outs and data:
            outs[0].one_site = (self.site_key(eqn, data[0]),)
        return True

    def _one_value_sum(self, ins, outs):
        """The value u where a sum is a piecewise polynomial of u alone (R.of) with u's own terms among its summands
        (u or a u) and a summand that is a nonlinear instruction's output, u being no running loop's carry (whose
        increments the loop reads summand by summand) and the sum none of the backward pass's (the gradient is one
        term already); None otherwise."""
        u = outs[0].of if outs else None
        if u is None or u.uid in self.carrying:
            return None
        labels = lambda r: {_dvkey(dv) for dv, _ in (r.terms or [])}
        if any(k.startswith("grad:") for r in ins for dv, _ in (r.terms or []) for k in dv):
            return None                           # the backward pass's sums: the gradient is one term already
        own = lambda r: r is u or (r.terms and labels(r) == labels(u))
        # a summand that a nonlinear instruction made of u (|u|, u ** 3), not u's own terms scaled (0.5 tanh(z) beside
        # tanh(z) keeps the tanh's term)
        made = lambda r: not own(r) and any(k in self.direct for dv, _ in (r.terms or []) for k in dv)
        return u if any(made(r) for r in ins) and any(own(r) for r in ins) else None

    def absorbed(self, eqn, ins):
        """The degree vector of a transcendental's output where a sum adds only constants of order one to it (1 +
        tanh(z / 2), 2 sigmoid(2 z) - 1, exp(z) - 1, with literal coefficients): c + phi(u) is a function of u at
        phi's own scale, one term, phi's, as a library function's own constant is (the logistic's 1/2 in its one
        term), else None. A hyperparameter, a value of the data or the parameters, a constant of another scale and a
        homogeneous output (1 + |u|, whose constant pins u's scale) stay terms of their own."""
        own = None
        for r, v in zip(ins, eqn.invars):
            if not is_float(v):
                return None
            if r.terms:
                if own is not None or len(r.terms) != 1:
                    return None
                (dv, _), = r.terms
                if [*dv.values()] != [1.0] or not is_label(k := next(iter(dv))) or k.split("#")[0] not in OWN_SCALE:
                    return None
                own = dict(dv)
            elif not r.safe and (r.dep or r.uid in self.dset or r.uid in self.ponly or r.kind == "mat" or
                                 abs(float(r.top())) > 1e-9 or (isinstance(r.s, D) and r.s.g)):
                return None
        return own

    def _self_select(self, ins):
        """The value u where a select is a function of u alone: its predicate compares u with a constant (an exact
        zero or a literal), and every case it can take is an exact zero or a function with coefficients of what u is
        one of (R.of: u, -u, 0.01 u, u / 100, u - 0.99 u, u * u, |u|: a leaky ReLU, a ReLU or |u| written with where,
        a squared ReLU). It is then u times a function of itself, its step, which is one instruction of u
        (FORMULATION.md, item 1). None otherwise: a mask, a counter's step, a gradient switched by u's step, a case
        with an origin of its own, or a constant that the cases add (where(u > 0, 1 + u, 1 - u) passes u's parts
        through, as 1 + |u| written with abs is a constant beside |u|)."""
        p = ins[0]
        if not (p.kind == "pred" and p.name is None and p.outer and len(p.outer) == 1):
            return None
        u, thr = p.outer[0]
        if not u.terms or thr is None or thr.terms:
            return None
        root = u.of or u
        cases = [b for b in ins[1:] if not b.safe and float(b.top()) > NEG / 2]
        return u if cases and all((b.of or b) is root for b in cases) else None

    def _comparison_site(self, eqn, ins, outs, data, site):
        """A comparison that decides a branch is a step in the difference of what it compares, a nonlinear instruction
        as a maximum is: one site for its live operands joined (optax's select(|g| < c, g, g c / |g|), a clip written
        without a min, and where(z > 0, z, 0), a ReLU written without a max), where an exact zero and a safeguard are
        no terms. One decided at a typical step, and a guard against an exact zero, are safeguards, with no site (nor
        one an earlier evaluation left)."""
        if outs and outs[0].name in DECIDED:
            # decided, or a guard against an exact zero (|a| + |b| > 0): a branch taken in its limit compares nothing
            for i in data:
                self.sites.pop(self.site_key(eqn, i), None)
        elif data:
            live = [ins[i] for i in data if not ins[i].safe and float(ins[i].top()) > NEG / 2]
            self.joint_site(eqn, data[0], live, eqn.primitive.name, site)

    def _product_site(self, eqn, ins, outs, data, site, fresh, drop):
        """Whether a product or a quotient of two values is nonlinear, recording its site where it is: a quotient in a
        denominator of several terms, and a value times or over a function of itself (x * x, a square; x rsqrt(mean
        x^2), a normalization; x * (f(x) * gain), Flax's normalization and its gain)."""
        name = eqn.primitive.name
        a, b = ins[data[0]], ins[data[1]]
        if name == "div":
            # nonlinear in a denominator of several terms, unless it is computed from the parameters
            # alone (a weight's norm in weight normalization's backward pass): its reciprocal is then
            # a parameter too, and the division a product with it
            several = len({_origin(dv, p) for dv, p in (b.terms or [])}) >= 2 and not (
                b.uid in self.ponly and b.uid not in self.dset)
            inner = self.function_of(b, a)          # a value over a function of itself
            if several:
                site(eqn, data[1], b, name)
            if inner is not None:
                drop(inner)
                site(eqn, data[0], a, name)
            if several or inner is not None:
                fresh(eqn, outs, [a, b])
            return several or inner is not None
        for x, g in ((a, b), (b, a)):
            inner = None if g is x else self.function_of(g, x)
            if g is x or inner is not None:            # x * x is a square
                drop(inner)
                site(eqn, data[0] if x is a else data[1], x, name)
                fresh(eqn, outs, [x])
                return True
        for x, g in ((a, b), (b, a)):
            got = self.gained(g, x)
            if got is not None:
                # x * (f(x) * gain), Flax's (x - mean) * (rsqrt(var + eps) * scale): the normalization of
                # x, then its gain, whose own terms (its initial value, its learned change) carry on
                gained, inner = got
                drop(inner)
                site(eqn, data[0] if x is a else data[1], x, name)
                fresh(eqn, outs, [x])
                for o in outs:
                    if o.terms:
                        (dv0, p0), = o.terms[:1]
                        # each term of the gain at its level below the gain's, a scale with its
                        # gradient (no float(): a float kept the level and lost the slope, so the walk's
                        # model saw no move in a gain's learning rate)
                        top = gained.top()
                        o.terms = [(_dv_add(dv0, dvg), shifted(p0, pg.top() - top))
                                 for dvg, pg in _parts(gained)]
                return True
        return False

    @staticmethod
    def joint_site(eqn, i, live, name, site):
        """One site for an input made of several operands (a comparison's two sides, a maximum's), at input i: the
        live operands joined, none where none has terms."""
        if any(r.terms for r in live):
            site(eqn, i, either(*live), name)

    def near_one(self, eqn, ins):
        """(1 + d) c with c the carry of a running scan over slots, where the product reaches c's new value
        (loops._feeding), is c + d c: the carry passes through and d c is its decay (a moment's (1 - r) m, a recurrent
        state's exp(g) h). Over the loop the factors compound to exp(sum of d), an exponential whose input is the sum
        of d over the slots, so its own scale is judged there (the decay's r L, or the terms d c adds to the carry)
        and not on one slot's g, whose site goes, as does that of an exponential of g the program takes elsewhere
        (Interp.step_decays). (1 + d)(c + y), the carry and what is added to it, is (1 + d) c + (1 + d) y, as autodiff
        writes a scan's cotangent carry where every step's output is read (f (c + dy) for h = f h + u), unless y
        reads the carry ((1 + d)(c + c / 2), which grows)."""
        for k in (0, 1):
            a, b = ins[k], ins[1 - k]
            # the carry the product decays: b itself, or one summand of it, a carry whose new value the product makes
            held = [t for t in (b.summands or [b])
                    if t.uid in self.carrying and id(eqn) in self.feeding[self.carrying[t.uid]]]
            if a.one is None or len(held) != 1:
                continue
            c, rest = held[0], [t for t in (b.summands or []) if t is not held[0]]
            at = self.carrying[c.uid]
            if any(self.reads_carry(t, at) for t in rest):
                return None                       # (1 + d)(c + c / 2) grows as 1.5^L: no decay to read
            ordered = lambda x, y: [x, y] if k == 0 else [y, x]
            y = rest[0] if len(rest) == 1 else joined(*rest) if rest else None
            pair = ordered(a.one, c)
            dc = self.apply(eqn, pair)
            self.operands[dc[0].uid] = (a.one, c)
            self.decay_terms.add(dc[0].uid)
            if MODE.terms:
                self.degrees(eqn, pair, dc)
            out = joined(c, dc[0])
            if MODE.terms and out is not c:
                out.ops = (c, dc[0])
            for key in a.one_site or ():
                site = self.sites.pop(key, None)
                if site is not None:
                    self.step_decays[key] = site[1]
            if y is not None:
                pair = ordered(a, y)
                fy = self.apply(eqn, pair)
                self.operands[fy[0].uid] = tuple(pair)
                if MODE.terms:
                    self.degrees(eqn, pair, fy)
                fc, out = out, joined(out, fy[0])
                if MODE.terms:
                    out.ops = (fc, fy[0])
            return [out]
        return None

    def reads_carry(self, t, at, depth=0):
        """Whether t reads the running carry at position at as a term of its own order: the carry, a product with it
        among its operands (f c, a (f c)) or a sum holding one, three instructions deep. A decay term d c is no such
        term (a decay taken twice in one step, a (a h + x)), nor is another carry (a (h + m)). A product a sum
        distributes over its summands keeps no operands, so a (a c + (a c) / 2) reads as a decay (MATH.md §10)."""
        if t.uid in self.decay_terms:
            return False
        return self.carrying.get(t.uid) == at or depth < 3 and any(
            self.reads_carry(f, at, depth + 1) for f in list(self.operands.get(t.uid, ())) + list(t.summands or ()))

    def cancel_ones(self, eqn, ins):
        """(1 + a) - (1 + b) is a - b, the ones cancelling exactly: optax's moment update (1 - b2) g^2 + b2 v
        with b2 = 1 - rate2 has the rate as its weight, of the rate's scale, where a difference read
        entrywise is of order one. None unless both operands are near one."""
        if any(r.one is None for r in ins):
            return None
        pair = [ins[0].one, ins[1].one]
        # small by the exponentials that made its operands near one
        out = [_alias(o, one_site=_sites(ins)) for o in self.apply(eqn, pair)]
        if MODE.terms:
            # exp(z) - 1 is expm1(z): the constant goes into the exponential's own term (Terms.absorbed, read off the
            # inputs), where d's terms would be z's, so that a select of z and exp(z) - 1 (an ELU) passed z's terms
            # through unstepped
            self.degrees(eqn, ins if self.absorbed(eqn, ins) is not None else pair, out)
        return out

    def ones(self, eqn, ins, outs):
        """Which outputs are 1 + d, and d, exactly (a select of such cases shares their 1, and (1 + a) - (1 + b) is
        a - b): an exponential's (d = expm1 of its input), a layout op's of 1 + d, a sum of 1 + d and x (d + x), a
        difference (1 + d) - x (d + (-x)), a product of two (d1 + d2 + d1 d2), a quotient by one with a small d1 (d0 -
        d1) and a power of one with a small d. x - (1 + d) is near -1, no 1 + d.
        one_site: the exponentials whose inputs make the value near one, each a site that a decay replaces."""
        if not outs or outs[0].kind == "stack":
            return
        name, o = eqn.primitive.name, outs[0]
        one = [r.one for r in ins]
        if name in EXPONENTIAL:
            # exp(u) - 1 = expm1(u), with the mean of its u^2 / 2, u as the rule reads it (a stack's steps at once, an
            # entrywise product with an initial matrix a matrix)
            o.one = self.vanishing(self.flattened(name, ins[:1])[0])
            o.one.terms = ins[0].terms            # and u's terms, its leading part's
        elif name in LAYOUT and one and one[0] is not None:
            args = [one[0]] + list(ins[1:])
            d = self.apply(eqn, args)
            if MODE.terms and one[0].terms:
                self._degrees(eqn, args, d)       # a layout op moves each of d's terms
            o.one, o.one_site = d[0], ins[0].one_site
        elif name in ("add", "add_any") and (one[0] is None) != (one[1] is None):
            k = 0 if one[0] is not None else 1
            o.one, o.one_site = joined(one[k], ins[1 - k]), _sites(ins)
        elif name == "sub" and one[0] is not None and one[1] is None:
            # 1 - r with r = 1 - exp(g) small: near one by g's exponential, whose site its decay replaces
            o.one, o.one_site = joined(one[0], self.negated(ins[1])), _sites(ins)
        elif name == "mul" and one[0] is not None and one[1] is not None:
            parts = [one[0], one[1]]
            if all(d.kind in ("vec", "sca") and float(d.s) > NEG / 2 for d in parts):
                parts.append(self._times(one[0], one[1]))
            o.one, o.one_site = joined(*parts), _sites(ins)
        elif name == "pow" and one[0] is None and ins[0].val is not None and ins[0].val > 0 and not ins[1].dep and \
                float(ins[1].top()) < -1e-9:
            # c ** y of a literal c and a small literal y is exp(y log c), near one as exp of a small literal is (a
            # decay written 0.01 ** (1 / T))
            o.one = self.vanishing(ins[1])
        elif name == "div" and one[0] is not None and one[1] is not None and float(one[1].top()) < -1e-9:
            # (1 + d0) / (1 + d1) = 1 + d0 - d1 + ... for a small d1, as (1 + d1) ** -1 is (1 - 1/a of an a near one; a
            # literal 1 is 1 + 0)
            o.one, o.one_site = joined(one[0], self.negated(one[1])), _sites(ins)
        elif one and one[0] is not None and self.literal_exponent(eqn, ins) not in (None, 0):
            # (1 + d) ** y = 1 + y d + y (y - 1) d^2 / 2 + ...: near one as its base is, as (1 + d) (1 + d) is
            # (RG-LRU's 1 - a ** 2 of a gate a near one, the square root of a bias correction 1 - b2 ** t), for a small
            # y d alone: (1 + d) ** y with a d that grows is d ** y, as the power's own rule reads it (sqrt(1 + n x^2)),
            # (1 - a / n) ** n is exp(-a), of order one, and (1 + a / n) ** (1 / n) is 1 + a / n^2. Under an exponent
            # that shrinks a d that grows still gives a value near one, 1 + y log d, its deviation y times a log d of
            # order one ((1 + sqrt(n) x^2) ** (1/n) is 1 + log(sqrt(n) x^2) / n)
            y, g = self.literal_exponent(eqn, ins), self._growth(eqn, ins)
            top = float(one[0].top())
            if min(top, 0.0) + g < -1e-9:
                d = shifted(one[0], g - max(top, 0.0))
                parts = [d]
                if y != 1.0 and d.kind in ("vec", "sca") and float(d.s) > NEG / 2:
                    parts.append(self._times(d, d))
                o.one, o.one_site = joined(*parts), ins[0].one_site

    def _times(self, a, b):
        """The cross term d1 d2 of two values near one, (1 + d1) (1 + d2) = 1 + d1 + d2 + d1 d2, at its scale, which an
        exact cancellation of d1 + d2 leaves. Where both deviations are small it is a correction of second order to d1's
        and d2's terms, so its parts carry their origins at first order (a term of its own, compared against their sum,
        would fall short of it by the deviations' scale: RG-LRU's 1 - a^2 under its square root); where one is of order
        one, its terms are the products of theirs."""
        out = self.mul(a, b)
        if MODE.terms and a.terms and b.terms:
            with _off():
                if float(a.s) < -1e-9 and float(b.s) < -1e-9:
                    parts = [(da, self.mul(p, b)) for da, p in a.terms] + [(db, self.mul(a, q)) for db, q in b.terms]
                else:
                    parts = [(_dv_add(da, db), self.mul(p, q)) for da, p in a.terms for db, q in b.terms]
                out.terms = _pnorm(parts)
        return out

    def _growth(self, eqn, ins):
        """How a power's exponent written as a number grows with the size (x ** n: 1, x ** (1 / n): -1), else 0."""
        if eqn.primitive.name == "pow" and len(ins) > 1:
            return float(ins[1].top())
        twin = self.pair.twin.get(id(eqn)) if eqn.primitive.name == "integer_pow" else None
        if twin is None:
            return 0.0
        # to the nearest 1/4, as a literal that changes with the size is read (Interp.lit: n + 1 grows as n)
        return snap(self.pair.exponent(abs(eqn.params["y"]), abs(twin.params["y"])), 4, float("inf"))

    def site(self, eqn, i, r, name):
        """A nonlinear instruction's input: its terms are compared there (the last evaluation, the
        steady state's, stands), also where the input reaches no parameter or data (RoPE's angles,
        positions over a scale, still meet a transcendental's own scale). Inside the training loop too:
        the gradient there is one term (autodiff's backward paths are one part, _pnorm), so the
        backward pass compares nothing of its own, and what meets the gradient is compared (Adam's
        epsilon against sqrt(v), a clipping threshold against its norm, a coupled L2's lambda p, SAM's
        perturbation against the weights)."""
        self.sites[self.site_key(eqn, i)] = (name, r)
        self.where_of(eqn)                        # noted on the traced pair (program.site_requirements)

    def site_key(self, eqn, i):
        return SiteKey(self.path, id(eqn), i, self.part)

    def fresh(self, eqn, outs, ins, name=None, at=None):
        """Each output of a nonlinear instruction as one term, labelled by the instruction (or name and at: a draw's,
        draw#k, one per array); the label remembers the labels of the instruction's input (Interp.function_of unwinds
        them)."""
        at = at or (self.path, id(eqn), self.part)
        if at not in self.labels:
            part = f"/{self.part}" if self.part else ""
            self.labels[at] = f"{name or eqn.primitive.name}#{len(self.labels)}{part}"
            self.where[self.labels[at]] = self.where_of(eqn)
        key = self.labels[at]
        self.direct[key] = frozenset(k for r in ins for dv, _ in (r.terms or []) for k in dv)
        keys = {_gk(dv) for r in ins for dv, p in (r.terms or []) if float(p.top()) > NEG / 2}
        # a function of the gradient alone (its square, its norm) is still the gradient's term
        mark = {(next(iter(keys)) if len(keys) == 1 else "grad:*"): GENERIC} if keys and None not in keys else {}
        for o in outs:
            if o.kind != "stack" and not any(o is r for r in ins):
                o.terms = [({key: 1.0, **mark}, _bare(o))]

    def from_draw(self, r):
        """Whether a value is made with a draw: it depends on a draw's Gaussian (Interp.draws), through any view of it
        (a slot's), or on the Z-hat of a matrix applied to a value made with one."""
        if r.uid not in self.dmemo:
            self.dmemo[r.uid] = False             # (a cycle adds nothing)
            self.dmemo[r.uid] = any(z.br[0] in self.draws or (getattr(z, "inp", None) is not None and
                                                               self.from_draw(z.inp)) for z in r.dep)
        return self.dmemo[r.uid]

    def made_from(self, dv, test):
        """Whether a part's labels hold one that passes test, or a fresh term's whose instruction's input did, unwound
        (Interp.direct): a draw's (draw#), a gradient's key (grad:, Adam's sqrt(v) is a fresh term made from the
        gradient's square), or a value's own term (Terms.function_of)."""
        seen, todo = set(), list(dv)
        while todo:
            k = todo.pop()
            if test(k):
                return True
            if k not in seen:
                seen.add(k)
                todo.extend(self.direct.get(k, ()))
        return False

    def incoherent(self, *parts):
        """Whether a sum over a growing axis of the product of parts [(degree vector, record)], one per operand,
        pairs a learned change with a draw that it does not covary with at any level (Products.covaries): the change
        was learned without that draw (noise new at each step, a centered function of it, random features of another
        draw), so the two meet only incoherently and the pairing is no term. The draw is a centered vector made with
        one, beside the change or multiplied into it (the change's own part then holds its label: a change trained
        on noise holds the steps' draws but no label of theirs). With one operand (a reduction of a product) the
        product's own operands are the pair. Outside the gradient, which is one term."""
        learned = lambda dv: any(k.startswith("dW:") and k[3:].split("@")[0].split("~")[0] in self.wide for k in dv)
        if any(_gk(dv) for dv, _ in parts) or not any(learned(dv) for dv, _ in parts):
            return False
        noisy = lambda dv, r: r.kind == "vec" and float(r.m) <= NEG / 2 and self.from_draw(r) and (
            not learned(dv) or self.made_from(dv, lambda k: k.startswith("draw#")))
        if not any(noisy(dv, r) for dv, r in parts):
            return False
        pair = [r for _, r in parts] if len(parts) == 2 else self.pairs.get(parts[0][1].uid)
        return pair is not None and not self.covaries(*pair)

    def function_of(self, g, x):
        """Where g is a function of x itself (rsqrt(mean x^2) of x), the inner terms that drop_inner removes; None
        otherwise. A function of x itself: g's terms are fresh terms whose
        computation, unwound through the fresh terms it was made from, ends at exactly x's terms,
        constants aside. Two values computed from one stream (a query and a key, a recurrent state and
        its readout) are not functions of each other, although every parameter reaches both; nor is a
        value made of part of x (phi'(h) of the gradient that flows back through h)."""
        gk = {k for dv, _ in (g.terms or []) for k in dv}
        if not gk or not all(k in self.direct for k in gk):
            return None
        xl = {k for dv, _ in (x.terms or []) for k in dv if _factor(k)}
        if not xl:
            return None
        seen, leaves, stack = set(), set(), list(gk)
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            if k in xl:
                leaves.add(k)
            elif k in self.direct:
                stack.extend(self.direct[k])
            elif _factor(k):
                return None                       # g reaches a factor that x does not hold
        if leaves == xl:
            # the inner terms made from x: those whose own unwinding reaches x's terms (eps ** 2 in
            # max(v, eps ** 2), made from a hyperparameter alone, is not)
            ofx = {k for k in seen - xl if k in self.direct and self.made_from(self.direct[k], xl.__contains__)}
            # a constant term of the value (a closed-over table, a literal added to it) is one of its terms too
            rest = any(_origin(dv, p) == REST for dv, p in (x.terms or []))
            return ofx, xl, rest
        return None

    def gained(self, g, x):
        """(gain, inner terms) where g is a product of a function of x itself and a gain that does not hold x (a scale
        multiplied into a normalization's factor before it meets x); None otherwise."""
        pq = self.operands.get(g.uid)
        if pq is None:
            return None
        xl = {k for dv, _ in (x.terms or []) for k in dv if _factor(k)}
        for f, gain in (pq, pq[::-1]):
            gk = {k for dv, _ in (gain.terms or []) for k in dv}
            if gk and not (gk & xl) and not any(k in self.direct for k in gk):
                inner = self.function_of(f, x)
                if inner is not None:
                    return gain, inner
        return None

    def drop_inner(self, inner):
        """A value times a function of itself is one instruction whose input is the value: the homogeneous sites
        inside the function (Flax's square of the mean in mean(x^2) - mean(x)^2, a norm's square) are not
        instructions of their own, so those whose input is made of the value's terms alone are dropped (a site that
        also holds something else, a hyperparameter epsilon against the variance, stays, and so does a
        transcendental's, whose own scale 1 the value still meets, as GELU's tanh or SiLU's logistic)."""
        if inner is None or not inner[0]:
            return
        inner, xl, rest = inner
        own = inner | xl
        where = {key for key, lab in self.labels.items() if lab in inner}
        for key, (name, r) in list(self.sites.items()):
            if name in OWN_SCALE:
                continue                          # a transcendental inside (GELU's tanh, SiLU's logistic) keeps
                                                  # its own scale 1: x times sigma(x) still needs x at order one
            # inside the function, the value's own terms: its factors' terms, and its constant term where it has one
            # (XGLM's sinusoidal positions in the stream average to order one where the embedding's row averages to
            # n^-1/2, and Flax's square of the stream's mean compared the two); and a homogeneous instruction elsewhere
            # whose input is made of the inner values alone is inside it too: the residual that autodiff's rule for
            # rsqrt computes for its derivative, rsqrt(v) / v, divides by the variance beside the normalization, and
            # with the variance written mean(x^2) - mean(x)^2 it compared the two terms that jnp.var's one term holds
            # together
            inside = (key.path, key.eqn, key.part) in where
            facs = [({k for k in dv if _factor(k)}, _origin(dv, q)) for dv, q in (r.terms or [])]
            if facs and all((f and f <= (own if inside else inner)) or (inside and not f and rest and o == REST)
                            for f, o in facs):
                del self.sites[key]

    def summed(self, eqn):
        """The exponent of the count an instruction sums or runs over: a contraction's (dot_general, a convolution's
        channels and window), a reduction's (reduce_sum) or a cumulative one's (cumsum, cumprod, cummax...), 0 for an
        instruction that sums nothing."""
        name, P = eqn.primitive.name, eqn.params
        if name not in ("dot_general", "conv_general_dilated", "reduce_sum") and not name.startswith("cum"):
            return 0.0
        ax = self.pair.axes(eqn.invars[0])
        if name == "dot_general":
            return sum(ax[i] for i in P["dimension_numbers"][0][0])
        if name == "conv_general_dilated":
            dn = P["dimension_numbers"]
            return ax[dn.lhs_spec[1]] + sum(self.pair.axes(eqn.invars[1])[i] for i in dn.rhs_spec[2:])
        return sum(ax[i] for i in P["axes"]) if name == "reduce_sum" else ax[P["axis"]]

    def _degrees(self, eqn, ins, outs):
        name = eqn.primitive.name
        fl = [is_float(v) for v in eqn.invars]
        tag = {}
        for r, f in zip(ins, fl):                 # predicates and integers: what they depend on
            if not f and r.terms:
                tag = _dv_add(tag, r.terms[0][0])
        data = [i for i, f in enumerate(fl) if f]
        if name == "pow" and self.literal_exponent(eqn, ins) is not None:
            data = data[:1]                       # x ** y with a literal y: the exponent is not data
        if not any(is_float(v) for v in eqn.outvars):
            # a comparison or an index: scale-free in a direction its dominant parts share
            live = [t for i in data for t in _parts(ins[i]) if float(t[1].top()) > NEG / 2]
            dv = {}
            if live:
                m = max(float(p.top()) for _, p in live)
                lead = [d for d, p in live if float(p.top()) >= m - 1e-9]
                dv = {k: v for k, v in _dv_merge(lead).items() if v == GENERIC}   # each at its level
            dv = _dv_add(dv, tag)
            for o in outs:
                if dv:
                    o.terms = [(dv, _bare(o))]
            return
        if not data:
            # every input a predicate or an integer (an indicator converted to a number): what they depend on
            for o in outs:
                if o.kind != "stack" and tag:
                    o.terms = [(tag, _bare(o))]
            return
        P = [_parts(ins[i]) for i in data]
        res = [[] for _ in outs]

        def put(dv, recs, src=None):
            # src: the part recs are a linear image of (a scaling, a constant divisor, a select's case, a layout), as
            # the image of the product src is, if it is one (Interp.pairs)
            for j, rec in enumerate(recs):
                res[j].append((_dv_add(dv, tag), rec))
                if src is not None and src.uid in self.pairs:
                    self.pairs[rec.uid] = self.pairs[src.uid]

        def shadow(parts):
            # the instruction with the inputs at these positions replaced by these parts, on part records: no terms,
            # nothing recorded (observations, decays)
            with _off(), self.setting(decays=[]):
                return self.apply(eqn, [parts.get(q, r) for q, r in enumerate(ins)])

        single = all(len(p) == 1 for p in P)     # where every input is one part, the parts' outputs are its own
        # a sum over a growing axis that pairs a learned change with a draw it does not covary with meets the draw
        # only incoherently: the change was learned without it, and the pairing is no term (FORMULATION.md item 5)
        summed = self.summed(eqn) > 1e-9
        if name in PRODUCT and len(data) == 2:
            i, k = data
            for dva, a in P[0]:
                for dvb, b in P[1]:
                    if summed and self.incoherent((dva, a), (dvb, b)):
                        continue
                    recs = outs if single else shadow({i: a, k: b})
                    if name == "mul":
                        self.pairs[recs[0].uid] = (a, b)  # (a reduction of it reads the pair, Terms.incoherent)
                    put(_dv_add(dva, dvb), recs)
        elif name in LINEAR or (name in PRODUCT and len(data) == 1):
            for dv, p in P[0]:
                if not (summed and self.incoherent((dv, p))):
                    put(dv, outs if single else shadow({data[0]: p}), p)
        elif name in ("add", "sub", "add_any") and (own := self.absorbed(eqn, ins)) is not None:
            for o in outs:
                if o.kind != "stack":
                    o.terms = [(own, _bare(o))]
            return
        elif name in SUM:
            zero = R("sca")
            # a term that every case of a select holds does not depend on which case is taken (up to a factor of
            # order one): it passes through with no step (where(m, p - lr u, p) is p + lr u 1(m), the parameter's own
            # terms staying its own), and the terms of one case alone carry the comparison
            keys = [{_dvkey(dv) for dv, p in _parts(ins[i]) if float(p.top()) > NEG / 2} for i in data
                    if not ins[i].safe]
            shared = set.intersection(*keys) if name == "select_n" and len(keys) > 1 else set()
            passed = {}
            for i in data:
                if ins[i].safe:
                    continue                      # a numerical safeguard is part of the instruction
                for dv, p in _parts(ins[i]):
                    if float(p.top()) <= NEG / 2:
                        continue
                    if _dvkey(dv) in shared:
                        passed.setdefault(_dvkey(dv), (dv, []))[1].append(p)
                        continue
                    put(dv, shadow({**dict.fromkeys(data, zero), i: p}), p)   # the others at zero
            for dv, ps in passed.values():
                for j, o in enumerate(outs):
                    if o.kind != "stack":
                        res[j].append((dv, either(*ps) if len(ps) > 1 else _bare(ps[0])))
        elif name == "div" and len(data) == 2:
            i, k = data
            dvb, bM, rest = _lead(P[1])
            for dva, a in P[0]:
                q = outs if single else shadow({i: a, k: bM})
                put(_dv_add(dva, _dv_scale(dvb, -1.0)), q, a if not dvb else None)
                with _off():
                    for dvr, pr in rest:          # - a b_r / b_M^2
                        put(_dv_add(_dv_add(dva, dvr), _dv_scale(dvb, -2.0)),
                            [self.times(eqn, shifted(o, -bM.top()), pr) for o in q])
        elif (y := self.literal_exponent(eqn, ins)) is not None and len(data) == 1:
            # x^y around its leading term: x_M^y, and y x_M^(y-1) x_r for each other term
            dvM, xM, rest = _lead(P[0])
            q = outs if single else shadow({data[0]: xM})
            put(_dv_scale(dvM, y), q)
            with _off():
                for dvr, pr in rest:
                    put(_dv_add(_dv_scale(dvM, y - 1.0), dvr), [self.mul(shifted(o, -xM.top()), pr) for o in q])
        else:
            # an instruction with no terms rule, reached where it is not a site (a maximum or a sign of functions of
            # the parameters alone, or of coefficients alone): generic in every direction its inputs have
            _carried(ins, outs)
            return
        # a sum's parts cancel against their negations, a join of alternatives' never (a select, a concatenation, a
        # slice updated, a scatter that replaces entries: each entry is one of them)
        cancel = name not in ALTERNATIVES
        for o, parts in zip(outs, res):
            if o.kind != "stack":
                o.terms = _pnorm(parts, cancel)


def decay_key(r):
    """An exponential's input as the terms it is made of, each by its origin and level with the level's directions, and
    the Gaussians it depends on: the same for a loop's step decay wherever the program takes its exponential
    (exp(2 log a), a's square, a literal apart), another for the same parameter at another level (exp(lam) beside
    exp(-r lam)) or of other Gaussians (a gate exp(-r lam z) of a datum z beside exp(-r lam)), and None for an input
    with a term of no origin (Interp.step_decays)."""
    key = frozenset((_origin(dv, p), round(float(p.top()), 6),
                     tuple(sorted((k, round(v, 6)) for k, v in getattr(p.top(), "g", {}).items())))
                    for dv, p in (r.terms or []) if float(p.top()) > NEG / 2)
    return None if not key or any(o == REST for o, _, _ in key) else (key, frozenset(r.dep))


def _sites(ins):
    """The exponentials whose inputs make some of ins near one, or small where ones cancelled (one_site)."""
    return tuple(k for r in ins for k in (r.one_site or ()))


def _where(eqn):
    """Where the program wrote an instruction, its innermost frame outside JAX's own files and the standard library:
    file:line (function), with the column where Python gives one, and "" where JAX kept no frame. A function defined
    inside another is named alone (loss, where newer Python gives program_at.<locals>.train.<locals>.loss)."""
    at = os.path.basename(source_info_util.summarize(eqn.source_info))
    return re.sub(r"\(\S*<locals>\.(\S+)\)$", r"(\1)", at)
