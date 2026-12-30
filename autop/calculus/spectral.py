"""Matrix functions through an eigendecomposition (Shampoo, SOAP, MATH.md §8): a symmetric matrix built from
outer products has a span (its outer products' factors) and a bulk of zeros, and a function of it acts on
each part by the scalar rules."""
from ..prims import RESHAPE, SAME
from .records import (
    MODE, NEG, R, Refused, _dv_add, _dv_scale, _exact_zero, _off, _parts, _pnorm, either, joined, merged_outer, relaid,
    shifted)


def _rec(kind, ev, sp=None, tr=False, outer=None):
    """A spectral record (MATH.md §8): its span's vectors ev, parts sp, transposition tr and factors outer."""
    out = R(kind, outer=outer)
    out.ev, out.sp, out.tr = ev, sp, tr
    return out


def _blk(ev, span):
    return _rec("eblk", ev, {"span": span, "bulk": R("sca")})


class Spectral:
    """Interp's spectral rules (a mixin of calculus.interp.Interp)."""

    # ------------------------------------------------------------------ spectral (MATH.md §8)
    # A symmetric matrix built from outer products (a preconditioner's moving average of G G^T)
    # has a fixed number of nonzero eigenvalues, on the span of its outer products, and a bulk of
    # zeros. A function of it is c_span P + c_bulk (I - P), P the projector on the span. On a factor
    # that lies in the span it is c_span times the factor exactly: the bulk term vanishes, which a
    # sum of scales would overcount by c_bulk / c_span. A product of two records here is Terms._times,
    # a product (Products.mul) whose parts multiply.
    def _sca(self, r):
        return relaid(r, None, "sca") if r.kind == "vec" else r

    def _coords(self, u, units):
        """The coordinates of u in an eigenbasis, as a scalar: on the span, of size |u| (u lies in
        the span), terms u's; outside the span, zero."""
        if float(u.top()) <= NEG / 2:
            return R("sca")                       # a zero factor (a tangent before anything is learned)
        if not self._in_span(u, units):
            raise Refused("a rotation of a factor outside the preconditioner's span")
        E = -2.0 * max((w.s for w in units), key=float)   # unit vectors have entries n^(-E/2)
        nu = 0.5 * E + u.s
        out = R("sca", nu, nu)
        if MODE.terms and getattr(u, "terms", None):
            out.terms = _pnorm([(dv, R("sca", 0.5 * E + p.s, 0.5 * E + p.s)) for dv, p in u.terms])
        return out

    @staticmethod
    def _in_span(u, units):
        """A factor acts as lying in the span when it shares a source with the span's vectors: a
        preconditioner's span holds the current gradient's factors, and a factor of the tangent of
        that gradient (in the learned change) lies in the span of the preconditioner perturbed
        along with it, since dL holds dG G^T. Only a factor unrelated to the span is in the bulk."""
        return bool({z.key for z in u.dep} & {z.key for w in units for z in w.dep})

    def eigh(self, eqn, ins):
        A = ins[0]
        if A.kind == "sca":
            # a matrix of fixed size: orthonormal eigenvectors of size Theta(1), eigenvalues at its scale
            return [R("sca", 0.0, 0.0), A]
        if A.kind != "mat" or A.name is not None or A.oms or not A.outer:
            raise Refused("the eigendecomposition of a matrix that is not a sum of outer products")
        E = max(self.pair.axes(eqn.invars[0]))
        units, lams = [], []
        for u, v in A.outer:
            nu = 0.5 * E + u.s                            # |u|: a sum of squares is coherent
            unit = self._times(u, R("sca", -nu, -nu))
            if MODE.terms and getattr(u, "terms", None):
                dom = max(u.terms, key=lambda t: float(t[1].top()))[0]
                unit.terms = _pnorm([(_dv_add(dv, _dv_scale(dom, -1.0)), shifted(p, -nu)) for dv, p in u.terms])
            units.append(unit)
            lam = self.dot(u, v, E)                       # the span eigenvalue of u v^T, u along v
            if MODE.terms and (getattr(u, "terms", None) or getattr(v, "terms", None)):
                with _off():
                    lam.terms = _pnorm([(_dv_add(da, db), self.dot(pa, pb, E))
                                        for da, pa in _parts(u) for db, pb in _parts(v)])
            lams.append(lam)
        span = either(*lams)
        V = _rec("eigb", units, {"span": R("sca", 0.0, 0.0), "bulk": R("sca", 0.0, 0.0)})
        w = _rec("spec", units, {"span": self._sca(span), "bulk": R("sca")})
        return [V, w]                                     # eigh's outputs: eigenvectors, eigenvalues

    def _by_parts(self, eqn, ins, kind):
        """An instruction on records of one kind split into eigenvalue parts (span, bulk) and scalars, part by part by
        the scalar rules: a part that is zero in every split operand is zero under a product, a maximum, a minimum or a
        quotient (the bulk of a matrix without one), as is a quotient of a zero."""
        name = eqn.primitive.name
        sp = next(r for r in ins if r.kind == kind and r.ev is not None)
        out = _rec(kind, sp.ev, {})
        for part in ("span", "bulk"):
            sub = [r.sp[part] if r.kind == kind else r for r in ins]
            zero = all(float(r.sp[part].top()) <= NEG / 2 for r in ins if r.kind == kind)
            if (zero and name in ("mul", "max", "min", "div")) or (name == "div" and float(sub[0].top()) <= NEG / 2):
                out.sp[part] = R("sca")
                continue
            res = self.apply(eqn, sub)
            if MODE.terms:
                with self.setting(part=part):
                    self.degrees(eqn, sub, res)
            out.sp[part] = self._sca(res[0])
        return out

    def spectral(self, eqn, ins):
        name = eqn.primitive.name
        kinds = [r.kind for r in ins]
        if name in SAME or name in RESHAPE:
            return [ins[0]]                       # the operand as it is (Interp.apply passes several on)
        if name == "transpose":
            r = ins[0]
            return [_rec("eigb", r.ev, r.sp, not r.tr) if r.kind == "eigb" else r]
        if "eblk" in kinds and name != "dot_general" and all(r.kind in ("eblk", "sca") or _exact_zero(r) for r in ins):
            # a matrix in two eigenbases: its span-by-span block and the rest, each by the scalar
            # rules (an exactly zero record is zero in both)
            ins = [r if r.kind in ("eblk", "sca") and not _exact_zero(r) else _blk(None, R("sca")) for r in ins]
            return [self._by_parts(eqn, ins, "eblk")]
        if all(k in ("spec", "sca") for k in kinds):
            # elementwise on eigenvalues: each part (span, bulk) by the scalar rules
            return [self._by_parts(eqn, ins, "spec")]
        if name == "mul" and sorted(kinds) == ["eigb", "spec"]:
            V, c = (ins[0], ins[1]) if kinds[0] == "eigb" else (ins[1], ins[0])
            return [_rec("eigb", V.ev, {part: self._times(V.sp[part], c.sp[part]) for part in ("span", "bulk")}, V.tr)]
        if name == "dot_general":
            return [self.spectral_dot(eqn, ins)]
        raise Refused(f"'{name}' on spectral records {kinds}")

    def spectral_dot(self, eqn, ins):
        (ca, cb), (ba, bb) = eqn.params["dimension_numbers"]
        a, b = ins
        if any(map(_exact_zero, (a, b))):
            ow = self.wax(eqn.outvars[0])          # a product with an exactly zero record
            return R("vec", wax=ow) if isinstance(ow, int) else R("sca")
        if ba or bb:
            raise Refused("a batched product with spectral records")
        c01 = tuple(ca) == (1,) and tuple(cb) == (0,)
        if a.kind == "eigb" and b.kind == "eigb" and not a.tr and b.tr and c01:
            # V diag(c) V^T: a function of the matrix
            return _rec("smat", a.ev, {part: self._times(a.sp[part], b.sp[part]) for part in ("span", "bulk")})
        if a.kind == "eigb" and a.tr and c01 and b.kind == "mat":
            # Q^T X: X's row factors in the eigenbasis (on the span: coordinates of size |u|), every factor of X's
            # outer products in the span
            if b.name is not None or b.oms:
                raise Refused("a rotation of a matrix that is not a sum of outer products")
            return _rec("halfL", a.ev, outer=[(self._coords(u, a.ev), v) for u, v in b.outer])
        q, o = (a, b) if a.kind == "eigb" else (b, a)
        if c01 and q.kind == "eigb" and o.kind == "vec" and q.tr == (q is a):
            # Q^T x, or x Q (the readout as 1 x n), for a matrix whose other axis has a fixed size: x on the span
            return _blk((q.ev, None) if q is a else (None, q.ev), self._coords(o, q.ev))
        if a.kind == "halfL" and b.kind == "eigb" and not b.tr and c01:
            # (Q_L^T X) Q_R: the column factors too; the span-by-span block of the result
            blk = [self._times(c, self._coords(v, b.ev)) for c, v in a.outer]
            return _blk((a.ev, b.ev), joined(*blk) if blk else R("sca"))
        if c01 and ((a.kind == "eblk" and b.kind == "sca") or (a.kind == "sca" and b.kind == "eblk")):
            # a rotation by a fixed-size orthonormal matrix (entries of size 1): the same block
            return a if a.kind == "eblk" else b
        if c01 and q.kind == "eigb" and o.kind == "eblk" and q.tr == (q is b):
            # Q_L B or B Q_R^T: back from the eigenbasis, the span block onto the span's vectors
            if float(o.sp["bulk"].top()) > NEG / 2:
                raise Refused("a rotation back of a matrix with a nonzero bulk block")
            terms = [self._times(self._times(u, o.sp["span"]), q.sp["span"]) for u in q.ev]
            if q is b or o.ev[1] is None:
                return joined(*terms)              # the other axis has a fixed size (B Q_R^T: the rows)
            return _rec("halfR", o.ev[1], outer=[(t, None) for t in terms])
        if a.kind == "halfR" and b.kind == "eigb" and b.tr and c01:
            # (Q_L B) Q_R^T: onto the right span's vectors; terms the left factors' parts
            outer = [(u, w) for u, _ in a.outer for w in b.ev]
            out = R("mat", src=(0, 1), outer=merged_outer(outer))
            if MODE.terms:
                with _off():
                    out.terms = _pnorm([(dv, R("mat", src=(0, 1), outer=[(p, w)]))
                                      for u, _ in a.outer for dv, p in _parts(u) for w in b.ev])
            return out
        S, X = (a, b) if a.kind == "smat" else (b, a)
        if S.kind == "smat" and X.kind != "smat" and len(ca) == 1:
            # S X or X S, the output's axes in that order: S acts on X's factor along the axis X contracts
            return self._smat_apply(S, X, (cb if S is a else ca)[0], s_first=S is a)
        raise Refused(f"a product of spectral records {a.kind} {b.kind} {ca} {cb}")

    def _smat_apply(self, S, X, axis, s_first):
        """S applied to X's factor along X's axis `axis` (a symmetric S, so either side). Degree
        parts: each of X's parts times each part of the coefficient that acts on it."""
        def coef(f):
            return S.sp["span"] if self._in_span(f, S.ev) else S.sp["bulk"]

        def one(Xr, c_part=None):
            """X with S's coefficient (or one part of it, a record) applied; scales only."""
            if Xr.kind in ("vec", "sca"):
                return shifted(Xr, (c_part if c_part is not None else coef(Xr)).top())
            if Xr.kind != "mat":
                raise Refused(f"a spectral matrix against a '{Xr.kind}'")
            if Xr.name is not None or Xr.oms:
                raise Refused("a spectral matrix against an initial matrix or an outer map")
            outer = []
            for u, v in Xr.outer:
                f, free = (u, v) if axis == 0 else (v, u)
                c = c_part if c_part is not None else coef(f)
                if float(c.top()) <= NEG / 2:
                    continue
                hit = shifted(f, c.top())
                outer.append((hit, free) if s_first else (free, hit))
            return R("mat", src=(0, 1), outer=merged_outer(outer))

        with _off():
            out = one(X)
        if MODE.terms:
            # a term of a factor lies where the factor does: the parts take the coefficient
            # the record's own factors select (a part can carry a source the span's vectors' main
            # records do not list)
            main = [X] if X.kind in ("vec", "sca") else [(u if axis == 0 else v) for u, v in X.outer]
            cmain = {id(coef(f)): coef(f) for f in main} or {id(S.sp["bulk"]): S.sp["bulk"]}
            with _off():
                parts = [(_dv_add(dvx, dvc), one(xp, pc)) for dvx, xp in _parts(X) for c in cmain.values()
                         for dvc, pc in _parts(c) if float(pc.top()) > NEG / 2]
            out.terms = _pnorm(parts)
        return out
