"""Moments and products: covariances by Wick pairing, matrix-vector products (Z-hat and Z-dot), outer products
and outer maps, elementwise functions of a record, and sums over a width or batch axis."""
from .records import (
    MAX_FACTORS, MODE, MOMENT_DEPTH, NEG, OM, R, Refused, Rel, Z, _Sum, _added_map, _built, _alias, _det, _fac, _par,
    _mean_part, _pfunc, _pmul, _variable, either, joined, merged_outer, phi, plus, relaid, shifted, summed,
    transposed)


def _dep_product(da, db, sa, sb, ma, mb):
    """The dependences of a product of two values (scales sa, sb, means ma, mb, dependences da, db): each one's times
    the other's scale, its mean slope times the other's mean (Products.mul; Products.om_mul along each axis)."""
    out = {}
    # in the Gaussians' creation order (Z.key), so that an evaluation does not depend on how many were made before it
    for z in sorted(set(da) | set(db), key=lambda g: g.key):
        d1, s1 = da.get(z, (NEG, NEG))
        d2, s2 = db.get(z, (NEG, NEG))
        out[z] = (max(d1 + sb, sa + d2), max(plus(s1, mb), plus(ma, s2)))
    return out


def _distributed(r):
    """What a moment distributes r over: a sum's summands, or a join of alternatives' cases (each entry one of them, so
    its moment with the rest is that of the largest case's), None for one variable."""
    if r.summands is not None:
        return r.summands
    return r.cases if r.cases and all(c.kind in ("vec", "sca") for c in r.cases) else None


class Products:
    """Interp's products rules (a mixin of calculus.interp.Interp)."""

    # ------------------------------------------------------------------ moments
    def zcov(self, z1, z2):
        b1, r1 = z1.br
        b2, r2 = z2.br
        if b1 is b2 and (r1 != "own" or r2 != "own"):
            # where their slots overlap: the current slot's member with 'all', two views unless one is past, one future
            if "own" in (r1, r2):
                return 2 * b1.s if "all" in (r1, r2) else NEG
            if "all" not in (r1, r2) and r1 != r2:
                return NEG
            # two views share the slots of the shorter memory (Loops.view: a moment that forgets after 1/r steps
            # against a weight that holds every step)
            return 2 * b1.s + min((z.eL for z in (z1, z2) if isinstance(z, Rel)), key=float)
        if z1 is z2:
            return 2 * z1.s
        if z1.mat is not None and z1.mat == z2.mat:
            key = (z1.key, z2.key, MODE.covary)
            if key in self.zmemo:
                return self.zmemo[key]
            cycles = self.cycles
            # each Z-hat at its own matrix scale: a copy of a matrix scaled by a decay or a step size
            # (lambda W) keeps the matrix's key but not its scale
            overlap = NEG if MODE.covary else 0.5 * z1.E + z1.inp.s + z2.inp.s
            out = z1.sig + z2.sig + max(z1.E + self.cov(z1.inp, z2.inp), overlap)
            if self.cycles == cycles:              # (as cov keeps its answers)
                self.zmemo[key] = out
            return out
        return NEG

    def moment(self, S, depth=0):
        """E[prod of the records in S] at leading order (Wick: a factor pairs with another or
        contributes its mean; a sum distributes). Nested sums are distributed at most MOMENT_DEPTH
        levels deep; below that a record pairs as one variable, through its dependences on fresh
        Gaussians (leafcov), as Tensor Programs treat every vector."""
        if not S:
            return 0.0
        expand = depth < MOMENT_DEPTH
        key = (tuple(sorted(r.uid for r in S)), expand and MOMENT_DEPTH - depth, MODE.covary)
        if key in self.mmemo:
            self.cycles += key in self.open
            return self.mmemo[key]
        self.mmemo[key] = NEG                       # a cycle contributes nothing
        self.open.add(key)
        # branch and bound: no moment exceeds every factor at its own scale
        ub = sum(r.top() for r in S)
        for i, r in enumerate(S if expand else ()):
            parts = _distributed(r)
            if parts is not None:                      # distribute a sum or a join of alternatives, largest terms first
                rest = S[:i] + S[i + 1:]
                rub = ub - r.top()
                best = NEG
                for t in sorted(parts, key=lambda t: float(t.top()), reverse=True):
                    if t.top() + rub <= best + 1e-9:
                        break
                    fs, c = _fac(t)
                    best = max(best, c + self.moment(rest + fs, depth + 1))
                self.mmemo[key] = best
                self.open.discard(key)
                return best
        if len(S) == 1:
            best = S[0].m
        else:
            f, rest = S[0], S[1:]
            best = plus(f.m, self.moment(rest, depth))
            if best < ub - 1e-9:
                for j, g in enumerate(rest):
                    c2 = self.leafcov(f, g)
                    if c2 > NEG / 2:
                        best = max(best, c2 + self.moment(rest[:j] + rest[j + 1:], depth))
                        if best >= ub - 1e-9:
                            break
        self.mmemo[key] = best
        self.open.discard(key)
        return best

    def cov(self, u, v):
        """E[Z^u Z^v] at leading order, entrywise along the width axis. An evaluation asks for one pair again and
        again (99% of a transformer's million calls), so the answer is kept (covmemo), unless a moment or a pairing
        that was still being computed stood in for part of it: such a cycle contributes nothing where it closes and
        may contribute to a later call."""
        key = (u.uid, v.uid, MODE.covary)
        if key in self.covmemo:
            return self.covmemo[key]
        cycles = self.cycles
        if not MODE.parity and any(_distributed(r) is not None or r.factors is not None for r in (u, v)):
            fu, cu = _fac(u)
            fv, cv = _fac(v)
            best = cu + cv + self.moment(fu + fv)
        else:
            # in a depth analysis aggregates over layers pair through the records' own dependences (the CLT rule)
            best = self.leafcov(u, v)
        if MODE.parity or u.par is not None or v.par is not None:
            # one entry's own Gaussians (one layer's weights in a depth analysis), a fixed number of them: parts of the
            # same parity under every sign flip correlate generically (w_i^2 phi'(z_i)^2 has a mean however centered
            # phi' is), the first Hermite term no longer leading as it does for an aggregate (MATH.md §6)
            pu, pv = _par(u), _par(v)
            top, win = float(best), None           # floats pick the largest pairing: only its exponent is built
            for sig, sz in pu.items():
                if sig in pv:
                    size = float(sz) + float(pv[sig])
                    if size > top:
                        top, win = size, sig
            if win is not None:
                best = pu[win] + pv[win]
        if self.cycles == cycles:
            self.covmemo[key] = best
        return best

    def covaries(self, a, b):
        """Whether a and b covary at all, at any level of either: their product has a mean through a Gaussian both
        depend on with a slope, a parity component they share or their own means (cov), two Z-hats of one matrix
        covarying only through their inputs. A matrix covaries with a vector through the vector's dependence on a Z-hat
        of the matrix itself, a scaling along either axis (weight normalization's diag(g / |V_i|) V), either factor of
        its outer products and either axis of its outer maps, an entrywise product of matrices through either factor,
        and a stack through any of its items."""
        if b.kind in ("mat", "had", "stack"):
            a, b = b, a
        if b.kind in ("mat", "had", "stack"):
            return True                           # (two matrices: no sum reads their pairing as a vector's)
        if a.kind == "stack":
            return a.items is None or any(self.covaries(x, b) for x in a.items)
        was, MODE.covary = MODE.covary, True
        try:
            if a.kind in ("mat", "had"):
                return a.name is not None and any(getattr(z, "mat", None) and z.mat[0] == a.name for z in b.dep) or \
                    any(self.covaries(v, b) for v in (a.nsc or {}).values()) or \
                    any(self.covaries(f, b) for pair in a.outer for f in pair) or \
                    any(max(plus(o.rm, b.m), plus(o.cm, b.m), self.axis_cov(o.rdep, b.dep),
                            self.axis_cov(o.cdep, b.dep)) > NEG / 2 for o in a.oms)
            return float(self.cov(a, b)) > NEG / 2
        finally:
            MODE.covary = was

    def leafcov(self, u, v):
        x, y = _variable(u), _variable(v)
        if x is y or (u.neg_of is not None and _variable(u.neg_of) is y) or \
                (v.neg_of is not None and _variable(v.neg_of) is x):
            return 2 * u.s                          # a value against itself or its negation: its second moment
        key = (u.uid, v.uid, MODE.covary)
        if key in self.cmemo:
            self.cycles += key in self.open
            return self.cmemo[key]
        self.cmemo[key] = NEG                       # a cycle contributes nothing
        self.open.add(key)
        best = plus(u.m, v.m)
        own_u = {z.br[0] for z in u.dep if z.br[1] == "own" and z.br[0].slot}
        own_v = {z.br[0] for z in v.dep if z.br[1] == "own" and z.br[0].slot}
        # only dependences on one Gaussian (one base, any slot view) or on Z-hats of one matrix
        # correlate (zcov), so v's dependences are looked up by those keys
        idx = {}
        for z2, dd in v.dep.items():
            b2, r2 = z2.br
            idx.setdefault(id(b2), []).append((z2, b2, r2, dd))
            if z2.mat is not None:
                idx.setdefault(("mat", z2.mat), []).append((z2, b2, r2, dd))
        fbest, win = float(best), None             # float sums pick the largest pairing; only its
        for z1, (d1, db1) in u.dep.items():        # exponent is built with its gradient
            b1, r1 = z1.br
            cands = idx.get(id(b1), ())
            if z1.mat is not None and ("mat", z1.mat) in idx:
                seen = {id(t[0]) for t in cands}
                cands = list(cands) + [t for t in idx[("mat", z1.mat)] if id(t[0]) not in seen]
            for z2, b2, r2, (d2, db2) in cands:
                e1, e2 = self.pair_sizes(b1, r1, d1, db1, b2, r2, d2, db2,
                                         own_u <= own_v, own_v <= own_u)
                if e1 <= NEG / 2 or e2 <= NEG / 2:
                    continue
                c = self.zcov(z1, z2)
                if c > NEG / 2:
                    fv = ((float(e1) - float(z1.s)) + (float(e2) - float(z2.s))) + float(c)
                    if fv > fbest:
                        fbest, win = fv, (e1, z1.s, e2, z2.s, c)
        if win is not None:
            e1, s1, e2, s2, c = win
            best = (e1 - s1) + (e2 - s2) + c
        self.cmemo[key] = best
        self.open.discard(key)
        return best

    @staticmethod
    def pair_sizes(b1, r1, d1, db1, b2, r2, d2, db2, in1=True, in2=True):
        """The sizes at which two dependences on one Gaussian enter a covariance (MATH.md §3).
        Gaussians that are many, a width axis or a scan's slots summed over, pair through mean
        slopes, the first Hermite term, which leads for a Gaussian aggregate (TP; the CLT over
        slots). One slot's own weights in a depth analysis are a fixed-size random variable, whose
        every Hermite order is the same size, so a value's own dependence on them enters at its full
        size, provided the other value depends on every one of the slot's Gaussians this one does
        (in1, in2): a Gaussian only one side depends on is integrated out of that side alone, which
        leaves its conditional mean, the mean slope (z1 z2 against z1 z3 do not correlate).
        Against an aggregate over the slots (the stream, a backward carry) only the aggregate's mean
        coefficient on this slot counts (the rest is a fluctuation of the other slots, independent
        of this one at leading order), at the own side's full size."""
        if not (b1 is b2 and b1.slot):
            return db1, db2
        own1, own2 = r1 == "own", r2 == "own"
        if own1 and own2 and MODE.parity:
            return NEG, NEG                       # within a slot: parity components (mul, func)
        return (d1 if own1 and in1 else db1), (d2 if own2 and in2 else db2)

    # ------------------------------------------------------------------ rules
    def matvec(self, W, c, x, E):
        """W (a 'mat' record) contracted along value axis c with x's width axis: the initial
        matrix's Z-hat and Z-dot, and each outer-product term (u v^T) x = u (v . x)."""
        return _Sum(self.matvec_parts(W, c, x, E)).build()

    def matvec_parts(self, W, c, x, E):
        """matvec's summands before they are added, [(record, shift)] (shift None: the record as it is)."""
        parts = []
        if W.name is not None:
            sc = W.nsc or {}
            xs = self.mul(sc[c], x) if c in sc else x     # a scale along the contracted axis meets x
            y = self.atom_matvec(W, c, xs, E)
            parts.append((self.mul(sc[1 - c], y) if (1 - c) in sc else y, None))
        for o in W.oms:
            parts.append((self.om_matvec(o, c, x, E), None))
        for u, v in W.outer:
            near, far = (v, u) if c == 1 else (u, v)
            parts.append((far, self.dot(near, x, E).s))
        return parts

    def atom_matvec(self, W, c, x, E):
        sa = W.src[c]
        s_hat = W.sig + x.s + 0.5 * E
        z = Z(s_hat, mat=(W.name, sa), inp=x, sig=W.sig, E=E)
        out = R("vec", s_hat, NEG, {z: (s_hat, s_hat)}, wax=0)
        # each entry its own Gaussian, odd under its flip: one matrix applied again to one input (W x at every step of
        # a loop over fixed data) is the same Gaussian, while on another input it is another component, though zcov
        # correlates the two by their inputs' overlap (MATH.md section 10)
        out.par = {frozenset([self.zhats.setdefault((W.name, sa, _variable(x).uid), z)]): s_hat}
        # Z-dot: x depends on a Z-hat of the same matrix in the other orientation (W^T y inside x)
        parts = [out]
        for z2, (_, db) in x.dep.items():
            if z2.mat is not None and z2.mat[0] == W.name and z2.mat[1] != sa and db > NEG / 2:
                parts.append(shifted(z2.inp, W.sig + z2.sig + E + db - z2.s))
        return joined(*parts)

    def as_om(self, M):
        """A matrix record's entries as an elementwise record: its outer products and maps, and an
        initial matrix's own entries, centered and independent of everything else at the matrix's scale
        (times its scale along a value axis, weight normalization's g / |V_i|, whose dependences they
        carry with no mean slope, since each entry's sign is its own)."""
        oms = [OM.of_outer(u, v) for u, v in M.outer] + list(M.oms)
        if M.name is not None:
            sc = M.nsc or {}
            tops = {ax: v.top() for ax, v in sc.items()}
            deps = ({}, {})
            for ax, v in sc.items():
                rest = M.sig + sum(t for a2, t in tops.items() if a2 != ax)
                deps[ax].update({z: (d + rest, NEG) for z, (d, _) in v.dep.items()})
            oms.append(OM(M.init_scale(), NEG, NEG, deps[0], deps[1]))
        return OM.merged(oms)

    def om_parts(self, M):
        """A matrix with no initial part as the outer maps a product distributes over, grouped by the axes along which
        they depend (OM.grouped)."""
        return OM.grouped([OM.of_outer(u, v) for u, v in M.outer] + list(M.oms))

    def had_mat(self, h):
        """An entrywise product kept for a sum (A * B with an initial matrix) that is used entrywise
        instead (Adam's square of a gradient that holds the parameter itself, weight normalization's
        radial part): its pair's entries multiplied, a square's with a mean at its scale."""
        a, b = h.outer[0]                         # (one pair: Products.mul, records.shifted)
        o = self.om_mul(self.as_om(a), self.as_om(b))
        if h.sq:
            o.rm, o.cm = max(o.rm, o.s), max(o.cm, o.s)
        return R("mat", src=(0, 1), oms=[OM.merged([o])])

    def axis_cov(self, d1, d2):
        """The covariance carried by two dependence maps along one axis (Stein, conditional)."""
        best = NEG
        for z1, (_, db1) in d1.items():
            if db1 <= NEG / 2:
                continue
            for z2, (_, db2) in d2.items():
                if db2 <= NEG / 2:
                    continue
                c = self.zcov(z1, z2)
                if c > NEG / 2:
                    best = max(best, (db1 - z1.s) + (db2 - z2.s) + c)
        return best

    def om_mul(self, a, b):
        rm = max(plus(a.rm, b.rm), self.axis_cov(a.rdep, b.rdep))
        cm = max(plus(a.cm, b.cm), self.axis_cov(a.cdep, b.cdep))
        return OM(a.s + b.s, rm, cm, _dep_product(a.rdep, b.rdep, a.s, b.s, a.rm, b.rm),
                  _dep_product(a.cdep, b.cdep, a.s, b.s, a.cm, b.cm))

    def om_matvec(self, o, c, x, E):
        """An outer map contracted along value axis c (1: columns) with x."""
        mine, other = (o.cdep, o.rdep) if c == 1 else (o.rdep, o.cdep)
        mean_c, mean_o = (o.cm, o.rm) if c == 1 else (o.rm, o.cm)
        coh = max(plus(mean_c, x.m), self.axis_cov(mine, x.dep))
        s_res = max(plus(E, coh), 0.5 * E + o.s + x.s)
        sh = s_res - o.s
        return R("vec", s_res, plus(mean_o, sh),
                 {z: (d + sh, plus(db, sh)) for z, (d, db) in other.items()}, wax=0)

    def mat_sum(self, M, axes, ax):
        """A matrix summed over one or both of its width axes: an outer term factors, an outer map
        sums coherently along an axis where its conditional mean leads, an initial matrix does not."""
        both = len(axes) == 2
        parts = []
        for u, v in M.outer:
            if both:
                su, sv = self.reduce_width(u, ax[0]).s, self.reduce_width(v, ax[1]).s
                parts.append(R("sca", su + sv, su + sv))
            else:                                 # the factor along the summed axis sums, the other is kept
                near, far = (u, v) if axes[0] == 0 else (v, u)
                parts.append(shifted(far, self.reduce_width(near, ax[axes[0]]).s))
        one = R("vec", 0.0, 0.0, wax=0)
        for o in M.oms:
            if both:
                e0 = ax[0] if o.rm >= o.s - 1e-9 else 0.5 * ax[0]
                e1 = ax[1] if o.cm >= o.s - 1e-9 else 0.5 * ax[1]
                parts.append(R("sca", o.s + e0 + e1, o.s + e0 + e1))
            else:
                parts.append(self.om_matvec(o, axes[0], one, ax[axes[0]]))     # the map against a vector of ones
        if M.name is not None:
            e = sum(ax[i] for i in axes)
            if both:                          # a fresh sum of the entries times their scalings
                parts.append(R("sca", M.init_scale() + 0.5 * e, M.init_scale() + 0.5 * e))
            else:
                # a row (or column) sum of an initial matrix is the matrix applied to the constant vector
                # 1 (weight standardization's row mean): a fresh Z-hat at sigma n^(E/2), centered
                bare = R("mat", name=M.name, sig=M.sig, src=M.src, nsc=M.nsc)
                parts.append(self.matvec(bare, axes[0], one, ax[axes[0]]))
        return joined(*parts) if parts else R("sca")

    def matmat(self, A, B, ca, cb, ax):
        """Two matrices contracted over value axes (a matrix's two scaled axes in array order; ax the exponents of A's):
        over one by matmat_one_axis, over both (a vdot) entry (i, j) of A against entry (i, j) of B, B transposed first
        where the contraction crosses their axes (einsum ij,ji): an outer term u v^T of A gives u . (B v), an initial
        matrix against itself sums its squares along each axis against the two sides' scalings there, two other
        initial matrices sum as a fresh sum, and outer maps meet outer terms and initial matrices as their products
        do."""
        if len(ca) == 1:
            return self.matmat_one_axis(A, B, ca[0], cb[0], ax)
        if len(ca) != 2:
            raise Refused("a matrix contraction without contracted axes")
        if dict(zip(ca, cb)) != {0: 0, 1: 1}:
            B = transposed(B)
        E = ax[0] + ax[1]
        parts = []
        for u, v in A.outer:                 # u along axis 0, v along axis 1
            parts.append(self.dot(u, self.matvec(B, 1, v, ax[1]), ax[0]).s)
        for p, q in (B.outer if A.name is not None else ()):
            parts.append(self.dot(p, self.matvec(A, 1, q, ax[1]), ax[0]).s)
        if A.name is not None and B.name is not None:
            if A.name == B.name and tuple(A.src) == tuple(B.src):
                # one initial matrix, aligned: its squares sum coherently along each axis, against the product of the
                # two sides' scalings there, diag(a) W . diag(b) W = sum_i a_i b_i |W_i|^2 (a dot product of a and b)
                one = R("vec", 0.0, 0.0, wax=0)
                sa, sb = A.nsc or {}, B.nsc or {}
                parts.append(A.sig + B.sig + sum(self.dot(sa.get(i, one), sb.get(i, one), ax[i]).s for i in (0, 1)))
            else:
                parts.append(A.init_scale() + B.init_scale() + 0.5 * E)
        for X, Y in ((A, B), (B, A)):
            for o in X.oms:
                for p, q in Y.outer:
                    parts.append(self.dot(p, self.om_matvec(o, 1, q, ax[1]), ax[0]).s)
                if Y.name is not None:
                    parts.append(o.s + Y.init_scale() + 0.5 * E)
        for oa in A.oms:
            for ob in B.oms:
                pr = self.om_mul(oa, ob)
                if pr.rm >= pr.s - 1e-9 and pr.cm >= pr.s - 1e-9:
                    parts.append(pr.s + E)
                elif pr.rm > NEG / 2 or pr.cm > NEG / 2:
                    parts.append(pr.s + 0.75 * E)
                else:
                    parts.append(pr.s + 0.5 * E)
        s = max(parts) if parts else NEG
        return R("sca", s, s)

    def matmat_one_axis(self, A, B, c, d, ax):
        """Two matrices contracted over one axis (c of A, d of B): an outer term passes through the other matrix,
        (u v^T) B = u (B^T v)^T, each candidate term's new factor ranked from its summands and built only if kept."""
        if A.name is not None and B.name is not None:
            raise Refused("a product of two initial matrices")
        outer = []
        for u, v in A.outer:                 # contract A's axis c: the factor on it meets B
            near, far = (v, u) if c == 1 else (u, v)
            outer.append((far, _Sum(self.matvec_parts(B, d, near, ax[c]))))
        for p, q in B.outer:
            near, far = (p, q) if d == 0 else (q, p)
            outer.append((_Sum(self.matvec_parts(A, c, near, ax[c])), far))
        kept = merged_outer(outer)
        live = lambda M: any(float(o.s) > NEG / 2 for o in M.oms)
        if not kept and ((live(A) and B.name is not None) or (live(B) and A.name is not None)):
            # an outer map against an initial matrix, which has no rule here, would read as exactly zero where its
            # entries are of the map's scale times the matrix's over a random walk (MATH.md §10); two outer maps
            # against each other (Newton-Schulz's X X^T X on a sign-like update) are read as zero, which is the
            # width limit's reading there, the cubic terms falling n^-1 below the linear one
            raise Refused("a product over one axis of an elementwise map of outer products and an initial matrix "
                          "(sign(u v^T) W, a merged low-rank update B A)")
        return R("mat", src=(0, 1), outer=[(_built(a), _built(b)) for a, b in kept])

    def outer_of(self, eqn, a, b):
        """Two vectors broadcast along different scaled axes and multiplied (jnp.outer, u[:, None] *
        v[None, :]): the outer product u v^T, as a contraction over no axis is. None when it is not that
        case."""
        if a.kind != "vec" or b.kind != "vec" or len(self.wpos(eqn.outvars[0])) != 2:
            return None
        wa, wb = self.wpos(eqn.invars[0]), self.wpos(eqn.invars[1])
        if len(wa) != 1 or len(wb) != 1 or wa == wb:
            return None
        u, v = (a, b) if wa[0] < wb[0] else (b, a)
        return R("mat", src=(0, 1), outer=[(relaid(u, 0), relaid(v, 0))])

    def times(self, eqn, a, b):
        """An entrywise product by mul, but a matrix times a vector along one of its axes (a softmax's row sums with a
        learned position in them, weight normalization's V / |V_i|) is one of two outer maps: the vector is an outer
        product with a constant along the other axis (records._added_map)."""
        m, v = (a, b) if a.kind == "mat" else (b, a)
        if m.kind != "mat" or v.kind != "vec" or not v.dep or not isinstance(v.wax, int):
            return self.mul(a, b)
        w = self.wpos(eqn.invars[0 if m is a else 1])
        if v.wax not in w or len(w) != 2:
            return self.mul(a, b)
        ax, ov = w.index(v.wax), _added_map(v, w)
        if m.name is None:
            return R("mat", src=(0, 1), oms=[self.om_mul(o, ov) for o in self.om_parts(m)])
        # an initial matrix scaled along a value axis (weight normalization's diag(g / |V_i|) V): the
        # scale is kept with the matrix and applied where it meets a vector; its outer products
        # carry it in the factor along that axis, its outer maps as one more outer factor
        v1 = relaid(v, 0)
        nsc = dict(m.nsc or {})
        nsc[ax] = self.mul(nsc[ax], v1) if ax in nsc else v1
        outer = [((self.mul(relaid(u, 0), v1), w2) if ax == 0 else (u, self.mul(relaid(w2, 0), v1)))
                 for u, w2 in m.outer]
        oms = [self.om_mul(o, ov) for o in m.oms]
        return R("mat", name=m.name, sig=m.sig, src=m.src, outer=outer, oms=oms, nsc=nsc)

    def dot(self, u, v, E):
        s = max(E + self.cov(u, v), 0.5 * E + u.s + v.s)
        return R("sca", s, s)

    def mul(self, a, b):
        for one, other in ((a, b), (b, a)):
            if one.kind == "sca" and one.one is not None and float(one.one.top()) <= NEG / 2 and other.kind != "stack":
                return other                          # times exactly 1 at every size: the same value
        for z, o in ((a, b), (b, a)):
            if z.kind == "mat" and float(z.top()) <= NEG / 2:
                # a zero matrix (a tangent that is zero): the product is zero
                return R(o.kind if o.kind == "vec" else "sca", wax=o.wax if o.kind == "vec" else None)
        if a.kind == "mat" and b.kind == "mat":
            if a.name is not None or b.name is not None:
                return R("had", outer=[(a, b)], sq=a is b)        # A * B with an initial matrix: kept for a vdot
            return R("mat", src=(0, 1), oms=[self.om_mul(x, y) for x in self.om_parts(a) for y in self.om_parts(b)])
        if a.kind == "mat" or b.kind == "mat":
            m, o = (a, b) if a.kind == "mat" else (b, a)
            if o.kind == "sca" or (o.kind == "vec" and not o.dep and o.m >= o.s):
                return shifted(m, o.s)
            if o.kind == "pred":
                # a test as 0 or 1 (an accumulator's emit flag): the matrix or zero
                return shifted(m, 0.0)
            raise Refused("an elementwise function of a matrix (Adam)")
        for x, y in ((a, b), (b, a)):
            if _det(x) or (x.kind == "sca" and not x.dep):
                return self._as_kind(shifted(y, x.s), x)
        fa, ca = _fac(a)
        fb, cb = _fac(b)
        kind = "vec" if "vec" in (a.kind, b.kind) else "sca"
        fs = fa + fb
        # a product keeps its factors so a later moment can pair one it shares with another value;
        # past MAX_FACTORS it is one record (its mean and dependences), as every variable is
        out = R(kind, a.s + b.s, self.cov(a, b), wax=a.wax if a.wax is not None else b.wax,
                factors=fs if len(fs) <= MAX_FACTORS else None, c=ca + cb if len(fs) <= MAX_FACTORS else 0.0)
        if a.par is not None or b.par is not None:
            # an entry's own Gaussians (its matrix products' and parameters', a layer's weights in a depth analysis) are
            # a fixed number of random variables: parts of the same parity under every sign flip correlate generically,
            # so the product's fully even part is a mean
            out.par = _pmul(_par(a), _par(b))
            out.m = max(out.m, out.par.get(frozenset(), NEG))
            _mean_part(out)
        out.dep = _dep_product(a.dep, b.dep, a.s, b.s, a.m, b.m)
        return out

    @staticmethod
    def _as_kind(out, other):
        """A product with a deterministic factor keeps the other factor's record, laid out along
        the deterministic one's axis when only that one has an axis (a mean vector times a scalar)."""
        return relaid(out, other.wax, "vec") if other.kind == "vec" and out.kind == "sca" else out

    def func(self, u, y=None, odd=False, even=False, transc=False):
        """phi(u). Homogeneous of degree y (scale y s), or a transcendental with a small input (scale
        s, the linear term). odd: phi(-x) = -phi(x), so a mean-zero input gives a mean-zero output.
        even: phi(-x) = phi(x), so phi' is odd and its mean is only the one it takes on an input with a mean
        (records.phi). A matrix's entries by the same rules (OM.func)."""
        if u.kind == "mat":
            return R("mat", src=(0, 1), oms=[self.as_om(u).func(y=y, odd=odd, even=even, transc=transc)])
        if u.s <= NEG / 2:
            return R(u.kind, wax=u.wax)
        s, m, dep = phi(u.s, u.m, u.dep, y, odd, even, transc)
        out = R(u.kind, s, m, dep, wax=u.wax)
        if u.par is not None:
            # a transcendental of a small input is its Taylor series at 0, each power of u's parts at their own sizes
            # against its scale of 1 (cos(a x + a), a small: a^2 x odd in x); any other function relative to its input
            small = transc and float(u.s) < -1e-9
            out.par = _pfunc(u.par, 0.0 if small else u.s, 0.0 if small else s, odd, even=even)
            out.m = out.par.get(frozenset(), NEG)        # the part even under every sign flip
        return out

    def apply_max(self, ins, op="max"):
        a, b = ins
        plain = lambda r: r.kind == "sca" and not r.dep
        if plain(a) and not plain(b):
            a, b = b, a                              # the bound first, max(c, x) (jnp.clip's order)
        u = a
        if a.kind == "sca" and a.s <= NEG / 2:
            u = b
        elif not plain(b) and "mat" not in (a.kind, b.kind):
            u = either(a, b)                         # a bound that is no plain scalar (AMSGrad's max(v_hat, v)): both
        out = self.func(u, y=1.0)                    # relu: a mean, and a slope with a mean
        if u is a and plain(b) and b.s > NEG / 2 and not b.small and out.kind in ("vec", "sca"):
            # a bound c against the value x, max(x, c) = c + relu(x - c) and min(x, c) = c - relu(c - x): where one of
            # the two leads, by scale or by sign, the output is that one. A bound above the value's scale is the output
            # on the side the operation takes it (a floor above zero, a ceiling below zero) and leaves the value on the
            # other. A value with a mean at its scale is taken positive, so that it is the maximum and the bound the
            # minimum against a bound below zero or below its scale (min(x, 1) of a large x caps it at 1). A value or a
            # bound whose sign the program fixes (a literal) has that sign, a bound written as the negation of a value
            # that cannot be negative (-c of a hyperparameter c) is below zero, any other bound is taken positive (-min
            # v of a centered v), and a small safeguard (max(x, 1e-8)) is taken in its limit, zero, as the ReLU reads it
            neg = b.val < 0 if b.val is not None else b.neg_of is not None and b.neg_of.nonneg
            sign = (1 if u.val > 0 else -1) if u.val else (1 if u.nonneg or u.m >= u.s - 1e-9 else 0)
            lead = None
            if b.s > u.s + 1e-9:
                lead = b if (op == "max") != neg else u
            elif sign and ((sign > 0) == neg or b.s < u.s - 1e-9):
                lead = u if (op == "max") == (sign > 0) else b
            if lead is b:
                o = _alias(self._as_kind(b, out))
                if b.s <= u.s + 1e-9 and u.val is None:
                    # the bound where a value taken positive passes it, which may not be every entry (a ReLU's output
                    # is zero in half of them): none of the literal's exact facts
                    o.one = o.val = o.neg_of = None
                return [o]
            if lead is u and sign <= 0:
                # a centered value below a bound it never reaches, or a negative one
                return [_alias(u)]
        return [out]

    def had_rowsum(self, A, B, k, E):
        """The sum over value axis k of A * B, two matrices entrywise (a row norm |W_i|^2 = sum_j W_ij^2),
        term by term: the initial matrices' own part (n sigma^2, a mean when A and B are one matrix),
        an initial matrix against an outer product, u_i (W0 v)_i, two outer products, u_i u'_i (v . v'),
        an outer map against an outer product, u_i (O v)_i, an initial matrix against an outer map (a
        fresh sum unless the map's columns follow the matrix), and two outer maps, the row sum of their
        product. An initial matrix's scale along the kept axis multiplies its terms, and one along the
        summed axis (a column norm's reciprocal, W = V / |V_:j|) multiplies its entries under the sum:
        it moves onto the partner, u_i (V (a v))_i, or into the sum of the initial matrices' own part."""
        kept = 1 - k
        sc = lambda M, r: self.mul(M.nsc[kept], r) if (M.name is not None and M.nsc and kept in M.nsc) else r
        ks = lambda M: (M.nsc or {}).get(k) if M.name is not None else None
        one = R("vec", 0.0, 0.0, wax=0)
        parts = []
        if A.name is not None and B.name is not None:
            a, b = ks(A), ks(B)
            ab = self.mul(a, b) if (a is not None and b is not None) else (a if a is not None else b)
            if A.name == B.name and tuple(A.src or ()) == tuple(B.src or ()):
                # one matrix entry by entry (not against its own transpose, sum_j W_ij W_ji, a fresh sum)
                if ab is None:
                    s = E + A.sig + B.sig
                    r = R("vec", s, s, {}, wax=0)
                else:
                    # sum_j a_j b_j V_ij^2: the square's mean times the scales', coherent where they have one
                    coh = plus(E + A.sig + B.sig, ab.m)
                    inc = 0.5 * E + A.sig + B.sig + ab.s
                    s = max(coh, inc)
                    r = R("vec", s, s, {}, wax=0) if coh >= inc - 1e-9 else R("vec", s, NEG, {Z(s): (s, s)}, wax=0)
            else:
                s = 0.5 * E + A.sig + B.sig + (ab.s if ab is not None else 0.0)
                r = R("vec", s, NEG, {Z(s): (s, s)}, wax=0)
            parts.append(sc(A, sc(B, r)))
        split = lambda o: o[::-1] if k == 1 else o      # (near: along the summed axis, far: kept)
        for M, N in ((A, B), (B, A)):
            if M.name is not None:
                a = ks(M)
                for near, far in map(split, N.outer):
                    if a is not None:
                        near = self.mul(near, relaid(a, near.wax) if near.kind == "vec" else a)
                    parts.append(self.mul(far, sc(M, self.atom_matvec(M, k, near, E))))
                for o in N.oms:
                    # a fresh sum of the initial matrix against the map's columns
                    s = 0.5 * E + M.sig + o.s + (a.s if a is not None else 0.0)
                    parts.append(sc(M, R("vec", s, NEG, {Z(s): (s, s)}, wax=0)))
            for o in M.oms:
                for near, far in map(split, N.outer):
                    parts.append(self.mul(far, self.om_matvec(o, k, near, E)))
        for n1, f1 in map(split, A.outer):
            for n2, f2 in map(split, B.outer):
                parts.append(shifted(self.mul(f1, f2), self.dot(n1, n2, E).s))
        for o1 in A.oms:
            for o2 in B.oms:
                parts.append(self.om_matvec(self.om_mul(o1, o2), k, one, E))
        return joined(*parts) if parts else R("vec", wax=0)

    def reduce_width(self, u, E):
        s = summed(E, u.m, u.s)
        return R("sca", s, s)

    def shrink_sum(self, r, E, out_wax):
        """A sum over a shrinking axis (a batch B -> 0, E < 0): the mean part adds E, the fluctuation E/2 and
        leads; it stays centered in the samples (fresh at every step). A value the program fixes (a constant mask, a
        literal) is the same in every sample, so its sum is the mean part alone, at its record's mean: a mask
        of ones sums to B, a one-hot mask to 1, and a mean under a mask of ones, sum(m l) / sum(m), divides by B as
        jnp.mean does. Integer data (token ids, labels) depend on no Gaussian yet differ from sample to sample, so a
        value the program computes keeps its fluctuation."""
        wax = out_wax if out_wax is not None else (r.wax if r.wax == "slot" else None)
        m = plus(E, r.m)
        fixed = not r.dep and (r.val is not None or r.uid in self.concrete)
        fluct = NEG if fixed else 0.5 * E + r.s
        out = R("vec" if wax is not None else "sca", max(m, fluct), m,
                {z: (d + 0.5 * E, plus(db, E)) for z, (d, db) in r.dep.items()}, wax=wax)
        if MODE.parity:
            # the samples are drawn afresh at every step: the mean is even under every sign flip, and the fluctuation,
            # odd in the samples, sums incoherently over a loop of steps and is no mean, whatever its parity under the
            # weights' flips
            out.par = {frozenset(): m} if m > NEG / 2 else {}
            if fluct > NEG / 2 and self.data_source is not None:
                out.par[frozenset([self.data_source])] = fluct
            elif fluct > NEG / 2:
                out.par[frozenset()] = max(out.par.get(frozenset(), NEG), fluct)
            out.m = out.par.get(frozenset(), NEG)
        return out
