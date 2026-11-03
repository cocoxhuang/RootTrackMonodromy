"""Geometric monodromy groups by certified root tracking.

A squarefree polynomial f(x, t) in Q[t][x] of degree n in x defines a degree-n
cover of the t-line. Fix a base point b and a finite set S of punctures that
contains every finite branch point. For each p in S, continue the n roots of
f(x, b) along a lasso: straight from b to a small circle around p, once around
it counterclockwise, and straight back. The roots come back permuted. The lassos
form a free basis of pi_1(C - S, b), so these permutations generate the
geometric monodromy group Gal(f / C(t)), a subgroup of S_n.

Certified step (Rouche's theorem). At t0, Arb isolates the roots rho_l of
f0 = f(., t0) in balls B(c_l, r_l). Write f(x, t0 + s) = sum_j D_j(x) s^j.
Partial fractions give

    D_j / f0 = q_j + sum_l w_jl / (x - rho_l),   w_jl = D_j(rho_l) / f0'(rho_l),

where q_j = lc_x(D_j) / lc_x(f0). On the circle |x - c_i| = R_i we have
|x - rho_i| >= R_i - r_i and |x - rho_l| >= |c_i - c_l| - R_i - r_l = delta_il.
So for |s| <= h,

    |f(x, t0 + s) - f0(x)| / |f0(x)| <= sum_{j>=1} h^j (|q_j| + sum_l |w_jl| / delta_il) = Phi_i(h).

If Phi_i(h) < 1, Rouche's theorem says f(., t) has exactly one root in
|x - c_i| < R_i for every |t - t0| <= h. That root is the continuation of rho_i.
We take R_i to be half the distance from c_i to the nearest other centre, choose
h with Phi_i(h) < 1 for all i (checked in ball arithmetic), step to some t1 with
|t1 - t0| < h, isolate the roots at t1, and label each one by the disc it lies in.
"""
import cmath
import json
import math
from fractions import Fraction

import flint
import sympy
from flint import acb, acb_poly, arb, fmpq, fmpq_poly
from sympy.combinatorics import Permutation, PermutationGroup


def poly_from_terms(terms):
    """Return f as [C_0, C_1, ...] (fmpq_poly in x) with f = sum_k C_k(x) t^k.

    `terms` maps (i, j) to the coefficient of x^i t^j (int, Fraction or str)."""
    rows = [[0] * (1 + max(i for i, _ in terms)) for _ in range(1 + max(j for _, j in terms))]
    for (i, j), c in terms.items():
        c = Fraction(c)
        rows[j][i] = fmpq(c.numerator, c.denominator)
    return [fmpq_poly(row) for row in rows]


def load_json(path):
    """Read {"coefficients": {"i,j": "p/q", ...}}, where i is the exponent of x and j that of t."""
    with open(path) as fh:
        coeffs = json.load(fh)['coefficients']
    return poly_from_terms({tuple(map(int, k.split(','))): v for k, v in coeffs.items()})


def branch_points(f):
    """Roots of disc_x(f) * lc_x(f): a finite set containing every finite branch point.

    It may also contain points that are not branched, such as nodes; their loops are trivial."""
    x, t = sympy.symbols('x t')
    F = sum(sympy.Rational(int(c.p), int(c.q)) * x**i * t**k
            for k, C in enumerate(f) for i, c in enumerate(C.coeffs()))
    g = sympy.Poly(sympy.discriminant(F, x) * sympy.LC(F, x), t).all_coeffs()[::-1]
    g = fmpq_poly([fmpq(int(c.p), int(c.q)) for c in g])
    return [complex(z) for z, _ in g.complex_roots()]


class Cover:
    """The cover f(x, t) = 0 over the t-line, with f = sum_k C_k(x) t^k."""

    def __init__(self, f, prec=64):
        self.C, self.prec, self.steps = f, prec, 0
        self.n = max(c.degree() for c in f)

    def taylor(self, t):
        """[D_0, D_1, ...] (acb_poly in x) with f(x, t + s) = sum_j D_j(x) s^j."""
        flint.ctx.prec = self.prec
        C, t = [acb_poly(c) for c in self.C], acb(t)
        return [sum((C[k] * (math.comb(k, j) * t**(k - j)) for k in range(j, len(C))), acb_poly(0))
                for j in range(len(C))]

    def roots(self, t):
        """n balls, each containing exactly one root of f(x, t). Doubles the precision until Arb succeeds."""
        while self.prec <= 2**15:
            try:
                rts = self.taylor(t)[0].roots(tol=arb(2)**(-self.prec // 2), maxprec=4 * self.prec)
            except ValueError:
                self.prec *= 2
                continue
            if len(rts) != self.n:
                raise RuntimeError('leading coefficient vanishes at t = %s' % t)
            return rts
        raise RuntimeError('root isolation failed at t = %s' % t)

    def certified_step(self, t, rts, hmax):
        """Return (h, discs) with h <= hmax. For every |s| <= h, disc i = (c_i, R_i) contains exactly
        one root of f(x, t + s), namely the continuation of rts[i]. See the module docstring."""
        D = self.taylor(t)
        n, df = self.n, D[0].derivative()
        dfr = [df(z) for z in rts]
        w = [[abs(Dj(z) / d) for z, d in zip(rts, dfr)] for Dj in D[1:]]
        q = [abs(Dj[n] / D[0][n]) for Dj in D[1:]]
        c, r = [acb(z.mid()) for z in rts], [z.rad() for z in rts]
        discs, Phi = [], []
        for i in range(n):
            dist = [abs(c[i] - c[l]) for l in range(n)]
            R = arb(min(float(dist[l]) for l in range(n) if l != i) / 2)
            delta = [R - r[i] if l == i else dist[l] - R - r[l] for l in range(n)]
            if not all(d > 0 for d in delta):
                raise RuntimeError('root balls too large at t = %s' % t)
            inv = [1 / d for d in delta]
            Phi.append([qj + sum(a * b for a, b in zip(wj, inv)) for qj, wj in zip(q, w)])
            discs.append((c[i], R))

        def ok(h):
            return all(sum(a * h**(j + 1) for j, a in enumerate(P)) < 1 for P in Phi)
        h = hmax
        while not ok(arb(h)):
            h /= 2
            if h < 1e-30:
                raise RuntimeError('step size underflow at t = %s (branch point on the path?)' % t)
        return h, discs

    @staticmethod
    def match(new, discs):
        """Reorder the balls `new` so that new[i] lies inside discs[i]."""
        idx = []
        for c, R in discs:
            inside = [k for k, z in enumerate(new) if abs(z - c) < R]
            if len(inside) != 1:
                raise RuntimeError('root matching failed')
            idx += inside
        if len(set(idx)) != len(new):
            raise RuntimeError('root matching failed')
        return [new[k] for k in idx]

    def track(self, path, rts):
        """Continue the roots rts at path[0] along the polygon `path`. Returns the roots at
        path[-1], where entry i is the continuation of rts[i]."""
        for a, b in zip(path, path[1:]):
            t = a
            while t != b:
                d = abs(b - t)
                h, discs = self.certified_step(t, rts, 2 * d)
                t1 = b if h > d else t + 0.9 * h * (b - t) / d
                if not abs(acb(t1) - acb(t)) < h:      # rigorous: t1 is in the certified disc
                    raise RuntimeError('step check failed at t = %s' % t)
                rts = self.match(self.roots(t1), discs)
                t = t1
                self.steps += 1
        return rts


def lasso(b, p, r, m=16):
    """Polygon: b to the circle |t - p| = r, once around it counterclockwise (m sides), back to b."""
    e = r * (b - p) / abs(b - p)
    circle = [p + e * cmath.exp(2j * math.pi * k / m) for k in range(m)]
    return [b] + circle + [circle[0], b]


def monodromy(f, base, punctures, prec=64):
    """Return one permutation per puncture p: the action of the lasso around p, based at `base`.

    sigma[i] = k means root i of f(x, base) continues to root k (roots in Arb's order).
    The circle around p has radius 1/3 of the distance from p to the nearest other puncture
    or to the base, so it encloses no other puncture."""
    X = Cover(f, prec)
    start = X.roots(base)
    perms = []
    for p in punctures:
        r = min([abs(p - q) for q in punctures if q != p] + [abs(p - base)]) / 3
        end = X.track(lasso(base, p, r), start)
        sigma = [[k for k, z in enumerate(start) if z.overlaps(e)] for e in end]
        if any(len(s) != 1 for s in sigma):
            raise RuntimeError('closing match failed')
        perms.append([s[0] for s in sigma])
    return perms


def monodromy_group(perms):
    """The permutation group generated by the local monodromy permutations."""
    return PermutationGroup([Permutation(s) for s in perms])


def cycle_type(sigma):
    """Cycle lengths of a permutation given as an image list, in decreasing order."""
    seen, out = set(), []
    for i in range(len(sigma)):
        length, j = 0, i
        while j not in seen:
            seen.add(j)
            j, length = sigma[j], length + 1
        if length:
            out.append(length)
    return sorted(out, reverse=True)
