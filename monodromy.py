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

Coefficients may be algebraic numbers (see `algebraic`). Each one is an exact element of
Q(alpha_1, ..., alpha_m), where alpha_i is the root of a rational polynomial nearest a given
approximation. The tracker only ever uses Arb balls that contain the exact coefficients, so the
argument above is unchanged.
"""
from __future__ import annotations

import cmath
import itertools
import json
import math
import numbers
import os
from fractions import Fraction
from typing import Optional, Sequence, Union

import flint
import sympy
from flint import acb, acb_poly, arb, fmpq, fmpq_poly
from sympy.combinatorics import Permutation, PermutationGroup

# Input types. Coefficients must be exact: a float is rejected with a TypeError.
#   RationalLike  an exact rational: int, Fraction, flint.fmpq, sympy.Rational, or a string such as '-3/7'.
#   ComplexLike   an approximate complex number: int, float or complex (an Algebraic is also accepted where
#                 noted, and is then replaced by a 53-bit approximation).
#   PolyQ         a univariate polynomial in Q[y]: a flint.fmpq_poly, a sequence of RationalLike
#                 coefficients with the constant term first, or a string in one variable such as 'y^3 - y - 1'.
RationalLike = Union[int, Fraction, fmpq, sympy.Rational, str]
ComplexLike = Union[int, float, complex]
PolyQ = Union[fmpq_poly, Sequence[RationalLike], str]


def _qpoly(poly: PolyQ) -> fmpq_poly:
    """fmpq_poly from an fmpq_poly, a coefficient list (constant term first) or a string in one variable."""
    if isinstance(poly, fmpq_poly):
        return poly
    if isinstance(poly, str):
        p = sympy.Poly(sympy.sympify(poly))
        if len(p.gens) > 1 or not p.domain.is_QQ and not p.domain.is_ZZ:
            raise ValueError('expected a polynomial in one variable with rational coefficients: %r' % poly)
        poly = p.all_coeffs()[::-1]
    return fmpq_poly([_fmpq(c) for c in poly])


def _fmpq(c: RationalLike) -> fmpq:
    """fmpq from an exact rational (RationalLike). Floats and other inexact numbers raise TypeError."""
    if isinstance(c, fmpq):
        return c
    if isinstance(c, (str, sympy.Rational)):
        c = Fraction(str(c).strip())
    elif isinstance(c, numbers.Rational):
        c = Fraction(c)
    else:
        raise TypeError('expected an exact rational (int, Fraction, fmpq, sympy.Rational or str '
                        "such as '3/7'), got %s %r" % (type(c).__name__, c))
    return fmpq(c.numerator, c.denominator)


def _isolate(g, prec):
    """Balls of radius about 2^-prec, each containing exactly one root of the squarefree fmpq_poly g."""
    if g.degree() == 1:
        return [acb(-g[0] / g[1])]
    return acb_poly(g).roots(tol=arb(2)**(-prec), maxprec=8 * prec)


class _Root:
    """One root of an irreducible polynomial m in Q[y], identified by a ball that isolates it."""

    def __init__(self, m, ball):
        self.m, self.ball, self._cache = m, ball, {}

    def enclosure(self):
        """A ball containing the root, of radius about 2^-prec at the current flint.ctx.prec."""
        prec = flint.ctx.prec
        if prec not in self._cache:
            near = [z for z in _isolate(self.m, prec) if z.overlaps(self.ball)]
            if len(near) != 1:
                raise RuntimeError('lost track of a root of %s' % self.m)
            self._cache[prec] = near[0]
        return self._cache[prec]

    def minpoly(self, y):
        """The minimal polynomial as a sympy expression in y."""
        return sum(sympy.Rational(int(c.p), int(c.q)) * y**k for k, c in enumerate(self.m.coeffs()))


class Algebraic:
    """An exact algebraic number: a polynomial with rational coefficients in finitely many generators,
    each a root of a polynomial in Q[y] (made with `algebraic`). Supports +, -, * and nonnegative int
    powers, with each other and with RationalLike values, and division by nonzero RationalLike values.
    Build one with `algebraic` rather than calling the constructor.

    `expr` is a sympy expression in the generators' symbols and `gens` maps each symbol to its _Root."""

    def __init__(self, expr, gens=None):
        self.gens = dict(gens or {})
        expr = sympy.expand(sympy.sympify(expr))
        for s, root in self.gens.items():                  # reduce modulo the minimal polynomials
            expr = sympy.Poly(expr, s).rem(sympy.Poly(root.minpoly(s), s)).as_expr()
        self.expr = sympy.expand(expr)
        self.gens = {s: r for s, r in self.gens.items() if s in self.expr.free_symbols}
        self._cache, self._zero = {}, None

    @staticmethod
    def _coerce(other: Coefficient) -> Algebraic:
        if isinstance(other, Algebraic):
            return other
        c = _fmpq(other)
        return Algebraic(sympy.Rational(int(c.p), int(c.q)))

    def _op(self, other, fn):
        other = self._coerce(other)
        return Algebraic(fn(self.expr, other.expr), {**self.gens, **other.gens})

    def __add__(self, other): return self._op(other, lambda a, b: a + b)
    def __radd__(self, other): return self._op(other, lambda a, b: b + a)
    def __sub__(self, other): return self._op(other, lambda a, b: a - b)
    def __rsub__(self, other): return self._op(other, lambda a, b: b - a)
    def __mul__(self, other): return self._op(other, lambda a, b: a * b)
    def __rmul__(self, other): return self._op(other, lambda a, b: b * a)
    def __neg__(self): return Algebraic(-self.expr, self.gens)

    def __truediv__(self, other):
        if isinstance(other, Algebraic):
            if other.gens:
                raise TypeError('only division by rationals is supported')
            other = other.expr
        c = _fmpq(other)
        return Algebraic(self.expr / sympy.Rational(int(c.p), int(c.q)), self.gens)

    def __pow__(self, k):
        if not isinstance(k, int) or k < 0:
            raise TypeError('only nonnegative integer powers are supported')
        return Algebraic(self.expr**k, self.gens)

    def __repr__(self):
        return 'Algebraic(%s ~ %s)' % (self.expr, complex(self))

    def __complex__(self):
        old = flint.ctx.prec
        try:
            flint.ctx.prec = 64
            return complex(self.enclosure().mid())
        finally:
            flint.ctx.prec = old

    def is_rational(self) -> bool:
        return not self.gens

    def enclosure(self) -> acb:
        """An acb ball containing the number, computed at the current flint.ctx.prec."""
        prec = flint.ctx.prec
        if prec not in self._cache:
            syms = list(self.gens)
            if not syms:
                val = acb(_fmpq(self.expr))
            else:
                pts = [self.gens[s].enclosure() for s in syms]
                val = acb(0)
                for exps, c in sympy.Poly(self.expr, *syms).terms():
                    term = acb(_fmpq(c))
                    for z, e in zip(pts, exps):
                        term *= z**e
                    val += term
            self._cache[prec] = val
        return self._cache[prec]

    def is_zero(self) -> bool:
        """Exact zero test. The value is a root of R(z) = res(m_1, ... res(m_k, z - expr)), so it is zero iff
        its ball is closer to 0 than any nonzero root of R (bounded below by Cauchy's bound)."""
        if self._zero is None:
            self._zero = self._decide_zero()
        return self._zero

    def _decide_zero(self):
        if self.expr == 0:
            return True
        if not self.gens:
            return False
        old = flint.ctx.prec
        try:
            flint.ctx.prec = 64
            if not self.enclosure().contains(acb(0)):
                return False
            z = sympy.Dummy('z')
            R = z - self.expr
            for s, root in self.gens.items():
                R = sympy.resultant(root.minpoly(s), R, s)
            R = _qpoly(sympy.Poly(R, z).all_coeffs()[::-1])
            k = next(i for i, c in enumerate(R.coeffs()) if c != 0)
            if k == 0:
                return False
            S = R.coeffs()[k:]
            bound = arb(1) / (1 + max([abs(c / S[0]) for c in S[1:]] + [fmpq(0)]))
            prec = 64
            while prec <= 2**16:
                flint.ctx.prec = prec
                val = self.enclosure()
                if not val.contains(acb(0)):
                    return False
                if abs(val) < bound:
                    return True
                prec *= 2
            raise RuntimeError('zero test did not terminate for %s' % self.expr)
        finally:
            flint.ctx.prec = old


# A coefficient of f: exact rational or exact algebraic.
Coefficient = Union[RationalLike, Algebraic]
# The polynomial f(x, t) = sum_k C_k(x) t^k as [C_0, C_1, ...], returned by poly_from_terms and load_json.
# If every coefficient is rational, each C_k is an fmpq_poly in x; otherwise each C_k is a list of
# Algebraic, constant term first.
Bivariate = Union[list[fmpq_poly], list[list[Algebraic]]]
# A permutation of {0, ..., n-1} as its list of images: sigma[i] is the image of i.
Perm = list[int]

_names = itertools.count()


def algebraic(poly: PolyQ, approx: ComplexLike, name: Optional[str] = None) -> Algebraic:
    """The root of `poly` nearest to the complex number `approx`, as an exact Algebraic.

    poly:   PolyQ, a nonzero polynomial with rational coefficients: an fmpq_poly, a sequence of
            RationalLike (constant term first), or a string in one variable such as 'y^3 - y - 1'.
            It need not be irreducible or squarefree.
    approx: ComplexLike (int, float or complex), only used to select the root.
    name:   optional str, used when printing.

    The nearest root is certified in ball arithmetic; a ValueError is raised if two roots are (nearly)
    equally close to approx."""
    p = _qpoly(poly)
    if p.degree() < 1:
        raise ValueError('polynomial must have positive degree')
    factors = [g / g[g.degree()] for g, _ in p.factor()[1]]   # distinct monic irreducibles
    old, prec = flint.ctx.prec, 64
    try:
        while prec <= 2**12:
            flint.ctx.prec = prec
            cands = [(g, z) for g in factors for z in _isolate(g, prec)]
            d = [abs(z - acb(complex(approx))) for _, z in cands]
            best = [k for k in range(len(d)) if all(d[k] < d[l] for l in range(len(d)) if l != k)]
            if best:
                g, z = cands[best[0]]
                s = sympy.Dummy(name or 'a%d' % next(_names))
                return Algebraic(s, {s: _Root(g, z)})
            prec *= 2
    finally:
        flint.ctx.prec = old
    raise ValueError('no root of %s is strictly nearest to %s' % (p, approx))


def poly_from_terms(terms: dict[tuple[int, int], Coefficient]) -> Bivariate:
    """Return f as [C_0, C_1, ...] with f = sum_k C_k(x) t^k.

    terms:  dict mapping (i, j), a pair of nonnegative ints, to the coefficient of x^i t^j. Each
            coefficient is RationalLike (int, Fraction, fmpq, sympy.Rational or a str like '3/7') or
            Algebraic. Floats are rejected.

    Returns a Bivariate. If all coefficients are rational, each C_k is an fmpq_poly. Otherwise each C_k is
    a list of Algebraic coefficients (constant term first) with no exactly-zero entry at the top."""
    alg = any(isinstance(c, Algebraic) and not c.is_rational() for c in terms.values())
    rows = [[0] * (1 + max(i for i, _ in terms)) for _ in range(1 + max(j for _, j in terms))]
    for (i, j), c in terms.items():
        if alg:
            rows[j][i] = Algebraic._coerce(c)
        else:
            rows[j][i] = _fmpq(c.expr if isinstance(c, Algebraic) else c)
    if not alg:
        return [fmpq_poly(row) for row in rows]
    rows = [[Algebraic._coerce(c) for c in row] for row in rows]
    for row in rows:
        while row and row[-1].is_zero():
            row.pop()
    return rows


def load_json(path: Union[str, os.PathLike]) -> Bivariate:
    """Read f from the JSON file at `path` (str or path-like) and return it as a Bivariate.

    The file holds {"coefficients": {"i,j": c, ...}}, where i is the exponent of x and j that of t, and
    each c is an exact rational: a string such as "-3/7" or a JSON integer.

    Optionally, "generators": {"a": {"polynomial": "a^2 - 2", "approx": [1.4, 0]}, ...} names algebraic
    numbers (see `algebraic`). "polynomial" is a string in one variable or a list of rationals (strings or
    integers, constant term first); "approx" is a number or [re, im]. Coefficients may then be strings
    that are polynomials in the generators with rational coefficients, such as "1/2 + 3*a"."""
    with open(path) as fh:
        data = json.load(fh)
    gens = {}
    for name, g in data.get('generators', {}).items():
        approx = complex(*g['approx']) if isinstance(g['approx'], list) else complex(g['approx'])
        gens[name] = algebraic(g['polynomial'], approx, name)
    names = {name: a.expr for name, a in gens.items()}
    all_gens = {s: r for a in gens.values() for s, r in a.gens.items()}

    def coeff(v):
        if not gens:
            return v
        return Algebraic(sympy.sympify(str(v), locals=names), all_gens)
    return poly_from_terms({tuple(map(int, k.split(','))): coeff(v) for k, v in data['coefficients'].items()})


def _is_rational(f):
    return all(isinstance(C, fmpq_poly) for C in f)


def _degree(C):
    return C.degree() if isinstance(C, fmpq_poly) else len(C) - 1


def _acb_poly(C):
    """C as an acb_poly at the current precision, with balls containing the exact coefficients."""
    if isinstance(C, fmpq_poly):
        return acb_poly(C)
    return acb_poly([c.enclosure() for c in C])


def branch_points(f: Bivariate) -> list[complex]:
    """Roots of disc_x(f) * lc_x(f): a finite set containing every finite branch point.

    f is a Bivariate (from poly_from_terms or load_json). Returns a list of complex numbers (53-bit
    approximations of the roots).

    It may also contain points that are not branched, such as nodes; their loops are trivial.
    With algebraic coefficients, g = disc_x(f) * lc_x(f) has coefficients in Q(alpha_1, ...). Its roots are
    among those of the norm N = res(m_1, ... res(m_k, g)) in Q[t]; a root of N is dropped only when ball
    arithmetic proves g does not vanish there, so the returned set still contains every root of g."""
    x, t = sympy.symbols('x t')
    if _is_rational(f):
        F = sum(sympy.Rational(int(c.p), int(c.q)) * x**i * t**k
                for k, C in enumerate(f) for i, c in enumerate(C.coeffs()))
        g = sympy.Poly(sympy.discriminant(F, x) * sympy.LC(F, x), t).all_coeffs()[::-1]
        g = fmpq_poly([fmpq(int(c.p), int(c.q)) for c in g])
        return [complex(z) for z, _ in g.complex_roots()]

    gens = {s: r for C in f for c in C for s, r in c.gens.items()}
    F = sum(c.expr * x**i * t**k for k, C in enumerate(f) for i, c in enumerate(C))
    g = Algebraic(sympy.discriminant(F, x) * sympy.LC(sympy.Poly(F, x)), gens)
    N = g.expr
    for s, root in g.gens.items():
        N = sympy.resultant(root.minpoly(s), N, s)
    N = sympy.Poly(N, t)
    if N.is_zero:
        raise RuntimeError('the norm of disc_x(f) * lc_x(f) vanishes; pass the punctures explicitly')
    N = _qpoly(N.all_coeffs()[::-1])
    syms = list(g.gens)
    terms = sympy.Poly(g.expr, t, *syms).terms()
    old, out = flint.ctx.prec, []
    try:
        for h, _ in N.factor()[1]:
            flint.ctx.prec = 64
            for z in _isolate(h, 64):
                rho = _Root(h, z)
                prec = 64
                while prec <= 1024:      # keep rho unless g(rho) != 0 is proven
                    flint.ctx.prec = prec
                    pts = [rho.enclosure()] + [g.gens[s].enclosure() for s in syms]
                    val = acb(0)
                    for exps, c in terms:
                        term = acb(_fmpq(c))
                        for p, e in zip(pts, exps):
                            term *= p**e
                        val += term
                    if not val.contains(acb(0)):
                        break
                    prec *= 2
                else:
                    flint.ctx.prec = 64
                    out.append(complex(rho.enclosure().mid()))
    finally:
        flint.ctx.prec = old
    return out


class Cover:
    """The cover f(x, t) = 0 over the t-line, with f = sum_k C_k(x) t^k.

    f is a Bivariate: each C_k is an fmpq_poly or a list of Algebraic coefficients (see poly_from_terms).
    prec is the initial working precision in bits (int)."""

    def __init__(self, f: Bivariate, prec: int = 64):
        self.C, self.prec, self.steps = f, prec, 0
        self.n = max(_degree(c) for c in f)

    def taylor(self, t):
        """[D_0, D_1, ...] (acb_poly in x) with f(x, t + s) = sum_j D_j(x) s^j."""
        flint.ctx.prec = self.prec
        C, t = [_acb_poly(c) for c in self.C], acb(t)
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


def lasso(b: complex, p: complex, r: float, m: int = 16) -> list[complex]:
    """Polygon: b to the circle |t - p| = r, once around it counterclockwise (m sides), back to b."""
    e = r * (b - p) / abs(b - p)
    circle = [p + e * cmath.exp(2j * math.pi * k / m) for k in range(m)]
    return [b] + circle + [circle[0], b]


def monodromy(f: Bivariate, base: Union[ComplexLike, Algebraic],
              punctures: Sequence[Union[ComplexLike, Algebraic]], prec: int = 64) -> list[Perm]:
    """Return one permutation per puncture p: the action of the lasso around p, based at `base`.

    f:          Bivariate, from poly_from_terms or load_json; squarefree in x.
    base:       ComplexLike or Algebraic, a point that is not a branch point.
    punctures:  sequence of ComplexLike or Algebraic, containing every finite branch point.
    prec:       initial working precision in bits (int); it is raised automatically when needed.

    Returns a list of Perm (lists of ints), one per puncture, in the order given.
    sigma[i] = k means root i of f(x, base) continues to root k (roots in Arb's order).
    The circle around p has radius 1/3 of the distance from p to the nearest other puncture
    or to the base, so it encloses no other puncture."""
    base, punctures = complex(base), [complex(p) for p in punctures]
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


def monodromy_group(perms: Sequence[Perm]) -> PermutationGroup:
    """The sympy PermutationGroup generated by the local monodromy permutations (each a Perm)."""
    return PermutationGroup([Permutation(s) for s in perms])


def cycle_type(sigma: Perm) -> list[int]:
    """Cycle lengths of a permutation given as an image list (Perm), in decreasing order."""
    seen, out = set(), []
    for i in range(len(sigma)):
        length, j = 0, i
        while j not in seen:
            seen.add(j)
            j, length = sigma[j], length + 1
        if length:
            out.append(length)
    return sorted(out, reverse=True)
