"""Certify that every root of N is a node of the PSU3(4) cover (tests/data/psu34-family-Qt.m).

F(X, t) = G(X, s) with s = t^2, where G is in Z[s][X], monic of degree 65 in X and degree 10 in s.
Write D(s) = Res_X(G, G_X) = +-disc_X G. The claim is

    D = c s^30 Q(s)^32 N(s)^2,   Q the quadratic below, N squarefree of degree 297, gcd(N, s Q) = 1,

and at every root s0 of N the curve G = 0 has an ordinary node and no ramification. Then the finite
branch points in the t-line are among t = 0 and the four roots of Q(t^2), the punctures of test_psu34.

Steps:

1. D exactly. D is the determinant of the 129 x 129 Sylvester matrix of G and G_X, whose entries are
   polynomials in s. For |s| = 1 an entry is at most the l1-norm of its coefficients, so by Hadamard
   |D(s)| <= prod_rows (sum_j ||S_ij||_1^2)^(1/2) = B, and by Cauchy every coefficient of D is at most
   B in absolute value. G is monic and G_X has leading coefficient 65, so for p > 65 the Sylvester
   matrix reduces to the one of G mod p and D mod p = Res_X(G mod p, G_X mod p). Computing this for
   primes with product > 2B and using CRT with symmetric residues gives D exactly.

2. Factorisation over Z. Check that s^30 and Q^32 divide D exactly, and that the cofactor M equals
   (content) * (+-N^2) for an integer polynomial N (an exact square root).

3. One good prime p: p does not divide lc(N) or lc(Q), and mod p, N is squarefree and coprime to s Q.
   Reductions that preserve the degree cannot create a common factor that is absent mod p, so over Q,
   N is squarefree and coprime to s Q. Hence ord_{s0} D = 2 at each root s0 of N.

4. Fibres. For each irreducible factor h of N mod p, work in F_p[s]/(h) and check that
   deg gcd(G, G_X) = 1, i.e. G(X, s0bar) has 64 distinct roots. Every root s0 of N in Qbar is integral
   at a prime P above p (p does not divide lc N) and reduces to a root of N mod p. G is monic, so the roots of
   G(X, s0) reduce to the roots of G(X, s0bar). Reduction can merge roots but never split them, so
   G(X, s0) has >= 64 distinct roots, and D(s0) = 0 forces exactly 64: one double root, the rest simple.

5. Node. At the double root the places of the curve have ramification indices summing to 2, and
   ord_{s0} D = sum (e_P - 1) + 2 * delta (Dedekind; char 0, so tame). One place with e = 2 would make
   this odd, but it is 2. So there are two unramified places and delta = 1: an ordinary node.

Run:  python scripts/psu34_nodes.py      (about 6 minutes on 4 cores; prints each step)
"""
import math
import re
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

from flint import (fmpq_poly, fmpz_mod_poly_ctx, fmpz_poly, fq_default_ctx, fq_default_poly_ctx,
                   nmod_mpoly_ctx, nmod_poly)
from sympy import nextprime, prevprime

DATA = Path(__file__).resolve().parent.parent / 'tests' / 'data' / 'psu34-family-Qt.m'
A = Fraction(5, 169103237526348408)                                        # q(s) = s^2 + B s + A
B = Fraction(14949946512954213575, 366760813822488515564865072)


def load():
    """C[k][j] = coefficient of X^k s^j in G."""
    body = DATA.read_text().split('PSU34_family_coefficients := [', 1)[1].split('];', 1)[0]
    return [[int(c) for c in r.split(',')] for r in re.findall(r'\[([^\[\]]*)\]', body)]


C = load()
N_X = len(C) - 1                       # 65
D_S = len(C[0]) - 1                    # 10
DEG_BOUND = (2 * N_X - 1) * D_S        # deg_s D <= 129 rows * 10


def res_mod(p):
    ctx = nmod_mpoly_ctx.get(('X', 's'), modulus=p, ordering='lex')
    G = ctx.from_dict({(k, j): c % p for k, row in enumerate(C) for j, c in enumerate(row) if c % p})
    d = G.resultant(G.derivative('X'), 'X').to_dict()
    return p, [int(d.get((0, i), 0)) for i in range(DEG_BOUND + 1)]


def hadamard_bound_sq():
    """B^2 with |coeff of D| <= B: rows of G (64 of them) and of G_X (65 of them)."""
    l1 = [sum(abs(c) for c in row) for row in C]
    rowG = sum(x * x for x in l1)
    rowGx = sum((k * l1[k]) ** 2 for k in range(1, N_X + 1))
    return rowG ** (N_X - 1) * rowGx ** N_X


def exact_D():
    B2 = hadamard_bound_sq()
    primes, M, p = [], 1, 2 ** 62
    while M * M <= 4 * B2:                 # need prod p > 2B
        p = prevprime(p)
        primes.append(p)
        M *= p
    print('step 1: Hadamard bound 2^%.0f; %d primes of 62 bits' % (math.log2(B2) / 2, len(primes)), flush=True)
    t0 = time.time()
    x, mod = [0] * (DEG_BOUND + 1), 1
    with Pool() as pool:
        for i, (p, r) in enumerate(pool.imap(res_mod, primes, chunksize=8)):
            inv = pow(mod % p, -1, p)
            x = [xi + mod * (((ri - xi) * inv) % p) for xi, ri in zip(x, r)]
            mod *= p
            if (i + 1) % 500 == 0:
                print('  %d/%d primes, %.0f s' % (i + 1, len(primes), time.time() - t0), flush=True)
    half = mod // 2
    D = fmpz_poly([xi - mod if xi > half else xi for xi in x])
    print('  D has degree %d, height %d bits (%.0f s)' % (D.degree(), D.height_bits(), time.time() - t0))
    # independent sanity check: D(1) = Res(g1, g1') with g1 = G(X, 1), computed directly over Z
    g1 = fmpz_poly([sum(row) for row in C])
    assert D(1) == g1.resultant(g1.derivative()), 'D(1) disagrees with Res(G(X,1), G_X(X,1))'
    print('  check D(1) = Res(G(X,1), G_X(X,1)) over Z: ok')
    return D


def factor_D(D):
    coeffs = D.coeffs()
    assert all(c == 0 for c in coeffs[:30]) and coeffs[30] != 0
    D1 = fmpq_poly(coeffs[30:])
    L = math.lcm(A.denominator, B.denominator)
    Q = [int(c * L) for c in (A, B, Fraction(1))]
    g = math.gcd(*Q)
    Q = fmpz_poly([c // g for c in Q])                      # primitive integer multiple of q
    quo, rem = divmod(D1, fmpq_poly(Q.coeffs()) ** 32)
    assert rem == 0, 'Q^32 does not divide D / s^30'
    assert quo.denom() == 1
    Mp = fmpz_poly([int(c) for c in quo.numer().coeffs()])
    cont = Mp.content()
    P = fmpz_poly([c // cont for c in Mp.coeffs()])
    if P.leading_coefficient() < 0:
        P, sign = -P, -1
    else:
        sign = 1
    N = P.sqrt()
    assert N is not None and N * N == P, 'D / (s^30 Q^32) is not c * N^2'
    print('step 2: D = c * s^30 * Q^32 * N^2 over Z, Q = %s, deg N = %d' % (Q, N.degree()))
    return Q, N


def good_prime(Q, N):
    p = 10 ** 6
    while True:
        p = nextprime(p)
        if N.leading_coefficient() % p == 0 or Q.leading_coefficient() % p == 0:
            continue
        Nb = nmod_poly([int(c) % p for c in N.coeffs()], p)
        Qb = nmod_poly([int(c) % p for c in Q.coeffs()], p)
        if Nb.gcd(Nb.derivative()).degree() == 0 and Nb.gcd(Qb).degree() == 0 and Nb(0) != 0:
            print('step 3: p = %d: lc(N), lc(Q) are units, N squarefree and coprime to s Q mod p,'
                  ' hence over Q' % p)
            return p, Nb


def check_fibres(p, Nb):
    _, fac = Nb.factor()
    for h, e in fac:
        F = fq_default_ctx(modulus=fmpz_mod_poly_ctx(p)([int(c) for c in h.coeffs()]), var='z')
        z = F.gen()
        g = fq_default_poly_ctx(F)([sum((F(c % p) * z ** j for j, c in enumerate(row) if c % p), F(0))
                                    for row in C])
        d = g.gcd(g.derivative()).degree()
        assert d == 1, 'factor of degree %d: deg gcd(G, G_X) = %d' % (h.degree(), d)
    print('step 4: over each of the %d irreducible factors of N mod p (degrees %s), G(X, s0) has 64'
          ' distinct roots' % (len(fac), sorted(h.degree() for h, _ in fac)))


def main():
    D = exact_D()
    Q, N = factor_D(D)
    p, Nb = good_prime(Q, N)
    check_fibres(p, Nb)
    print('step 5: every root of N is an ordinary node, so the finite branch points of F lie over s = 0 and'
          ' the roots of Q.')


if __name__ == '__main__':
    sys.exit(main())
