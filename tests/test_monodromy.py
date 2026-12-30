import cmath
import json
import math
from pathlib import Path

from monodromy import branch_points, cycle_type, load_json, monodromy, monodromy_group, poly_from_terms

DATA = Path(__file__).parent / 'data'


def test_escaping_root_symmetric():
    # t x^5 - x + 1: disc_x = t^3 (3125 t - 256). At t = 0 the leading coefficient vanishes and four
    # roots escape to infinity (a 4-cycle); t = 256/3125 gives a transposition. Group: S_5.
    f = poly_from_terms({(5, 1): 1, (1, 0): -1, (0, 0): 1})
    S = branch_points(f)
    assert sorted((round(p.real, 12), round(p.imag, 12)) for p in S) == [(0, 0), (round(256 / 3125, 12), 0)]
    perms = monodromy(f, 0.04 + 0.03j, S)
    assert sorted(cycle_type(s) for s in perms) == [[2, 1, 1, 1], [4, 1]]
    assert monodromy_group(perms).order() == 120


def test_algebraic_complex_coefficient(tmp_path):
    # x^3 - 3x - w t with w a primitive cube root of unity: branched where w t = +-2, i.e. t = +-2 conj(w).
    # The coefficients are read from JSON with a named generator.
    path = tmp_path / 'f.json'
    path.write_text(json.dumps({'generators': {'w': {'polynomial': 'w^2 + w + 1', 'approx': [-0.5, 0.9]}},
                                'coefficients': {'3,0': '1', '1,0': '-3', '0,1': '-w'}}))
    f = load_json(path)
    S = branch_points(f)
    p = 2 * cmath.exp(-2j * math.pi / 3)
    assert len(S) == 2 and all(min(abs(s - q) for s in S) < 1e-12 for q in (p, -p))
    perms = monodromy(f, 0.3 + 0.1j, S)
    assert [cycle_type(s) for s in perms] == [[2, 1]] * 2
    assert monodromy_group(perms).order() == 6


def test_m23():
    # F(T, V) of bidegree (4, 23) from arXiv:2608.08538. disc_V F = e T^8 (T^2 + 23)^22 h_62^2, and the
    # 62 roots of h_62 are nodes (unramified), so the branch points are T = 0, +-sqrt(-23).
    f = load_json(DATA / 'm23.json')
    r = math.sqrt(23)
    perms = monodromy(f, 2 + 0.5j, [0, r * 1j, -r * 1j])
    assert [cycle_type(s) for s in perms] == [[2] * 8 + [1] * 7, [23], [23]]
    # Seen from the base point, sqrt(-23), 0, -sqrt(-23) lie in counterclockwise order, so following
    # their loops in that order is a loop around infinity, which is not a branch point.
    s0, s1, s2 = perms
    assert [s2[s0[s1[i]]] for i in range(23)] == list(range(23))
    G = monodromy_group(perms)
    assert G.is_transitive() and G.order() == 10200960        # |M23|


def test_m23_small():
    # F_small(T, W), bidegree (4, 23): F of test_m23 after V = (37W - 40)/(49W + 32), so the same cover.
    # disc_W F_small = c T^8 (T^2 + 23)^22 h_62^2, and again the 62 roots of h_62 are nodes.
    f = load_json(DATA / 'm23_small.json')
    r = math.sqrt(23)
    perms = monodromy(f, 2 + 0.5j, [0, r * 1j, -r * 1j])
    assert [cycle_type(s) for s in perms] == [[2] * 8 + [1] * 7, [23], [23]]
    s0, s1, s2 = perms
    assert [s2[s0[s1[i]]] for i in range(23)] == list(range(23))      # unramified at infinity
    G = monodromy_group(perms)
    assert G.is_transitive() and G.order() == 10200960        # |M23|


def test_sz8():
    # f(X, t) of bidegree (65, 7) from https://github.com/sebastianbiallas/sz8-over-q (data/f.json).
    # disc_X f = c (t^2 + t + 1)^40 S(t)^2 and the 342 roots of S are nodes, so the finite branch
    # points are the primitive cube roots of unity. The geometric monodromy group is Sz(8):3, whose
    # derived subgroup is Sz(8); the paper realizes Sz(8) by a cubic base change.
    f = load_json(DATA / 'sz8.json')
    z = cmath.exp(2j * math.pi / 3)
    perms = monodromy(f, 0, [z, z.conjugate()])
    assert [cycle_type(s) for s in perms] == [[3] * 20 + [1] * 5] * 2
    s1, s2 = perms
    assert cycle_type([s2[s1[i]] for i in range(65)]) == [13] * 5   # monodromy at infinity
    G = monodromy_group(perms)
    assert G.is_primitive() and G.order() == 87360            # |Sz(8):3|
    assert G.derived_subgroup().order() == 29120              # |Sz(8)|


def load_psu34():
    # tests/data/psu34-family-Qt.m: row k+1, column j+1 of PSU34_family_coefficients is the
    # coefficient of X^k t^(2j). F is monic of degree 65 in X and degree 20 in t.
    import re
    body = (DATA / 'psu34-family-Qt.m').read_text().split('PSU34_family_coefficients := [', 1)[1].split('];', 1)[0]
    rows = [[int(c) for c in r.split(',')] for r in re.findall(r'\[([^\[\]]*)\]', body)]
    return poly_from_terms({(k, 2 * j): c for k, row in enumerate(rows) for j, c in enumerate(row) if c})


def test_psu34():
    # F(X, t) = G(X, t^2). Mod many primes, disc_X G = c s^30 q(s)^32 N(s)^2 with s = t^2, deg N = 297,
    # q(s) = s^2 + b s + a below (recovered by CRT and rational reconstruction), and at each root of N
    # the fibre has exactly one double root (a node). So the candidate branch points are t = 0 and the
    # four roots t = +-sqrt(r) of q(t^2). The loop around t = 0 turns out to be trivial.
    f = load_psu34()
    a, b = 5 / 169103237526348408, 14949946512954213575 / 366760813822488515564865072
    d = cmath.sqrt(b * b - 4 * a)
    P = [0] + [sg * cmath.sqrt(r) for r in ((-b + d) / 2, (-b - d) / 2) for sg in (1, -1)]
    base = (1 + 0.37j) * 1e-4
    perms = monodromy(f, base, P)
    assert [cycle_type(s) for s in perms] == [[1] * 65] + [[2] * 32 + [1]] * 4
    # Loop around infinity: the product of the lassos in counterclockwise order seen from the base.
    order = sorted(range(5), key=lambda i: cmath.phase(P[i] - base))
    inf = list(range(65))
    for i in order:
        inf = [perms[i][k] for k in inf]
    assert cycle_type(inf) == [3] * 21 + [1] * 2
    # Riemann-Hurwitz: 4 * 32 + 42 = 170 = 2 * 65 + 2 * 21 - 2, so the root curve has genus 21.
    G = monodromy_group(perms)
    assert G.order() == 62400                                   # |PSU3(4)|
    assert G.derived_subgroup().order() == 62400                # perfect
    assert sorted(len(o) for o in G.stabilizer(0).orbits()) == [1, 64]   # 2-transitive
