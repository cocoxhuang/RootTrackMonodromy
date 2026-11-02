import cmath
import math
from pathlib import Path

from monodromy import branch_points, cycle_type, load_json, monodromy, monodromy_group, poly_from_terms

DATA = Path(__file__).parent / 'data'


def test_chebyshev_dihedral():
    # T_5(x) - t, T_5 the Chebyshev polynomial: branched over t = +-1 (and infinity),
    # each with two transpositions; the monodromy group is dihedral of order 10.
    f = poly_from_terms({(5, 0): 16, (3, 0): -20, (1, 0): 5, (0, 1): -1})
    S = branch_points(f)
    assert sorted((round(p.real, 12), round(p.imag, 12)) for p in S) == [(-1, 0), (1, 0)]
    perms = monodromy(f, 0.1 + 0.3j, S)
    assert [cycle_type(s) for s in perms] == [[2, 2, 1]] * 2
    assert monodromy_group(perms).order() == 10


def test_escaping_root_symmetric():
    # t x^5 - x + 1: disc_x = t^3 (3125 t - 256). At t = 0 the leading coefficient vanishes and four
    # roots escape to infinity (a 4-cycle); t = 256/3125 gives a transposition. Group: S_5.
    f = poly_from_terms({(5, 1): 1, (1, 0): -1, (0, 0): 1})
    S = branch_points(f)
    assert sorted((round(p.real, 12), round(p.imag, 12)) for p in S) == [(0, 0), (round(256 / 3125, 12), 0)]
    perms = monodromy(f, 0.04 + 0.03j, S)
    assert sorted(cycle_type(s) for s in perms) == [[2, 1, 1, 1], [4, 1]]
    assert monodromy_group(perms).order() == 120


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
