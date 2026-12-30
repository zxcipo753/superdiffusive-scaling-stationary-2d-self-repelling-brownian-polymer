#!/usr/bin/env python3
"""Finite checks for stationary planar self-repulsion.

Run with python3 -I -B verify.py. The stationary identities use integers and
fractions. A reported failure of a deliberately altered formula is a successful
negative control. The supplementary walk examples include floating-point
checks and nine stored summaries. No individual trajectories are required.

These calculations do not establish uniform estimates or process limits.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, cos, factorial, isclose, isfinite, log, pi, prod, sqrt

if not __debug__:
    raise SystemExit("Run without -O or -OO so that assertions are active.")


# 1. Gaussian operators, ordered insertions and the continuous-path argument


ZERO = (F(0), F(0))
ONE = (F(1), F(0))


def pair_add(x, y):
    return x[0] + y[0], x[1] + y[1]


def scale(a, x):
    return a * x[0], a * x[1]


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def complex_product(x, y):
    return x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]


def conj(z):
    return z[0], -z[1]


def psum(x, y):
    return tuple(complex_product(a, b) for a, b in zip(x, y))


def inverse(x):
    return tuple(map(conj, x))


def symbol(x):
    return 4 - 2 * x[0][0] - 2 * x[1][0]


def gaussian_operators():
    # On :prod Z_p: the downward coefficient after removal of p includes
    # m_p times its multiplicity. Compare direct differentiation plus the
    # contraction in the product to the adjoint of its reverse insertion.
    cont = [
        ((F(x), F(y)), F(r))
        for x, y, r in (
            (3, 4, 5),
            (-3, -4, 5),
            (5, -12, 13),
            (-5, 12, 13),
            (0, 2, 2),
            (0, -2, 2),
        )
    ]
    a, b = (F(7, 25), F(24, 25)), (F(-7, 25), F(24, 25))
    lat = [
        ((a, ONE), F(6, 5)),
        ((conj(a), ONE), F(6, 5)),
        ((ONE, b), F(8, 5)),
        ((ONE, conj(b)), F(8, 5)),
    ]
    checks = missing_update = wrong_conj = 0
    for model in "INJ":
        if model == "J":
            modes, step, inv, origin = lat, psum, inverse, (ONE, ONE)
        else:
            modes, step, inv, origin = cont, pair_add, lambda p: scale(-1, p), ZERO

        def action(p, r, q):
            if model == "I":
                return dot(p, q) / r, F(0)
            if model == "N":
                return F(0), q[0]
            v = ZERO
            for s, t in zip(p, q):
                for u, w in ((s, t), (conj(s), conj(t))):
                    v = pair_add(
                        v,
                        complex_product(
                            pair_add(ONE, scale(-1, u)), pair_add(w, scale(-1, ONE))
                        ),
                    )
            target = (symbol(step(p, q)) - symbol(p) - symbol(q)) / (2 * r)
            assert symbol(p) == r * r and scale(1 / (2 * r), v) == (target, F(0))
            return target, F(0)

        for n in range(1, 6):
            for ids in combinations_with_replacement(range(len(modes)), n):
                full = origin
                for k in ids:
                    full = step(full, modes[k][0])

                def norm(indices):
                    return prod(
                        factorial(indices.count(k)) * F(k // 2 + 1, 19) ** indices.count(k)
                        for k in set(indices)
                    )

                for i in set(ids):
                    p, r = modes[i]
                    mult = ids.count(i) * F(i // 2 + 1, 19)
                    smaller = list(ids)
                    smaller.remove(i)
                    old = step(full, inv(p))
                    v = (F(0), p[0]) if model == "N" else (r, F(0))
                    lowering = pair_add(action(inv(p), r, full), conj(v))
                    raising = action(p, r, old)
                    assert norm(ids) == norm(smaller) * mult
                    assert scale(norm(smaller) * mult, lowering) == scale(
                        -norm(ids), conj(raising)
                    )
                    missing_update += action(inv(p), r, full) != scale(-1, conj(raising))
                    wrong_conj += lowering != scale(-1, raising)
                    checks += 1
    assert missing_update and wrong_conj
    print(
        "Gaussian creation / adjoint:",
        checks,
        "deletions;",
        missing_update,
        "failures without update,",
        wrong_conj,
        "without conjugation",
    )


def solve(A, b):
    a = [list(row) + [x] for row, x in zip(A, b)]
    for j in range(len(a)):
        k = next(k for k in range(j, len(a)) if a[k][j])
        a[j], a[k] = a[k], a[j]
        a[j] = [x / a[j][j] for x in a[j]]
        for k, row in enumerate(a):
            if k != j:
                a[k] = [x - row[j] * y for x, y in zip(row, a[j])]
    return [row[-1] for row in a]


def parity():
    # Exact resolvents of noncommuting positive symmetric and skew matrices.
    def sp(a, b):
        return sum(x * y for x, y in zip(a, b))

    def apply(A, x):
        return [sp(row, x) for row in A]

    trials = wrong = 0
    systems = set()
    for n, seed in product((4, 6, 8), range(1, 7)):
        base = [F(i + seed + 1, 5) for i in range(n)]
        A = [
            [F((i - j) * ((seed + i + j) % 5 + 1), 3) if (i - j) % 2 else F() for j in range(n)]
            for i in range(n)
        ]
        H = [
            [
                base[i] * (i == j) + F((i + 1) * (j + 1), 17) * (not (i - j) % 2)
                for j in range(n)
            ]
            for i in range(n)
        ]
        j = [F((i + seed) % 7) if not i % 2 else F() for i in range(n)]
        signature = (tuple(map(tuple, H)), tuple(map(tuple, A)), tuple(j))
        assert signature not in systems
        systems.add(signature)
        v = solve([[x - y for x, y in zip(h, a)] for h, a in zip(H, A)], j)
        cost = sp(j, v)
        assert cost == sp(v, apply(H, v)) > 0
        for s in range(4):
            u = [F((i**2 + seed + 3 * s) % 11 - 5, 4) for i in range(n)]
            odd = [x if not i % 2 else F() for i, x in enumerate(u)]
            even = [x - y for x, y in zip(u, odd)]
            for p in (odd, even):
                assert sp(j, p) == sp(v, apply(H, p)) + sp(v, apply(A, p))
            g = [x + y for x, y in zip(j, apply(A, u))]
            assert cost == sp(v, g) - sp(v, apply(A, odd)) + sp(v, apply(H, even))
            energy = sp(u, apply(H, u))
            # H is the full form and dominates diag(base) in these examples.
            dual = sp(g, solve(H, g))
            comparison = sum(x * x / b for x, b in zip(g, base))
            assert 0 <= dual <= comparison
            # Test both parity inequalities without taking a square root.
            # x <= (sqrt(energy) + sqrt(dual))^2 is equivalent to the test below.
            x = max(cost, sp(j, u) ** 2 / cost)
            excess = x - energy - dual
            assert excess <= 0 or excess**2 <= 4 * energy * dual
            budget = 2 * (energy + dual)
            assert sp(j, u) ** 2 <= cost * budget and cost <= budget
            # The bounds are insensitive to reversing A. Flipping the even
            # part preserves the pairing and energy and realizes the other
            # residual norm. Only the adjoint comparison detects this sign.
            reflected = [o - e for o, e in zip(odd, even)]
            assert sp(j, reflected) == sp(j, u)
            assert sp(reflected, apply(H, reflected)) == energy
            reverse = [s - t for s, t in zip(j, apply(A, u))]
            mirrored = [s + t for s, t in zip(j, apply(A, reflected))]
            assert [t * t for t in reverse] == [t * t for t in mirrored]
            other_dual = sp(reverse, solve(H, reverse))
            assert other_dual == sp(mirrored, solve(H, mirrored))
            assert other_dual <= sum(t * t / b for t, b in zip(reverse, base))
            excess = x - energy - other_dual
            assert excess <= 0 or excess**2 <= 4 * energy * other_dual
            wrong += sp(j, u) != sp(v, apply(H, u)) - sp(v, apply(A, u))
            trials += 1
    assert len(systems) == 18 and trials == 4 * len(systems) == wrong
    print(
        f"Resolvent parity: {len(systems)} distinct rational systems with four trials each ({trials} tests)"
    )
    print(f"Adjoint identity: {wrong} failures with the reversed skew sign")


def resonance():
    # Arbitrary even radial data. Divide the I/J trial by b(y); this
    # eliminates irrational square roots without encoding the desired sum.
    def factor(z, d):
        return dot(z, z) + (d - 1) * z[0] ** 2

    def trial(model, y, q, d, shift):
        z = pair_add(y, scale(shift, q))
        if model == "N":
            den = z[0] ** 2 + q[0] ** 2 / 4
            return q[0] * y[0] * z[0] / (den * factor(z, d)) if den else F()
        return dot(q, z) / (d * dot(z, z) ** 2)

    tests = angular_zero = nonzero = unshifted = 0
    for qx, qy, x, y, d in product(
        (1, 2, 7), (-4, 1, 3), (-1, 0, 3, 9, 50), (1, -3, 7), (F(5, 4), F(2), F(3))
    ):
        q = (F(qx), F(qy))
        big = 256 * max(qx, abs(qy)) * d**12
        z = (x * big, y * big)
        left = pair_add(z, scale(F(-1, 2), q))
        right = scale(-1, pair_add(q, left))
        assert pair_add(q, pair_add(left, right)) == ZERO
        for model in ("I", "N", "J"):
            for shift in (F(1, 2), F(0)):
                u = trial(model, left, q, d, shift)
                v = trial(model, right, q, d, shift)
                err = right[0] * u + left[0] * v if model == "N" else u + v
                if shift:
                    assert not err
                    angular_zero += model == "N" and not u
                    nonzero += bool(u)
                    tests += 1
                else:
                    unshifted += bool(err)
    assert min(nonzero, angular_zero, unshifted) > 0
    print(
        "Exact resonances:",
        tests,
        "including",
        nonzero,
        "nonzero pairs;",
        unshifted,
        "failures without the half shift",
    )


def projection_checks():
    # Orthogonal projection, degeneracies and the derivative of its
    # coefficient-weighted numerator, all in a single real coordinate.
    cases = 0
    for a, s in product((F(i, 4) for i in range(-9, 10)),
                        (F(i, 7) for i in range(-18, 19))):
        y, p = s - a, -s - a
        d = s*s + a*a
        if not d:
            assert y == p == 0
            continue
        x = (y*s/d, -p*s/d)
        assert dot((p, y), x) == 0
        assert dot((1-x[0], 1-x[1]), (y, -p)) == 0 and dot(x, x) <= 2
        num = s*(s*s - a*a)
        assert -p*x[0] == num/d
        deriv = ((3*s*s-a*a)*d - 2*s*num) / d**2
        assert deriv == 1 - 2*a*a*(a*a-s*s)/d**2
        assert -1 <= deriv <= F(5, 4)
        cases += 1
    print("Projection and weighted derivative:", cases, "nondegenerate pairs")


def square_detours():
    # Direct edge 0-3 and detour 0-1-2-3.
    cases = 0
    for h in product(range(-2, 3), repeat=4):
        d = abs(h[0] - h[3])
        edges = [abs(h[j] - h[j+1]) for j in range(3)]
        best = max(d, min(edges))
        assert best == min(max(d, a) for a in edges)
        for phi in product(range(-1, 2), repeat=4):
            diff2 = (phi[0] - phi[3])**2
            cost = sum(edges[j]*(phi[j] - phi[j+1])**2 for j in range(3))
            assert best * diff2 <= 3 * (d * diff2 + cost)
            cases += 1
    print("Square detours:", cases, "height and test profiles")


def time_pairings():
    # Compare coefficients through T^12 in the two integrations by parts.
    # L=-S+A in an odd/even basis. All products below use fractions.
    checks = 0
    for a, b, c in product((F(1), F(5, 2)), (F(1, 3), F(2)), (F(-3), F(1, 2))):
        def L(x):
            return (-a*x[0]+c*x[1], -c*x[0]-b*x[1])

        def powers(x):
            seq = [x]
            for i in range(12):
                seq.append(L(seq[-1]))
            return seq

        j, u = (F(1), F(0)), (F(2, 5), F(3, 7))
        r = pair_add(j, L(u))
        v, t = (u[0], -u[1]), (r[0], -r[1])
        pj, pu, pr = map(powers, (j, u, r))
        for k in range(1, 13):
            # Multiply the coefficient by k! to avoid small fractions.
            lhs = dot(j, pj[k-2]) if k >= 2 else F()
            rhs = (dot(j, u)+dot(v, r)) if k == 1 else dot(t, pr[k-2])
            rhs += dot(v, pu[k])-dot(t, pu[k-1])-dot(v, pr[k-1])
            assert lhs == rhs
            checks += 1
    print("Time comparison:", checks, "Taylor coefficients")


def transitions():
    # The extension formula with the local radial value d supplied.
    # I and J divide out b(y), N divides out the common i.
    def chi(s):
        return min(F(1), max(F(), s - 1))

    k = F(5, 10**15)
    q = (k * F(3, 5), k * F(4, 5))
    counts = [0, 0]
    cases = joint = 0
    for d, rho, sigma, s in product(
        (F(5, 4), F(3, 2), F(2), F(3)),
        (F(1), F(5, 4), F(3, 2), F(2), F(3)),
        (F(1), F(3, 2), F(2), F(4)),
        (F(0), F(1, 3), F(1, 2), F(3, 4), F(9, 10), F(49, 50), F(1), F(11, 10)),
    ):
        t = 64 * k * d**12 * rho
        R = t * sigma
        z = scale(t, ((1 - s * s) / (1 + s * s), 2 * s / (1 + s * s)))
        y = pair_add(z, scale(F(-1, 2), q))
        p = scale(-1, pair_add(y, q))

        def eval_factor(x):
            a = pair_add(x, scale(F(1, 2), q))
            assert dot(a, a) == t * t and dot(x, x) > (60 * k) ** 2
            cuts = (chi(t / (64 * k * d**12)), chi(R / t))
            L = cuts[0] * cuts[1]
            H = t * t + (d - 1) * a[0] ** 2
            I = L * dot(q, a) / (t * t * d * t * t)
            den = a[0] ** 2 + q[0] ** 2 / 4
            N = L * q[0] * x[0] * a[0] / (den * H) if den else F()
            return I, N, cuts

        I, N, cuts = eval_factor(y)
        J, M, rev = eval_factor(p)
        assert cuts == rev and I + J == 0 and p[0] * N + y[0] * M == 0
        assert bool(N) == bool(prod(cuts) * z[0] * y[0])
        for i, a in enumerate(cuts):
            counts[i] += 0 < a < 1 and bool(N)
        joint += all(0 < a < 1 for a in cuts) and bool(I * N)
        cases += 1
    assert joint > 0 and min(counts) > joint
    print(
        "Radial cutoffs with projected numerator:",
        cases,
        "shell inputs,",
        counts,
        "nonzero transitions,",
        joint,
        "simultaneous",
    )


def angular():
    # On a quadrant x=tan(theta). The second identity decomposes
    # (x^2+d)^-2 as (x^2+d)^-1/(2d) plus a total derivative.
    cases = 0
    for root, x in product(
        (F(1), F(5, 4), F(3), F(101, 7)), (F(0), F(3, 11), F(2), F(25), F(200))
    ):
        d = root * root
        h = (d + x * x) / (1 + x * x)
        assert 1 / ((1 + x * x) * h) == 1 / (x * x + d)
        val = 1 / ((1 + x * x) ** 2 * h * h)
        deriv = (d - x * x) / (x * x + d) ** 2
        assert val == (1 / (x * x + d) + deriv) / (2 * d)
        assert 2 / root / (2 * d) == 1 / root**3
        cases += 1
    # Isotropic angular average by a quarter-turn orbit of a unit vector.
    for a, b, t in product(range(-3, 4), range(-2, 3), (F(0), F(2, 3), F(5, 4))):
        x, y = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        assert (a * x + b * y) ** 2 + (-a * y + b * x) ** 2 == a * a + b * b
        cases += 1
    # Remainder powers in the shell and resonance integrals.
    for alpha in (F(1), F(1, 2)):
        assert all(alpha - loss < -1 for loss in (6, 22))
        assert 1 / (1 + alpha) == (F(1, 2) if alpha == 1 else F(2, 3))
    print("Angular and exponent algebra:", cases, "rational cases")


def ordered():
    order = paths = 0
    for n in range(1, 9):
        # Directly enumerate insertions into a sorted list. Multilinear
        # integration with distinct atoms is the finite subset analogue.
        w = [F(i + 2, 32) for i in range(n)]

        def mass(s):
            return prod((w[i] for i in s), start=F(1))

        def value(s):
            return 1 + sum(i * i for i in s)

        def a(i, s):
            return (i + 2) * (1 + sum(s))

        forward = backward = total = F()
        for length in range(n + 1):
            for S in combinations(range(n), length):
                for i in S:
                    B = tuple(j for j in S if j != i)
                    forward += mass(S) * value(S) * value(B) * a(i, B)
                for i in range(n):
                    if i not in S:
                        B = tuple(sorted(S + (i,)))
                        backward += mass(S) * value(S) * w[i] * value(B) * a(i, S)
                if S:
                    total += mass(S) * (n - S[-1])
                    order += 1
        assert forward == backward
        assert total == sum((n - i) * w[i] * prod(1 + x for x in w[:i]) for i in range(n))

    # Complete exceptional lists, with one point added arbitrarily.
    for n in range(1, 9):
        regular = [F(64**i, 64 ** (n - 1)) for i in range(n)]
        for y, z in product(
            (F(-99, 100), F(-6, 7), F(-1, 4), F(1, 2), F(15)), (F(0), F(1, 48))
        ):
            K = max(F(1), abs(y))
            assert sum(regular) + abs(y) <= K * (2 + F(1, 59))
            if abs(sum(regular) + y) + abs(z) < K / 10:
                assert abs(y) >= F(88, 100) * K and abs(y) <= 16
                assert max(abs(y), F(1)) < 60 * min(abs(y), F(1))
            paths += 1
    assert F(9, 10) - F(1, 59) > F(88, 100)
    print("Ordered insertion:", order, "subsets;", paths, "exceptional lists")


def wick_products():
    # Build probabilists' Hermite coefficients by the three-term recurrence.
    # Compare polynomial multiplication to all contractions, then integrate
    # the square and the fourth power by real Gaussian moments.
    def multiply(a, b):
        v = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                v[i + j] += x * y
        return v

    def normal_moment(v):
        return sum(v[k] * prod(range(1, k, 2)) for k in range(0, len(v), 2))

    H = [[1], [0, 1]]
    for n in range(1, 20):
        a = [0] + H[n]
        for i, x in enumerate(H[n - 1]):
            a[i] -= n * x
        H.append(a)
    pairings = wrong = 0
    for n, m in product(range(11), repeat=2):
        actual = multiply(H[n], H[m])
        v = [0] * len(actual)
        omit = [0] * len(actual)
        for b in range(min(n, m) + 1):
            c = comb(n, b) * comb(m, b)
            for j, x in enumerate(H[n + m - 2 * b]):
                v[j] += c * factorial(b) * x
                omit[j] += c * x
        assert v == actual and normal_moment(v) == (n == m) * factorial(n)
        if n == m:
            assert normal_moment(multiply(v, v)) <= 9**n * factorial(n) ** 2
        wrong += omit != actual
        pairings += 1
    assert wrong == 81
    print(
        "Wick products:",
        pairings,
        "polynomial identities,",
        wrong,
        "failures without contraction factorials",
    )


def bracket_disks():
    # Every signed sublist is tested, including nonconsecutive survivors.
    # Integer momenta are in units of epsilon. This checks sublist geometry.
    # The angular measure estimate in the manuscript is analytic.
    cases = inside = 0
    directions = ((0, 0), (3, 4), (-4, 3), (-3, -4), (4, -3))
    for ds in product(directions, repeat=5):
        modes = [(a * 64**i, b * 64**i) for i, (a, b) in enumerate(ds) if a or b]
        if not modes:
            continue
        x, y = map(sum, zip(*modes))
        r = 5 * 64 ** max(i for i, z in enumerate(ds) if z != (0, 0))
        assert (98 * r) ** 2 <= 10000 * (x * x + y * y) <= (102 * r) ** 2
        for L in (2, 10, 128):
            for a, b in ((0, 0), (L, L), (x, y), (x + L, y), (x + L, y - 1), (x - L, y + 1)):
                if (x - a) ** 2 + (y - b) ** 2 <= L * L:
                    inside += 1
                    if a * a + b * b <= 4 * L * L:
                        assert 1 <= r <= 4 * L
                    else:
                        assert 4 * (a * a + b * b) >= r * r and a * a + b * b <= 9 * r * r
                cases += 1
    assert 0 < inside < cases
    # Cauchy bound for bracket contractions on a symmetric measure. Keep both
    # empty and nonempty survivor lists, and reverse contracted momenta.
    trials = failures = 0
    atoms = (-3, -1, 1, 3)
    mass = {i: F(abs(i), 8) for i in atoms}
    for x, y in product(((), (-1,), (3, -1)), ((), (1,), (-3, 1))):
        if not x and not y:
            continue
        for b in range(1, 4):
            left = right = val = wrong = F()
            for z in product(atoms, repeat=b):
                wt = prod(mass[i] for i in z)
                a = sum(x) + sum(z)
                c = sum(y) - sum(z)
                val += wt * a * c
                wrong += wt * a * (sum(y) + sum(z))
                left += wt * a * a
                right += wt * c * c
            assert val == sum(x) * sum(y) - 7 * b and val**2 <= left * right
            failures += wrong != val
            trials += 1
    assert failures == trials
    print(
        "Bracket geometry:",
        cases,
        "disk tests,",
        inside,
        "inside;",
        trials,
        "contractions,",
        failures,
        "failures without reversal",
    )


def scales():
    # Rational checks for the degree weights and time rescaling in N.
    for n in range(1, 101):
        assert (n + 1) * 4 ** (n + 1) <= 4 * 8**n and n * 4 ** (n - 1) <= 8**n
        assert F(3, 2) ** n > 1
    # Powers in the squared path bound, then the normalized error.
    for alpha, sigma in ((F(1), F(2)), (F(1, 2), F(1, 2))):
        beta = 1 / (1 + alpha)
        assert beta * ((1 + alpha) / 2 + alpha - sigma) < 1
        assert beta * 2 * alpha <= 1
        assert (beta * 2 * alpha == 1) == (alpha == 1)
    for n, m in product(range(1, 18), repeat=2):
        for ell in range(min(n, m) + 1):
            c = comb(n, ell) * comb(m, ell)
            lhs = F((c * factorial(ell))**2 * factorial(n + m - 2 * ell),
                    factorial(n) * factorial(m))
            assert lhs == c * comb(n + m - 2 * ell, n - ell) <= 4**(n+m)
    # Omit the common (3 pi m0/2)^2 from the cubes of both coefficients.
    # A change from noise parameter nu to 1 scales time by nu and the
    # coupling by 1/nu. Compare with the shell equation using transverse nu.
    count = 0
    for nu, g in product(map(F, (1, 2, 5, 11)), (F(1, 7), F(1), F(17, 2))):
        assert (2 * nu) ** 3 * (g / nu) ** 4 == 8 * g**4 / nu
        count += 1
    print("Degree weights: 100 levels;", count, "time rescalings in N")


def lattice_of_modes():
    # Rational collinear N-mode test with d supplied as a constant shell
    # value. Keep repeated modes, creation outside trial support, degree
    # zero, the last (unpaired) creation degree, and both adjoints.
    # Factor out i**(n-1) in degree n. Then A becomes raising minus
    # transpose with scalar insertion q, even for negative frequencies.
    h = 2**20
    big = h * h
    pos = (1, h, h + 1, big, big + 1, big + h + 1)
    modes = tuple(sorted(pos + tuple(-x for x in pos)))
    d = F(2)
    mass = {x: F(1 + abs(x) % 5, 64) for x in modes}

    def chi(s):
        return min(F(1), max(F(), s - 1))

    def key(S):
        return tuple(sorted(S, key=lambda x: (abs(x), x)))

    @lru_cache(None)
    def trial(S, shift):
        if not S:
            return F()
        if len(S) == 1:
            return 1 / (d * S[0] ** 2)
        prefix = S[:-1]
        old = trial(prefix, shift)
        if not old:
            return F()
        y = S[-1]
        q = sum(prefix)
        z = y + shift * q
        if not z:
            return F()
        cut = chi(abs(z) / (64 * d**12 * abs(prefix[-1]))) * chi(4 * big / abs(z))
        return old * cut * q * y * z / ((z * z + F(q * q, 4)) * d * z * z)

    def raise_at(S, shift):
        B = C = F()
        for i, p in enumerate(S):
            old = S[:i] + S[i + 1 :]
            if not old:
                continue
            term = sum(old) * trial(old, shift)
            if abs(p) > 16 * abs(old[-1]):
                B += term
            else:
                C += term
        return B, C

    shift = F(1, 2)

    def test(S):
        q = sum(S)
        return F((q * q + 3 * len(S)) % 17 - 4, 5) * (1 if len(S) % 2 else (q > 0) - (q < 0))

    def measure(S):
        return prod((mass[x] for x in S), start=F(1)) / prod(
            factorial(S.count(x)) for x in set(S)
        )

    lhs = [F(), F()]
    rhs = [F(), F()]
    lists = outside = zeros = wrong = triple = 0
    for n in range(5):
        for ids in combinations_with_replacement(modes, n):
            S = key(ids)
            wt = measure(S)
            u = trial(S, shift)
            if u:
                assert all(abs(b) > 60 * abs(a) for a, b in zip(S, S[1:]))
                assert n <= 3
                triple += n == 3
            up = raise_at(S, shift)
            if n and sum(S) == 0:
                zeros += 1
                assert up == (0, 0)
                wrong += bool(sum(raise_at(S, F(0))))
            outside += bool(sum(up)) and not u
            # <test,A_+ u> vs <A_+^* test,u> in each part.
            for part in (0, 1):
                lhs[part] += wt * test(S) * up[part]
            if u:
                for p in modes:
                    part = int(abs(p) <= 16 * abs(S[-1]))
                    rhs[part] += wt * u * sum(S) * mass[p] * test(key(S + (p,)))
            lists += 1
    # Both pieces of the adjoint comparison must be nontrivial.
    assert lhs == rhs
    assert min(triple, wrong, zeros, outside) > 0 and all(lhs)
    print(
        "Complete N grid:",
        lists,
        "multisets,",
        triple,
        "supported triples,",
        outside,
        "off-support outputs,",
        zeros,
        "zero totals,",
        wrong,
        "unshifted failures",
    )


def marked_second_moment():
    # Independent exponential observation of a marked jump chain.
    # Direct conditioning on the first event versus occupation averaging
    # with a continuation forecast evaluated just AFTER a jump.
    cases = post = cross = 0
    for n, seed, lam in product((2, 3, 4), range(5), (F(1, 7), F(1), F(7, 2))):
        jumps = [
            [
                ((i + 1) % n, 1, F(1 + (i * i + seed) % 4)),
                ((i - 1) % n, -1, F(1 + (2 * i + seed) % 3)),
                ((i + 2) % n, 0, F(1 + (3 * i + seed) % 5)),
            ]
            for i in range(n)
        ]
        A = [
            [
                (i == j) * (lam + sum(w for _, _, w in row))
                - sum(w for k, _, w in row if k == j)
                for j in range(n)
            ]
            for i, row in enumerate(jumps)
        ]
        j = [sum(w * mark for _, mark, w in row) for row in jumps]
        v = solve(A, j)
        # Solve simultaneously for moments by first-event recursion.
        # Second block equation contains the future FIRST moment.
        mixed = [
            [-2 * sum(w * d for k, d, w in row if k == l) for l in range(n)] for row in jumps
        ]
        block = [row + [F()] * n for row in A] + [r + a for r, a in zip(mixed, A)]
        a = [sum(w * d * d for _, d, w in row) for row in jumps]
        both = solve(block, j + a)
        assert both[:n] == v
        h = [sum(w * (d * d + 2 * d * v[k]) for k, d, w in row) for row in jumps]
        bad = [a[i] + 2 * j[i] * v[i] for i in range(n)]
        for start in range(n):
            rho = solve(list(zip(*A)), [lam * (i == start) for i in range(n)])
            assert sum(rho) == 1 and min(rho) >= 0

            def average(f):
                return sum(x * y for x, y in zip(rho, f))

            assert average(h) == lam * both[n + start]
            post += average(h) != average(bad)
            cross += average(h) != average(a)
            cases += 1
    assert min(post, cross) > 0
    print(
        "Marked jump occupation identity:",
        cases,
        "cases,",
        post,
        "failures with pre-jump forecasts,",
        cross,
        "without cross terms",
    )


def stationary_checks():
    gaussian_operators()
    parity()
    resonance()
    projection_checks()
    square_detours()
    time_pairings()
    transitions()
    angular()
    ordered()
    wick_products()
    bracket_disks()
    scales()
    lattice_of_modes()


# 2. Torus adjoints, jump clocks and finite lattice paths

E = ((1, 0), (-1, 0), (0, 1), (0, -1))
Z = (F(0), F(0))
I = ((F(1), F(0)), (F(0), F(1)))


def add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def mul(a, x):
    return (a * x[0], a * x[1])


def sub(x, y):
    return add(x, mul(-1, y))


def norm2(x):
    return x[0] ** 2 + x[1] ** 2


def shift(i, d, side):
    return ((i // side + d[1]) % side) * side + (i % side + d[0]) % side


def energy(h, side):
    return (
        sum((h[i] - h[shift(i, d, side)]) ** 2 for i in range(side * side) for d in E[::2]) / 2
    )


def shifted_height(h, x, step):
    return tuple(h[i] + step * ((i == x) - F(1, len(h))) for i in range(len(h)))


def profile(s):
    raw = [F((i * i + s * i) % 11 - 5, 3) for i in range(9)]
    return tuple(t - sum(raw) / 9 for t in raw)


def mat(fn):
    return tuple(tuple(fn(i, j) for j in range(2)) for i in range(2))


def bracket_controls():
    checks = wrong_rate = wrong_cross = 0
    example = None
    for s in range(1, 6):
        h = profile(s)
        assert sum(h) == 0
        for x in range(9):
            ns = [shift(x, e, 3) for e in E]
            w = [1 + max(F(0), h[x] - h[y]) for y in ns]
            incoming = [1 + max(F(0), h[y] - h[x]) for y in ns]
            jump_adj = sum(incoming) - sum(w)
            for eps in (F(1, 7), F(5, 11)):
                deriv = (
                    energy(shifted_height(h, x, eps), 3) - energy(shifted_height(h, x, -eps), 3)
                ) / (2 * eps)
                assert deriv + jump_adj == 0
                assert deriv == 4 * h[x] - sum(h[y] for y in ns)
            wrong_rate += int(deriv + 2 * jump_adj != 0)

            # Lifted coordinate, including a jump wrapping a seam.
            def observable(a, root, displacement):
                return add(displacement, (a[root] / 3, a[shift(root, E[0], 3)] / 3))

            here = observable(h, x, Z)
            after = [observable(h, y, e) for y, e in zip(ns, E)]
            du = [sub(sub(y, here), e) for y, e in zip(after, E)]
            gamma = mat(
                lambda i, j: sum(r * (e[i] + d[i]) * (e[j] + d[j]) for r, e, d in zip(w, E, du))
            )
            no_cross = mat(
                lambda i, j: sum(r * (e[i] * e[j] + d[i] * d[j]) for r, e, d in zip(w, E, du))
            )
            wrong_cross += int(gamma != no_cross)

            # Independent full generator on a product, including the flow.
            def generator(fn):
                step = F(2, 9)
                vals = [fn(observable(shifted_height(h, x, a), x, Z)) for a in (step, -step)]
                return (vals[0] - vals[1]) / (2 * step) + sum(
                    r * (fn(y) - fn(here)) for r, y in zip(w, after)
                )

            drift = [generator(lambda z: z[i]) for i in range(2)]
            other = mat(
                lambda i, j: generator(lambda z: z[i] * z[j])
                - drift[i] * here[j]
                - here[i] * drift[j]
            )
            assert other == gamma and gamma[0][1] == gamma[1][0]
            assert gamma[0][0] >= 0 and gamma[1][1] >= 0
            assert gamma[0][0] * gamma[1][1] >= gamma[0][1] ** 2
            if s == 1 and x == 0:
                example = gamma, no_cross
            checks += 1
    assert checks == 45 and wrong_rate and wrong_cross
    print("3x3: %d exact adjoints and %d full brackets" % (checks, checks))
    print(
        "failures after doubling the excess rate:",
        wrong_rate,
        "| omitting cross terms:",
        wrong_cross,
    )
    for label, a in zip(("full", "omitted"), example):
        print("s=1 x=0", label, [[str(v) for v in row] for row in a])
    return checks, wrong_rate, wrong_cross


def square_plus(g, t):
    return (max(F(0), g + t) ** 3 - max(F(0), g) ** 3) / 3


def hazard(g, t):
    return 4 * t + sum(max(F(0), x + t) ** 2 - max(F(0), x) ** 2 for x in g) / 2


def hazard_pieces(g, t):
    points = sorted({F(0), t} | {-x for x in g if 0 < -x < t})

    def q(r):
        return 4 + sum(max(F(), x + r) for x in g)

    return sum((v - u) * (q(u) + q(v)) / 2 for u, v in zip(points, points[1:]))


def moment_controls(h, x, side, t, a, both, excess, cubic, z2):
    # The path identity retains the compensated squared-height mark.
    edges = [(h[i], h[shift(i, e, side)]) for i in range(side**2) for e in E[::2]]
    collision = sum(v * v for v in h)
    term2 = sum((u - v) ** 2 * (u + v) for u, v in edges) / 2
    term3 = sum(abs(u - v) ** 3 for u, v in edges)
    assert both == 2 * a - term3 / 3
    assert h[x] ** 2 + term2 + term3 / 6 + excess == collision + a + z2
    assert cubic <= excess and term3 <= 3 * a
    assert sum(h) == t and collision <= max(h) * t
    K = t * t / collision
    origin = h.index(max(h))

    def mean(r):
        return sum(h[shift(origin, (i, j), side)] for i in range(r) for j in range(r)) / (r * r)

    d = 1
    while d * d < 2 * K and 2 * d <= side:
        assert abs(mean(2 * d) - mean(d)) ** 3 <= 3 * d * a
        d *= 2
    if d * d >= 2 * K:
        assert mean(d) <= t / (2 * K) <= max(h) / 2
        assert t**6 <= 4608**2 * K**7 * a**2
        return 1
    return 0


def path_controls():
    paths = list(product(range(4), repeat=4))
    paths += [(0, 2, 1, 3) * 4, (0, 0, 0, 1, 2, 2, 1, 3, 1, 3), (3, 1) * 9]
    times = (F(2, 3), F(4, 7), F(5, 3), F(1, 6), F(1), F(7, 4))
    offsets = [(1, 0), (-1, 1), (2, 1), (-2, -2), (3, 0), (0, -1)]
    tested = reduced = 0
    for n, path in enumerate(paths):
        side = 5
        h = [F(0)] * (side * side)
        x = 0
        a = both = t = z = cubic = excess = z2 = F(0)
        integrals = [F(0)] * len(offsets)
        cubes = [F(0)] * len(offsets)
        for k, mark in enumerate(path):
            dt = times[(k + n) % len(times)]
            g = [h[x] - h[shift(x, e, side)] for e in E]
            assert hazard(g, dt) == hazard_pieces(g, dt)
            for i, d in enumerate(offsets):
                b = h[x] - h[shift(x, d, side)]
                integrals[i] += ((b + dt) ** 3 - b**3) / 3
                cubes[i] += ((b + dt) * abs(b + dt) ** 3 - b * abs(b) ** 3) / 4
            for b in g:
                a += square_plus(b, dt)
                both += ((b + dt) ** 3 - b**3) / 3
                z += b * dt + dt**2 / 2 + square_plus(b, dt)
                c = (max(F(), b + dt) ** 4 - max(F(), b) ** 4) / 4
                cubic += c
                other = h[x] - b
                excess += c + 2 * other * square_plus(b, dt)

                # Independent Simpson integration of rate times height-square
                # loss. The polynomial is cubic on either side of a tie.
                def integrand(r):
                    return (1 + max(F(), b + r)) * ((h[x] + r) ** 2 - other**2)

                knots = sorted({F(), dt, min(dt, max(F(), -b))})
                for l, r in zip(knots, knots[1:]):
                    z2 += (
                        (r - l) * (integrand(l) + 4 * integrand((l + r) / 2) + integrand(r)) / 6
                    )
            t += dt
            z -= g[mark] + dt
            h[x] += dt
            y = shift(x, E[mark], side)
            z2 += h[y] ** 2 - h[x] ** 2
            x = y
            assert energy(h, side) + h[x] + a == t + z
            assert all(
                v <= (abs(d[0]) + abs(d[1])) ** 3 * a for v, d in zip(integrals, offsets)
            )
            assert all(
                v <= (abs(d[0]) + abs(d[1])) ** 4 * cubic for v, d in zip(cubes, offsets)
            )
            reduced += moment_controls(h, x, side, t, a, both, excess, cubic, z2)
            tested += 1
    assert tested == 1068 and reduced > 0
    print(
        "clock, energy, cubic balance and transport:",
        len(paths),
        "paths,",
        tested,
        "prefixes | effective support checks:",
        reduced,
    )


def variance_identity():
    # Treat the v_k values as formal variables sampled rationally.
    # The recurrence specifies D0 v_k, separately from the jump part.
    tests = 0
    for s in range(1, 6):
        h = profile(s)
        for x in range(9):
            ns = [shift(x, e, 3) for e in E]
            w = [1 + max(F(0), h[x] - h[y]) for y in ns]
            lam = F(s, 13)

            def v(k, site):
                return (h[(site + k) % 9] / (3 + k), h[(site + 2 * k) % 9] / (4 + k))

            for n in (1, 2, 4, 7):
                lhs = rhs = bound = actual = F(0)
                for k in range(1, n + 1):
                    r = v(k, x)
                    dr = mul(sum(w) + lam, r)
                    for e, y, rate in zip(E, ns, w):
                        d = e if k == 1 else v(k - 1, y)
                        dr = sub(dr, mul(rate, d))
                        lhs += rate * (norm2(v(k, y)) - norm2(r))
                        rhs += rate * norm2(sub(d, r))
                        bound += rate * norm2(sub(d, r))
                    lhs += 2 * (r[0] * dr[0] + r[1] * dr[1])
                    rhs += 2 * lam * norm2(r)
                for e, y, rate in zip(E, ns, w):
                    rhs += rate * (norm2(v(n, y)) - 1)
                    bound += rate * norm2(v(n, y))
                    inc = e
                    for k in range(1, n + 1):
                        inc = add(inc, sub(v(k, y), v(k, x)))
                    actual += rate * norm2(inc)
                assert lhs == rhs and actual <= (n + 1) * bound
                tests += 1
    print("jump-resolvent square identities and mark bounds:", tests)


def overlap_check():
    # Two-site inequality and a discrete orbit with a singular component.
    b = F(1, 4096)
    assert F(1, 8) - 5 * b * b - 128 * b / (1 - 4 * b) > F(1, 16)
    exp_bound = sum(F(2**i, factorial(i)) for i in range(6))
    exp_bound += F(2**6, factorial(6)) / (1 - F(2, 7))
    assert exp_bound < 8
    a = F(1, 2)
    assert -b * (1 + F(1, 16)) + b < 0 and 2 * b - a < 0
    tests = 0
    for s in range(1, 6):
        h = profile(s)
        mass = [F((x + s) % 5, 20) for x in range(9)]
        phi = [F((x + s) ** 3, 17) for x in range(9)]
        u = [F(x**2 - 1, 3) for x in range(9)]
        left = right = cost = raw = F(0)
        for x in range(9):
            if not mass[x]:
                continue
            for e in E:
                y = shift(x, e, 3)
                w = 1 + max(F(0), h[x] - h[y])
                alpha = min(mass[x], mass[y]) / mass[x]
                psi = abs(h[x] - h[y]) * e[0] / 2 - (u[y] - u[x])
                c = alpha * psi / w
                left += mass[x] * alpha * psi * phi[x]
                right -= mass[x] * w * c * (phi[y] - phi[x]) / 2
                cost += mass[x] * w * c * c
                raw += mass[x] * psi * psi
        assert left == right and cost <= raw and left != 0
        tests += 1
    print("two-site strict gap > 1/16 and matched-flux pairings:", tests)


def lazy_controls():
    # Direct enumeration of the marked lazy increments, including stays.
    choices = [(d, move) for d in E for move in (0, 1)]
    tests = 0
    for n in range(2, 5):
        pairs = [(E[0], d) for d in E]
        kernel = {pair: defaultdict(int) for pair in pairs}
        moments = {pair: 0 for pair in pairs}
        m2 = m4 = 0
        for seq in product(choices, repeat=n):
            end = tuple(sum(d[i] * move for d, move in seq) for i in range(2))
            m2 += norm2(end)
            m4 += norm2(end) ** 2
            for pair in pairs:
                e, d = pair
                score = sum(
                    64 * (2 * mi - 1) * (2 * mj - 1)
                    for i, (di, mi) in enumerate(seq)
                    for j, (dj, mj) in enumerate(seq)
                    if i != j and di == e and dj == d
                )
                kernel[pair][end] += score
                moments[pair] += score**2
        assert F(m2, 8**n) == F(n, 2)
        assert F(m4, 8**n) == F(n * n, 2)
        for e, d in pairs:
            direct = defaultdict(int)
            for seq in product(choices, repeat=n - 2):
                end = tuple(sum(a[i] * move for a, move in seq) for i in range(2))
                for point, sign in (
                    (end, 1),
                    (add(end, e), -1),
                    (add(end, d), -1),
                    (add(add(end, e), d), 1),
                ):
                    direct[point] += sign
            weighted = kernel[e, d]
            for point in set(direct) | set(weighted):
                assert F(weighted[point], 8**n * n * (n - 1)) == F(direct[point], 8 ** (n - 2))
            assert F(moments[e, d], 8**n * (n * (n - 1)) ** 2) <= F(512, n * (n - 1))
            tests += 1
    # (sqrt(8)*32*2^(3/8)*(4/3)/8)^8 < 40^8, checked without radicals.
    assert 8**4 * F(16, 3) ** 8 * 2**3 < 40**8
    print("lazy two-difference kernels and fourth moments:", tests)


def spatial_controls():
    count = 0
    for s in range(1, 6):
        h = profile(s)
        lam = F(1, s + 1)
        rho = 8 / (8 + lam)
        ns = [[shift(x, e, 3) for e in E] for x in range(9)]
        g = [[h[x] - h[y] for y in ns[x]] for x in range(9)]

        def vec_sum(arr):
            return tuple(sum(a[i] for a in arr) for i in range(2))

        def drift(arr):
            return vec_sum([mul(max(F(0), b), e) for b, e in zip(arr, E)])

        odd = [mul(F(1, 2), vec_sum([mul(b, e) for b, e in zip(row, E)])) for row in g]
        even = [mul(F(1, 2), vec_sum([mul(abs(b), e) for b, e in zip(row, E)])) for row in g]
        for x, row in enumerate(g):
            eps = F(2, 7)
            assert drift(row) == add(odd[x], even[x])
            assert (
                mul(
                    1 / (2 * eps),
                    sub(drift([eps * b for b in row]), drift([-eps * b for b in row])),
                )
                == odd[x]
            )
        term = odd
        u = [Z] * len(h)
        for m in range(1, 9):
            u = [add(a, mul(1 / (8 + lam), b)) for a, b in zip(u, term)]
            term = [
                mul(rho / 8, add(mul(4, term[x]), vec_sum([term[y] for y in ns[x]])))
                for x in range(9)
            ]
            for x in range(9):
                diff = [sub(u[y], u[x]) for y in ns[x]]
                lap = vec_sum(diff)
                assert sub(mul(lam, u[x]), lap) == sub(odd[x], term[x])
                left = add(
                    drift(g[x]), vec_sum([mul(1 + max(F(0), a), v) for a, v in zip(g[x], diff)])
                )
                right = add(
                    add(mul(lam, u[x]), term[x]),
                    add(even[x], vec_sum([mul(max(F(0), a), v) for a, v in zip(g[x], diff)])),
                )
                assert left == right
                count += 1
    print("spatial resolvent, perturbation and nonlinear residual checks:", count)


def other_controls():
    # Tail estimate constants: exponent with theta=1/(12c).
    assert F(1, 2 * 12) - F(3, 12**2) == F(1, 48)
    assert 2**2 * 2 < (7 - 4) ** 2 and 16 * (8 + 1) < 256
    # Exponential series bound e < 3 and simple geometric Volterra inversion.
    assert sum(F(1, factorial(i)) for i in range(5)) + F(1, 120) * F(6, 5) < 3
    for n in range(1, 15):
        lam = F(1, 11)
        # Polynomial u(t) = sum a_i t^i. Check -R'+lambda*u=u'.
        a = [F()] + [F((i * n) % 7 - 3, 4) for i in range(1, n + 1)] + [F()]
        r = [F()] + [-a[i] + lam * a[i - 1] / i for i in range(1, n + 2)]
        recover = [F()]
        for i in range(1, n + 2):
            recover.append(lam * recover[i - 1] / i - r[i])
        assert a == recover
        c = F(n + 1, n)
        unbiased = [c] * 4
        biased = [c + F(1, 2), c - F(1, 2), c, c]
        for rates, target in ((unbiased, Z), (biased, E[0])):
            assert all(q > 0 for q in rates)
            assert tuple(sum(q * e[i] for q, e in zip(rates, E)) for i in range(2)) == target
            assert mat(lambda i, j: sum(q * e[i] * e[j] for q, e in zip(rates, E))) == mat(
                lambda i, j: 2 * c * I[i][j]
            )
    print("clock-tail constants, Volterra inversion, and bias control: passed")


def deterministic_obstruction():
    # Work in units of 1/4 for the cycles. For the final hold compute
    # the excess bracket from the actual neighbor arrays at five points.
    tests = 0
    for side in (3, 4, 5, 8, 12, 16):
        word = ([E[0]] * (side - 1) + [E[2]]) * side
        x = 0
        h = [0] * (side**2)
        for _ in range(16 * side):
            seen = set()
            for e in word:
                assert x not in seen
                seen.add(x)
                h[x] += 1
                x = shift(x, e, side)
            assert len(seen) == side**2 and x == 0
        assert set(h) == {16 * side}
        h0 = F(sum(h), 4)
        assert h0 == 4 * side**3 and F(int(h0), 4) + F(4 * side**3, 3) <= h0
        H = int(h0) + side
        lam = F(1, H)

        def integrand(r):
            heights = [F(a, 4) for a in h]
            heights[0] += r

            def lin(site):
                out = Z
                for e in E:
                    gap = heights[site] - heights[shift(site, e, side)]
                    out = add(out, mul(gap / (2 * (8 + lam)), e))
                return out

            assert lin(0) == Z
            return sum(
                (heights[0] - heights[shift(0, e, side)])
                * norm2(sub(lin(shift(0, e, side)), lin(0)))
                for e in E
            )

        vals = [integrand(F(k * side, 4)) for k in range(5)]
        # Composite Simpson integration is exact on this cubic.
        integrated = F(side, 12) * sum(x * y for x, y in zip(vals, [1, 4, 2, 4, 1]))
        assert integrated == side**4 / (4 * (8 + lam) ** 2)
        tests += 1
    print("deterministic weighted-bracket obstruction, torus sizes:", tests)


def shell_controls():
    # Rational paths with continuous exits, upward jumps, a high excursion,
    # and a torus seam. Check all selected returns before using count tails.
    tests = inner = outer = high = 0
    side = 13
    for radius in (1, 2, 3):
        x, y = 0, shift(0, E[0], side)
        # Complete a long way around the horizontal torus back to x.
        for mode in ("outside", "inside", "high", "jump"):
            heights = [F(0)] * (side**2)
            pos = 0
            b = F(1)
            r = F(4)
            width = 2 * r + 8
            selected = 0
            records = []

            def take(direction, duration):
                nonlocal pos, selected
                d = F(duration)
                dst = shift(pos, direction, side)
                before = heights[pos]
                heights[pos] += d
                a, other = heights[pos], heights[dst]
                assert d > 0
                if pos == x and dst == y and b + r <= a <= b + 2 * r and other <= b:
                    selected += 1
                records.append((pos, dst, before, a, other))
                pos = dst

            if mode == "outside":
                # Raise the inner sites first, so an arrival from outside
                # can stay strictly above b all the way to the center.
                for j in range(radius):
                    take(E[1], F(1, 10) if j == 0 else 2)
                for j in range(radius):
                    take(E[0], 2)
                assert pos == x
            take(E[0], b + r - heights[x])
            start = len(records)
            if mode == "inside":
                take(E[1], F(1, 10))
            else:
                for j in range(1, side):
                    dt = F(1, 10) if j <= radius else F(2)
                    if j == radius + 1 and mode == "high":
                        dt = width + b + 1
                    if j == side - 1 and mode == "jump":
                        dt = F(1, 10)
                    take(E[0], dt)
            take(E[0], 1)
            assert selected == 2

            def distance(i):
                return max(min(v, side - v) for v in (i % side, i // side))

            segment = records[start:]
            if max(a for _, _, _, a, _ in segment) > b + width:
                assert sum(max(F(), a - o) for _, _, _, a, o in segment[:-1]) >= width - 2 * r
                high += 1
                continue
            crossings = []
            for i, (src, dst, old, a, other) in enumerate(segment):
                if old <= b < a:
                    crossings.append((i, src, "hold"))
                if a <= b < other:
                    crossings.append((i + 1, src, "jump"))
            i, src, kind = crossings[-1]
            if distance(src) <= radius:
                inner += 1
                if mode in ("inside", "jump"):
                    assert kind == "jump"
            else:
                outer += 1
                for k in range(1, radius + 1):
                    assert (
                        sum(
                            distance(u) == k and distance(v) == k - 1 and b < a <= b + width
                            for u, v, _, a, _ in segment[i:]
                        )
                        >= 1
                    )
            tests += 1
        for k in range(1, radius + 1):
            assert sum(distance(i) == k for i in range(side**2)) == 8 * k
    assert (tests, inner, outer, high) == (9, 6, 3, 3)
    assert F(1, 2) - F(1, 8) - F(1, 16) >= F(1, 4)
    assert (F(1, 4) - F(1, 64)) / 2 >= F(1, 10)
    assert 20**2 * 32 == 12800 and 32**6 > 2 * 12800 * 130 * 12
    assert sum(F(1, factorial(i)) for i in range(5)) > F(8, 3)
    # If the first selection is replaced by pure pathwise controls, a
    # single hold has zero exit count despite a compensator above r^2.
    assert (2 * r - r) + ((2 * r) ** 2 - r * r) / 2 > r * r
    print(
        "return segments: %d inside, %d outside, %d high | shell constants passed"
        % (inner, outer, high)
    )


def concentration_controls():
    # Constants after removing radicals in the support estimates.
    assert 2**3 * 4**2 * (F(32, 8) * F(3, 2)) ** 6 * 2**2 == 12**6 * 2**3
    assert 12**2 * 2 == 288 and 3 * 288 == 864
    assert F(5, 4) ** 3 < 2 and 8 * 4**3 * 3 * 3 == 4608 and 5 * 4608 <= 256**2
    # Vary the time of the largest occupation. The statistic can go down
    # after the range has grown. K=2 is crossed in both directions.
    visit = [0, 1, 2, 1, 0]
    h = [F(0)] * 25
    levels = []
    a = t = F()
    for i, dt in zip(visit, [1, 1, 1, 1, 12]):
        dt = F(dt)
        a += sum(square_plus(h[i] - h[shift(i, e, 5)], dt) for e in E)
        h[i] += dt
        t += dt
        eff = t * t / sum(x * x for x in h)
        assert t**6 <= 4608**2 * eff**7 * a**2
        levels.append(eff)
    assert levels[0] <= 2 < levels[2] and levels[-1] < 2
    print("constants and effective support re-entry:", [str(v) for v in levels])


def dyadic_controls():
    # Eight fine steps. The skew innovation (-1,-1,2) has conditional
    # mean zero. Past-dependent amplitudes test both projection and skew.
    length = 8
    nodes = {seq: [0] for seq in product(range(3), repeat=length)}
    for seq, sums in nodes.items():
        for j, move in enumerate(seq):
            amp = 1 + (sums[-1] + 2 * j) % 4
            sums.append(sums[-1] + amp * (-1, -1, 2)[move])
    total = len(nodes)
    data = {}
    for block in (1, 2, 4, 8):
        group = defaultdict(lambda: [0, 0, 0])
        fourth = 0
        for seq, sums in nodes.items():
            for i in range(0, length, block):
                delta = sums[i + block] - sums[i]
                row = group[seq[:i]]
                row[0] += 1
                row[1] += delta
                row[2] += delta**2
                fourth += delta**4
        assert all(first == 0 for count, first, second in group.values())
        v = {
            key: F(second * length, block * count)
            for key, (count, first, second) in group.items()
        }
        l2 = sum(
            F(count * block, total * length) * v[key] ** 2
            for key, (count, first, second) in group.items()
        )
        agg = F(fourth * length, block * total)
        assert l2 <= agg
        data[block] = v, l2, agg
    nonzero_skew = tests = 0
    for coarse, fine in ((2, 1), (4, 1), (4, 2), (8, 1), (8, 2), (8, 4)):
        vc, ec, uc = data[coarse]
        vf, ef, uf = data[fine]
        K = coarse // fine
        proj = cross2 = skew = linear = replace = 0
        projected = F()
        for seq, sums in nodes.items():
            for i in range(0, length, coarse):
                v = vc[seq[:i]]
                for j in range(i, i + coarse, fine):
                    w = vf[seq[:j]]
                    s = sums[j] - sums[i]
                    delta = sums[j + fine] - sums[j]
                    proj += (v - w) ** 2
                    cross2 += s * s * delta * delta
                    projected += s * s * w
                    linear += s**3 * delta
                    skew += s * delta**3
                    replace += (j - i) * v * v
        assert F(fine, length * total) * proj == ef - ec
        assert linear == 0 and cross2 == F(fine, length) * projected
        assert uc == uf / K + F(length, coarse * total) * (6 * cross2 + 4 * skew)
        assert F(6 * fine, length * coarse * total) * replace == 3 * (1 - F(1, K)) * ec
        nonzero_skew += skew != 0
        tests += 1
    assert nonzero_skew
    # Four-direction polarization and radial excess identity.
    for x, y in product(range(-5, 6), repeat=2):
        assert (x * x + y * y) ** 2 == F(2, 3) * (
            x**4 + y**4 + F((x + y) ** 4 + (x - y) ** 4, 4)
        )
    for a, b, c in [(1, 1, 0), (3, 2, -1), (1, 4, 2)]:
        v = [a, b, F(a + b, 2) + c, F(a + b, 2) - c]
        assert 2 * sum(z * z for z in v) == (a + b) ** 2 + 2 * (a * a + b * b + 2 * c * c)
    # Averaging two independent futures vs reusing one future.
    for past in range(-3, 4):
        future = [past + j for j in (-1, -1, 2)]
        assert F(sum(i * j for i, j in product(future, repeat=2)), 9) == past**2
        assert F(sum(i * i for i in future), 3) == past**2 + 2
    assert 8 * (F(1, 2) ** 2 + F(3, 2) ** 2) / 2 == 10
    print(
        "dyadic identities:",
        total,
        "martingale leaves,",
        tests,
        "mesh pairs, nonzero skew terms:",
        nonzero_skew,
    )


def forecast_convexity_controls():
    """Convexity at jumps across both corners."""

    def f(a, x):
        return a / 2 + x**2 / (2 * a) if abs(x) <= a else abs(x)

    def df(a, x):
        return max(-F(1), min(F(1), x / a))

    def gap(a, x, d):
        return f(a, x + d) - f(a, x) - df(a, x) * d

    tests = exits = 0
    for a in (F(1, 3), F(2), F(7, 2)):
        for i in range(-18, 19):
            x = a * i / 12
            assert 0 <= f(2 * a, x) - f(a, x) <= a / 2
            for j in range(-35, 36):
                d = a * j / 5
                cost = gap(a, x, d)
                assert cost >= 0
                if abs(x) <= a / 2:
                    assert cost >= d * d / (4 * max(a, abs(d)))
                    tests += 1
                    exits += abs(x + d) > a
    # A fixed width can have exactly zero jump cost outside its quadratic part.
    assert gap(F(2), F(4), F(1)) == 0
    # Keeping a instead of max(a,|d|) also fails.
    assert gap(F(2), F(0), F(16)) < 16**2 / 8

    # One-coordinate skeletons. At each jump update position first, then width.
    # Terminal values agree, but interim forecasts can overshoot by a large amount.
    comparisons = 0
    for marks in product((-1, 1), repeat=5):
        x = [0]
        for e in marks:
            x.append(x[-1] + e)
        y = [F(x[j]) + F(b) for j, b in enumerate((0, 7, -10, F(1, 3), 2, 0))]
        H = [max(abs(y[i] - x[i]) for i in range(j + 1)) for j in range(len(y))]
        for D in (1, 2, 4):
            a = [2 * (D + h) for h in H]
            cost = pair_cost = F()
            for u in range(len(marks)):
                J = f(a[-1], y[-1] - x[u]) - f(a[u], y[u] - x[u])
                nearby = F()
                for s in range(u + 1, len(y)):
                    d = y[s] - y[s - 1]
                    J -= df(a[s - 1], y[s - 1] - x[u]) * d
                    if abs(x[s - 1] - x[u]) <= D:
                        assert abs(y[s - 1] - x[u]) <= a[s - 1] / 2
                        nearby += d * d
                assert nearby <= 8 * (D + H[-1]) * J
                cost += nearby
                comparisons += 1
            for s in range(1, len(y)):
                weight = sum(abs(x[s - 1] - x[u]) <= D for u in range(s))
                pair_cost += weight * (y[s] - y[s - 1]) ** 2
            assert cost == pair_cost
    assert F(3, 4) / (1 - F(1, 2)) == F(3, 2)
    assert 8 * 3 * F(3, 2) == 36 and 4 * 36 == 12**2
    print(
        "adaptive convexity:",
        tests,
        "local jumps,",
        exits,
        "exits,",
        comparisons,
        "past-center bounds",
    )


def forecast_tree_controls():
    """Two discrete laws to check both conditional changes of measure.
    This tree tests forecast signs and history weights, not a PDMP time grid.
    """
    steps = 6
    paths = list(product((-1, 1), repeat=steps))

    def prob(prefix, step, model):
        # Odd under simultaneous reflection of all the past signs.
        tilt = (sum(prefix) + 2 * sum(prefix[-2:])) if model == 0 else -sum(prefix[::2])
        return F(16 + step * tilt, 32)

    def mass(path, model):
        value = F(1)
        for i, e in enumerate(path):
            value *= prob(path[:i], e, model)
        return value

    laws = [{path: mass(path, model) for path in paths} for model in (0, 1)]
    predictions = []
    for model, law in enumerate(laws):
        assert sum(law.values()) == 1 and min(law.values()) > 0
        forecasts = defaultdict(F)
        for path, weight in law.items():
            for i in range(steps + 1):
                forecasts[path[:i]] += sum(path) * weight
        for past in forecasts:
            forecasts[past] /= mass(past, model)
        assert forecasts[()] == 0
        predictions.append(forecasts)
    tests = mismatches = 0
    for own, other in ((0, 1), (1, 0)):
        z, z1 = predictions[own], predictions[other]
        drift = {}
        for past in z:
            if len(past) == steps:
                continue
            d = {e: z[past + (e,)] - z[past] for e in (-1, 1)}
            assert sum(prob(past, e, own) * d[e] for e in d) == 0
            drift[past] = sum((prob(past, e, other) - prob(past, e, own)) * d[e] for e in d)
        for past in drift:
            a = b = normalization = bad = F()
            for tail in product((-1, 1), repeat=steps - len(past)):
                path = past + tail
                p = laws[own][path] / mass(past, own)
                ratio = F(1)
                for j in range(len(past), steps):
                    ratio *= prob(path[:j], path[j], other) / prob(path[:j], path[j], own)
                q = laws[other][path] / mass(past, other)
                assert p * ratio == q
                normalization += p * ratio
                a += q * sum(drift[path[:k]] for k in range(len(past), steps))
                b += p * ratio * (sum(path) - z[past])
                bad += p * sum(drift[path[:k]] for k in range(len(past), steps))
            assert normalization == 1 and z1[past] - z[past] == a == b
            mismatches += bad != a
            tests += 1
    assert mismatches > 0
    print(
        "two-law conditional drift and likelihood:",
        tests,
        "splits |",
        mismatches,
        "failures using the wrong conditional law",
    )


def filter_controls():
    """Test filter bounds using rational bounds on the cosine."""

    def phi(R, t):
        return 2 * max(0, 1 - R * abs(t) / 2) - max(0, 1 - R * abs(t))

    def k(R, n):
        if n == 0:
            return 3 / (2 * pi * R)
        return R * (cos(n / R) - cos(2 * n / R)) / (pi * n * n)

    numeric = 0
    for R in (1, 2, 3, 5, 8):
        for i in range(-24, 25):
            t = F(i, 8 * R)
            assert phi(R, t) == min(1, max(0, 2 - R * abs(t)))
        row = {n: k(R, n) for n in range(-8 * R - 1, 8 * R + 2)}
        for i, j in product(range(-8 * R, 8 * R + 1), repeat=2):
            r = max(abs(i), abs(j))
            scale = R
            weight = 1
            while scale < r:
                scale *= 2
                weight /= 4
            # Reflection, coordinate exchange give the other three directions.
            diff = abs((row[i] - row[i + 1]) * row[j])
            assert diff <= 20 * weight / R**3
            assert diff <= (1 / (2 * R**3) if r <= 2 * R else 5 / (R * r * r))
            numeric += 1

    def cos_interval(t):
        assert 0 <= t <= 2
        hi = sum((-1) ** j * t ** (2 * j) / factorial(2 * j) for j in range(11))
        return hi - t**22 / factorial(22), hi

    def pi_k_interval(R, n):
        # Interval for pi*k_R(n), avoiding any floating point comparison.
        if not n:
            v = F(3, 2 * R)
            return v, v
        a, b = cos_interval(F(n, R))
        c, d = cos_interval(F(2 * n, R))
        return (a - d) * F(R, n * n), (b - c) * F(R, n * n)

    selected = 0
    for R in (4, 8, 12, 16):
        ints = [pi_k_interval(R, n) for n in range(R + 1)]
        lo = [pair[0] / 4 for pair in ints]  # pi < 4, numerator positive
        grad = [(ints[n][0] - ints[n + 1][1]) / 4 for n in range(R)]
        assert min(lo) >= F(1, 8 * R) and min(grad) >= 0
        assert min(grad[R // 4 :]) >= F(1, 144 * R * R)
        word = [(i, j if i % 2 == 0 else R - 1 - j) for i in range(R) for j in range(R)]
        assert len(set(word)) == R * R
        assert all(sub(b, a) in E for a, b in zip(word, word[1:]))
        lower = F()
        for idx, (x, y) in enumerate(word):
            if x < R // 2:
                continue
            assert (x + 1, y) not in word[:idx]
            # Lower convolution on the last quarter of this hold,
            # summing every completed site without restricting the subset.
            delta = sum(grad[x - u] * lo[abs(y - v)] for u, v in word[:idx]) / 2
            assert min(delta, F(1, 4)) >= F(1, 9216 * R)
            lower += F(1, 4) * min(delta, F(1, 4)) ** 2 / F(3, 2)
            selected += 1
        assert lower >= F(1, 12 * 9216**2)
    assert 4 * 2 * 144 * 8 == 9216
    assert F(1, 2) * F(1, 4) / F(3, 2) == F(1, 12)
    print(
        "filter bounds:",
        numeric,
        "floating kernel differences |",
        selected,
        "rational sweep holds on sides 4, 8, 12, 16",
    )


def likelihood_controls():
    tests = 0
    for p in (3, 4, 5, 9, 17, 32, 64):
        for i in range(-10, 11):
            x = F(i, 10 * p)
            increment = (1 + x) ** p - 1 - p * x
            assert 0 <= increment <= 2 * p * p * x * x
            if p == 3:
                assert increment == 3 * x * x + x**3
            assert F(1, p) + 1 - F(2, p) + F(1, p) == 1
            tests += 1
    # Use u log(u/v)-u+v <= u(u/v-1)-u+v.
    for i, j in product(range(1, 10), repeat=2):
        u, v = F(i, 3), F(j, 5)
        assert u * (u / v - 1) - u + v == (u - v) ** 2 / v
    # Powers of T and log T in kappa^2 R sqrt(T a_T) and p*kappa^2.
    assert 3 - 5 * F(11, 20) + F(3, 4) == 1
    assert 5 * F(3, 40) + F(1, 8) == F(1, 2)
    assert 1 - 6 * F(1, 6) == 0 and F(1, 6) < F(1, 4)
    assert 8 * 20**2 == 3200 and 5 * F(1, 20) == 6 * F(1, 24) == F(1, 4)
    for n in range(1, 13):
        u, v = F(1, 2 ** (2 * n * n + n)), F(1, 2 ** (2 * n * n))
        y = 2 ** (2 * n * n)
        assert u * y == F(1, 2**n) and v * y == 1
        assert u / v <= 1 and (1 - u) / (1 - v) <= 2
        for p in (2, 3, 4, 7, 12):
            assert u * (v / u) ** p == F(2) ** (-2 * n * n + (p - 1) * n)
            assert -2 * n * n + (p - 1) * n <= F((p - 1) ** 2, 8)
    print(
        "likelihood-power tests:",
        tests,
        "| comparison exponents, entropy algebra, rare-event controls passed",
    )


def loop_erasure_controls():
    """Test loop erasure on the plane. Keep the original times of the jumps."""
    paths = list(product(range(4), repeat=4))
    paths += [(0, 2, 1, 3) * 3 + (2, 1, 0), (0, 1) * 9, (0, 2, 0, 1, 3, 0, 0, 2, 1)]
    intervals = removed = nonempty = raw_fail = 0
    for k, word in enumerate(paths):
        x = [(0, 0)]
        ell = defaultdict(F)
        edge_max = defaultdict(F)
        g = []
        times = [F()]
        a = F()
        for i, m in enumerate(word):
            src = x[-1]
            dt = (F(2, 3), F(3, 2), F(1, 8), F(4, 9), F(2))[(i + k) % 5]
            if word == (0, 1) * 9:
                dt = F(8) if not i else F(1, 80)
            for e in E:
                dst = add(src, e)
                gap = ell[src] - ell[dst]
                a += square_plus(gap, dt)
                edge = tuple(sorted((src, dst)))
                edge_max[edge] = max(edge_max[edge], abs(gap), abs(gap + dt))
            ell[src] += dt
            times.append(times[-1] + dt)
            x.append(add(src, E[m]))
            g.append(ell[src] - ell[x[-1]])
        assert sum(v**3 for v in edge_max.values()) <= 3 * a
        # The unabridged sum can reuse the same high edge repeatedly.
        uphill_all = [max(-v, F()) for v in g if v < 0]
        raw_fail += sum(uphill_all) ** 3 > 3 * a * len(uphill_all) ** 2
        for left in range(len(word)):
            for right in range(left + 1, len(word) + 1):
                i = left
                kept = []
                while x[i] != x[right]:
                    j = max(t for t in range(i, right) if x[t] == x[i])
                    kept.append(j)
                    i = j + 1
                assert len({x[j] for j in kept} | {x[right]}) == len(kept) + 1
                assert len(kept) >= sum(map(abs, sub(x[right], x[left])))

                # Recompute telescope directly with residence on omitted loops.
                def height(site, time_index):
                    return sum(
                        times[i + 1] - times[i] for i in range(time_index) if x[i] == site
                    )

                clock = F()
                i = left
                for j in kept + [right]:
                    end = j + 1 if j != right else right
                    assert x[i] == x[j]
                    clock += height(x[i], end) - height(x[i], i)
                    i = end
                down = sum(max(g[j], F()) for j in kept)
                up = sum(max(-g[j], F()) for j in kept)
                count_up = sum(v <= 0 for v in g[left:right])
                assert 0 <= clock <= times[right] - times[left]
                assert down - up == height(x[left], left) + clock - height(x[right], right)
                assert up**3 <= 3 * a * count_up**2
                assert down <= max(ell.values()) + times[right] - times[left] + up
                for level in (F(1), F(3, 2), F(4)):
                    nlow = sum(v <= level for v in g[left:right])
                    assert len(kept) <= nlow + down / level
                intervals += 1
                nonempty += bool(kept)
                removed += len(kept) < right - left
    assert removed and raw_fail and nonempty
    assert F(3, 7) == F(1, 3) + F(2, 3) * F(1, 7)
    assert F(1, 6) + F(5, 6) * F(2, 5) == F(1, 2)
    assert F(5, 6) * F(3, 10) == F(1, 4)
    print(
        "loop erasure:",
        intervals,
        "intervals,",
        removed,
        "with deletions |",
        "failures charging repeated uphill edges:",
        raw_fail,
    )


def signed_lag_controls():
    """Discrete tower identity with truncation, dyadic endpoints and four copies."""
    steps = 8

    def rate(past):
        return F(sum(past) + 2 * sum(past[-2:]), 16)

    def nextprob(past, e):
        return (1 + e * rate(past)) / 2

    # Enumerate every future sign, retaining probabilities conditional on prefix.
    tree = list(product((-1, 1), repeat=steps))
    masses = defaultdict(F)
    terminal = defaultdict(F)
    for path in tree:
        p = F(1)
        for i, e in enumerate(path):
            p *= nextprob(path[:i], e)
        for j in range(steps + 1):
            masses[path[:j]] += p
            terminal[path[:j]] += sum(path) * p
    assert masses[()] == 1

    def avg(past, steps_ahead, fn):
        return (
            sum(
                masses[past + tail] * fn(past + tail)
                for tail in product((-1, 1), repeat=steps_ahead)
            )
            / masses[past]
        )

    tested = clipped = 0
    for H in (1, 2, 3):
        for past in masses:
            s = len(past)
            short = min(steps - s, H)
            first = avg(past, short, lambda z: sum(z) - sum(past))
            signed = low = F()
            covered = []
            u = H
            while s + u < steps:
                for r in range(s, min(s + u, steps - u)):
                    covered.append(r + u)

                    def proj(z):
                        val = avg(z, u, rate)
                        small = max(-F(1, 10), min(F(1, 10), val))
                        return small, val - small

                    small = avg(past, r - s, lambda z: proj(z)[0])
                    large = avg(past, r - s, lambda z: proj(z)[1])
                    assert abs(small) <= F(1, 10)
                    low += small
                    signed += large
                    clipped += bool(large)
                u *= 2
            assert covered == list(range(s + short, steps))
            assert terminal[past] / masses[past] - sum(past) == first + low + signed
            tested += 1
    assert clipped
    # Four independent vectors conditional on one common past.
    for m in range(-3, 4):
        samples = [(m - 1, 1), (m - 1, -2), (m + 2, 4)]

        def dot(a, b):
            return a[0] * b[0] + a[1] * b[1]

        val = sum(dot(a, b) * dot(c, d) for a, b, c, d in product(samples, repeat=4))
        assert F(val, 81) == (m * m + 1) ** 2
        assert F(sum(dot(a, a) ** 2 for a in samples), 3) > F(val, 81)
    print(
        "signed lag tower:",
        tested,
        "prefix/cutoff pairs |",
        clipped,
        "nonzero projected tails | four-future product passed",
    )


def level_flow_controls():
    """Check the jump selections by integrating each hold directly."""
    origin = (0, 0)
    east = (1, 0)
    shapes = [
        {origin},
        {east},
        {origin, east},
        {origin, east, (1, 1)},
        {origin, east, (0, 1), (1, 1)},
    ]
    words = list(product(range(4), repeat=3))
    words += [(0, 1) * 5, (0, 2, 1, 3) * 3, (0, 0, 1, 1) * 4]
    tests = internal = low = above = witnesses = 0
    for idx, word in enumerate(words):
        for S, z in product(shapes, (1, 2, 3)):
            h = defaultdict(F)
            k = len(S)
            pos = origin
            qout = qlow = qhigh = D = F()
            nout = nin = rises = 0
            for j, mark in enumerate(word):
                dt = (F(17, 11), F(29, 11), F(2, 11), F(3, 11))[(j + idx) % 4]
                a, b = h[pos], h[pos] + dt
                rises += pos in S and a <= z < b
                for e in E:
                    w = add(pos, e)
                    target = w in S and h[w] > z
                    # At a tie an open or closed integration endpoint costs zero.
                    points = sorted({a, b} | {r for r in (z, h[w]) if a < r < b})
                    for l, r in zip(points, points[1:]):
                        u = (l + r) / 2
                        source = pos in S and u > z
                        mass = (r - l) * (1 + max(0, u - h[w]))
                        if source and not target:
                            qout += mass
                            internal += w in S
                        if target and not source:
                            if u <= z:
                                assert mass == r - l
                                qlow += mass
                                low += 1
                            else:
                                assert pos not in S
                                qhigh += mass
                                above += 1
                h[pos] = b
                w = add(pos, E[mark])
                old = pos in S and h[pos] > z
                new = w in S and h[w] > z
                nout += old and not new
                nin += new and not old
                pos = w
                assert nout - nin == rises - int(new) <= k
                # Recompute lower and upper charges from all boundary edges.
                exterior = F()
                for y, e in product(S, E):
                    x = add(y, e)
                    if h[y] >= z:
                        D = max(D, h[y] - h[x])
                        if h[x] <= z:
                            assert qout >= ((h[y] - h[x]) ** 2 - (z - h[x]) ** 2) / 2
                            witnesses += 1
                    if x not in S:
                        t = max(F(), h[x] - z)
                        exterior += t + t * t / 2
                assert qlow <= 4 * k * D and qhigh <= exterior
                tests += 1
    assert min(above, internal, low, witnesses) > 0
    assert F(127, 128 * 256) > F(1, 260)
    assert F(96 + 14 + 80, 10**6) + 12 * F(3, 256) ** 2 < F(1, 260)
    assert F(1, 2) * F(1, 100) - 2 * F(1, 1000) > F(1, 400)
    # Extreme rounding and the earlier witness: height decreases, gap grows.
    for k, t in product((1, 2, 17, 200), (0, 1, 13)):
        g = F(10**6 * k * k + t, 1)
        a = g + F(t, 17)
        z = (a - g / (256 * k)) // 1
        B = 3 * g / (256 * k)
        assert 1 <= z and g / (256 * k) <= a - z <= g / (128 * k)
        assert (a - z) * (g - (a - z)) >= g * g / (260 * k)
        assert a + g / (256 * k) < z + 8 * g / (256 * k) and B >= 2
        assert 3 * 4 * k * (8 * g + B * B) + 14 * k + 80 * g * g / (10**6 * k) < g * g / (
            260 * k
        )
    assert F(2, 25000) == F(80, 10**6)
    # The final gaps can all vanish despite a positive entry compensator.
    path = [origin, east, (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1)]
    assert all(sub(x, y) in E for x, y in zip(path, path[1:]))
    a = defaultdict(F)
    cost = F()
    for x in path:
        dt = F(7 if x in E or x == origin else 1)
        if x in E and a[origin] > 6:
            cost += max(0, min(6, a[x] + dt) - a[x])
        a[x] += dt
    assert cost == 24 and all(a[x] == a[origin] for x in E)
    print(
        "level counts:",
        tests,
        "prefixes | internal exits:",
        internal,
        "low/high inputs:",
        low,
        above,
        "| lower charges:",
        witnesses,
    )


def first_passage_controls():
    """Test split-time rises, the local restriction and endpoint overshoot."""
    splits = crossings = changes = 0
    cases = list(product(range(4), repeat=4)) + [
        (0, 1) * 8 + (2, 2, 2),
        (2, 0, 3, 1) * 4 + (1, 1),
    ]
    for k, word in enumerate(cases):
        x = [(0, 0)]
        h = defaultdict(F)
        at = [dict(h)]
        gaps, clock = [], [F()]
        for i, mark in enumerate(word):
            dt = (F(7, 6), F(1, 5), F(3, 8), F(11, 2))[(i + k) % 4]
            u, v = x[-1], add(x[-1], E[mark])
            h[u] += dt
            gaps.append(h[u] - h[v])
            clock.append(clock[-1] + dt)
            at.append(dict(h))
            x.append(v)
        for left in range(len(word)):
            h0 = defaultdict(F, at[left])
            edge_mass = sum(
                max(F(), h0.get(add(u, e), 0) - h0[u]) ** 3 for u in at[left] for e in E
            )
            # Add the missing orientations with unvisited source.
            edge_mass += sum(
                h0[u] ** 3 for u in at[left] for e in E if add(u, e) not in at[left]
            )
            for r in (F(1, 2), F(1), F(3, 2), F(2)):
                splits += 1
                right = next(
                    (j for j in range(left + 1, len(x)) if norm2(sub(x[j], x[left])) > r * r),
                    None,
                )
                if right is None:
                    continue
                crossings += 1
                i = left
                kept = []
                while x[i] != x[right]:
                    j = max(j for j in range(i, right) if x[j] == x[i])
                    kept.append(j)
                    i = j + 1
                assert all(
                    norm2(sub(x[j], x[left])) <= (r + 1) ** 2 for i in kept for j in (i, i + 1)
                )
                up = [j for j in kept if gaps[j] < 0]
                split = [max(F(), h0[x[j + 1]] - h0[x[j]]) for j in up]
                extra = sum(
                    at[j][x[j + 1]] - h0[x[j + 1]] if x[j + 1] in at[j] else 0 for j in up
                )
                rise = sum(-gaps[j] for j in up)
                assert rise <= sum(split) + extra
                assert extra <= clock[right] - clock[left]
                changes += rise != sum(split)
                for d, p in ((F(1, 3), F(3, 2)), (F(3), F(1))):
                    med = sum(g for g in split if d < g <= p)
                    assert sum(split) <= d * len(up) + med + edge_mass / (p * p)
    assert changes
    assert F(100 + 206, 1000) < 1
    # Exponents in Hd/p and the sufficient truncation radius.
    assert F(3, 2) - F(1, 2) - F(3, 4) == F(1, 4)
    assert -3 * F(1, 2) + F(3, 2) == 0
    print(
        "first passage:",
        splits,
        "splits/radii,",
        crossings,
        "crossings,",
        changes,
        "with changed rises",
    )


def asymmetric_profile_controls():
    """Exact interval corners, reverse orientation and smoothed rows."""
    corners = reversed_fail = extensions = 0
    for n in (100, 128, 512, 4096, 10000):
        p = n + 2
        row = [0, 2 * n * n] + [n * (p - i) for i in range(2, p)]

        def coord(i):
            q, j = divmod(i, p)
            return q + (F() if j == 0 else F(1, 8) if j == 1 else F(1, 2) + F(j - 2, 2 * n))

        for i in (0, 1, 2, 3, n, p - 1):
            assert coord(i + p) == coord(i) + 1
            assert abs(coord(i) - F(i, p)) <= 1
            for signs in product((-1, 1), repeat=2):
                mu = sq = rev = F()
                for e, t in zip((-1, 1), signs):
                    w = 1 + max(0, row[i] - row[(i + e) % p] + F(t * n, 100))
                    step = coord(i + e) - coord(i)
                    mu += w * step
                    sq += w * step**2
                    rev += w * (coord(i - e) - coord(i))
                assert mu >= F(1, 16) and sq <= 10 * mu
                assert -mu / 32 + sq / 32**2 + F(1, 1024) < 0
                reversed_fail += rev < 0
                corners += 1
        if n >= 4096:
            assert 8 + F(n, 128) <= F(n, 100)
            z = (2 + 2 * n * n) - ((n * n + 127) // 128)
            assert (F(n * n, 128) - 4) * (z - 6) >= F(n**4, 100)
            assert 4 * (2 * n * n + n + 6 + (F(n * n, 128) + n + 5) ** 2 / 2) <= F(n**4, 1000)
    assert reversed_fail and (F(1, 32) - 10 * F(1, 32) ** 2) / 16 > F(1, 1024)
    assert F(129 - 1, 2) - 5 == 59 and 2 * 11 < F(59, 2)
    # A symmetric peak with both sides descending directly to minima
    # does not have a directed cycle bias.
    for n in (3, 4, 7, 12, 24):
        p = n + 2
        row = [0, 2 * n * n] + [n * (p - i) for i in range(2, p)]

        def cycle_ratio(values):
            q = F(1)
            for a, b in zip(values, values[1:] + values[:1]):
                q *= F(1 + max(0, a - b), 1 + max(0, b - a))
            return q

        assert cycle_ratio(row) > 1 and cycle_ratio(row[::-1]) < 1
        assert cycle_ratio([0, 2 * n * n]) == 1
        previous = None
        for r in range(1, p + 1):
            a = [F(sum(row[(i + j) % p] for j in range(r)), r) for i in range(p)]
            dx = [a[(i + 1) % p] - a[i] for i in range(p)]
            assert all(dx[i] == F(row[(i + r) % p] - row[i], r) for i in range(p))

            def layer(seq, width):
                assert sum(abs(v) > n for v in seq) <= 2 * width
                assert all(abs(v) <= n or abs(v) * width <= 2 * n * n for v in seq)
                assert sum(abs(v) ** 3 for v in seq) <= p * n**3 + F(16 * n**6, width**2)

            layer(dx, r)
            if previous is not None:
                dy = [x - y for x, y in zip(a, previous)]
                assert all(dy[i] == (row[(i + r - 1) % p] - previous[i]) / r for i in range(p))
                layer(dy, r - 1)
            previous = a
            extensions += p
        assert len(set(previous)) == 1
    # Powers in H=n^4 log n (up to rounding), T=C H n^6.
    assert F(10, 6) + F(4 * 5, 6) == 5 and F(2, 5) * 10 == 4
    assert 10 * F(1, 2) > 4 and 1 - F(2, 5) == F(3, 5)
    assert 1 - F(1, 2) - F(1, 4) == F(1, 4)
    print(
        "asymmetric profile:",
        corners,
        "drift corners,",
        reversed_fail,
        "negative after swapping the rates,",
        extensions,
        "averaged entries",
    )


def layer_construction_controls():
    """Small rectangles for the layer construction, not a large-n forecast test."""
    checks = 0
    for n in (2, 3, 4):
        p, W, M = n + 2, 1, 1
        width, height = M * p, W + 2 * p
        row = [0, 2 * n * n] + [n * (p - i) for i in range(2, p)]

        def target(x, y):
            r = abs(y) - W
            if r <= 0:
                return F(2 + row[x % p] + n * abs(y))
            if r <= p:
                return 2 + n * W + F(sum(row[(x + j) % p] for j in range(r)), r)
            return (2 + n * W + F(sum(row), p)) * F(2 * p - r, p)

        # Construct the outward path, sweep and return to the origin.
        origin = (0, 0)
        route = [origin]

        def go(x, y):
            a, b = route[-1]
            while a != x:
                a += 1 if x > a else -1
                route.append((a, b))
            while b != y:
                b += 1 if y > b else -1
                route.append((a, b))

        go(-width, -height)
        for y in range(-height, height + 1):
            go(route[-1][0], y)
            go(-route[-1][0], y)
        go(*origin)
        assert all(sub(y, x) in E for x, y in zip(route, route[1:]))
        cells = set(route[:-1])
        assert len(cells) == (2 * width + 1) * (2 * height + 1)
        field = {x: target(*x) for x in cells}
        assert max(field.values()) <= 3 * n * n
        jumps = 3 * n * n * (len(route) - 1)
        tiny = F(1, 16 * jumps)
        s = 10**9
        first = s - sum(field.values()) - tiny * jumps - F(1, 4)
        duration = first / (4 * s)
        assert F(24, 100) < duration < F(1, 4)

        def baseline(site):
            x, y = site
            if not y and -2 * s <= x <= 0:
                return duration * (1 if x in (-2 * s, 0) else 2)
            return F()

        support = cells | {add(x, e) for x, e in product(cells, E)}
        h = {x: baseline(x) for x in support}
        extra = defaultdict(F)
        elapsed = energy_added = collision_added = F()
        count = 4 * s

        def hold(x, dt):
            nonlocal energy_added, collision_added, elapsed, checks
            energy_added += sum(square_plus(h[x] - h[add(x, e)], dt) for e in E)
            collision_added += dt * (2 * h[x] + dt)
            elapsed += dt
            h[x] += dt
            assert first + energy_added <= 2 * (first + elapsed)
            assert first / 2 + collision_added <= first + elapsed
            assert count <= 16 * (first + elapsed)
            checks += 1

        for k in range(1, 3 * n * n + 1):
            seen = set()
            for x in route[:-1]:
                amount = min(F(1), max(F(), field[x] - k + 1)) if x not in seen else F()
                seen.add(x)
                count += 1
                if amount:
                    for e in E:
                        y = add(x, e)
                        gap = h[x] + amount - h[y]
                        assert gap <= max(0, field[x] - field.get(y, 0)) + 3
                        if k < field.get(y, 0) - 2:
                            assert gap <= 3
                hold(x, amount + tiny)
                extra[x] += tiny
            assert all(h[x] == baseline(x) + min(k, field[x]) + extra[x] for x in cells)
        hold(origin, F(1, 4))
        assert first + elapsed == s and count == 4 * s + jumps
        assert all(abs(h[x] - field[x]) < 1 for x in cells)
    print("layer construction: 3 small rectangles,", checks, "hold and budget checks")


def tilted_level_controls():
    """Tilted level tests. K and rise vary independently here."""

    def square(center, radius):
        for x, y in product(range(-radius, radius + 1), repeat=2):
            yield add(center, (x, y))

    def cone(x, center, K):
        r = max(map(abs, sub(x, center)))
        # Add clipped linear ramps, independently of the shell formula.
        return sum(min(F(1), max(F(), F(r - 2**j, 2**j))) for j in range(K)) / K

    edges = 0
    for K in range(1, 5):
        R = 2**K
        centers = [(0, 0), (1, 0), (0, 0), (-R, R // 2)]
        U = set().union(*(set(square(c, R)) for c in centers))
        values = {x: tuple(cone(x, c, K) for c in centers) for x in U}
        assert len(U) < 9 * R * R * len(centers)
        cost = single = F()
        for x in U:
            for e in E[::2]:
                y = add(x, e)
                if y not in U:
                    assert min(values[x]) == 1
                    continue
                a, b = values[x], values[y]
                delta = abs(min(a) - min(b))
                assert delta * K <= 1 and delta**2 <= sum((l - r) ** 2 for l, r in zip(a, b))
                cost += delta**2
                single += (a[0] - b[0]) ** 2
                edges += 1
        exact = sum(
            F(8 * r + 4, (K * 2**j) ** 2) for j in range(K) for r in range(2**j, 2 ** (j + 1))
        )
        assert single == exact <= F(16, K) and 0 < cost < len(centers) * single
        # Adding the dips could lose the linear energy bound for repetitions.
        assert 10**2 * single > F(16 * 10, K)

    tests = charged = repeats = vanished = higher = outside = tilted = 0
    words = list(product(range(4), repeat=3))
    words += [
        (0, 1) * 6 + (2, 3) * 3,
        (0, 2, 1, 3) * 3,
        (0, 0, 0, 1, 1, 1) * 2,
        (0, 0, 2, 1, 1, 3) * 3,
        (0, 1, 2, 3, 1, 0, 3, 2),
    ]
    far = (0,) * 10 + (1,) * 2
    words.append(far)
    for idx, word in enumerate(words):
        x = (0, 0)
        h = defaultdict(F)
        history = []
        maxima = defaultdict(F)
        groups = defaultdict(list)
        for j, mark in enumerate(word):
            dt = (F(10, 3), F(7, 11), F(13, 7), F(2, 9), F(17, 5))[(j + idx) % 5]
            if word == far:
                # First g=1 crossing at height 7/4 near the origin.
                # Much later, enter a tall site at distance 9 on the return.
                dt = {0: F(3, 4), 1: F(2), 9: F(4)}.get(j, F(1, 8))
            before = h[x]
            h[x] += dt
            history.append((x, before, h[x], {add(x, e): h[add(x, e)] for e in E}, mark))
            for e in E:
                y = add(x, e)
                edge = tuple(sorted((x, y)))
                for g in (1, 2, 4):
                    if maxima[edge] < g <= h[x] - h[y]:
                        top = h[y] + g
                        i = (4 * top) // g - 2
                        z = F(i * g, 4)
                        assert F(g, 2) <= top - z < F(3 * g, 4) and h[y] < z
                        groups[g, i].append((x, y, j, top))
                maxima[edge] = max(maxima[edge], abs(h[x] - h[y]))
            x = add(x, E[mark])
        for (g, i), group in groups.items():
            z = F(i * g, 4)
            centers = [item[0] for item in group]
            repeats += len(centers) > len(set(centers))
            assert len({tuple(sorted((x, y))) for x, y, _, _ in group}) == len(group)
            for x, y, j, top in group:
                charged += 1
                vanished += abs(h[x] - h[y]) < g
                higher += any(h.get(add(x, e), 0) > h[x] for e in E)
                assert all(
                    nbrs[y] <= top - g for pos, _, _, nbrs, _ in history[: j + 1] if pos == x
                )
            # Smaller, nonasymptotic radii and larger tilts exercise the entry terms.
            K = 1 + (i + idx) % 2
            B = F(g * K, 2)
            U = set().union(*(set(square(c, 2**K)) for c in set(centers)))
            levels = {x: z + B * min(cone(x, c, K) for c in set(centers)) for x in h}
            outgoing, incoming, extra = defaultdict(F), defaultdict(F), defaultdict(F)
            nout = nin = continuous = 0
            for x, l, r, nbrs, mark in history:
                continuous += l <= levels[x] < r
                for y, v in nbrs.items():
                    # Trapezoids split at both possible breakpoints.
                    cuts = sorted({l, r} | {t for t in (v, levels[x]) if l < t < r})
                    for a, b in zip(cuts, cuts[1:]):
                        excess = (b - a) * (max(0, a - v) + max(0, b - v)) / 2
                        active = a >= levels[x]
                        if active and v <= levels[y]:
                            outgoing[x, y] += b - a + excess
                        elif not active and v > levels[y]:
                            incoming[x, y] += b - a
                            extra[x, y] += excess
                            outside += y not in U
                            tilted += excess > 0
                y = add(x, E[mark])
                old, new = r > levels[x], nbrs[y] > levels[y]
                nout += old and not new
                nin += new and not old
                assert nout - nin == continuous - int(new)
            assert continuous <= len(U) + sum(v >= z + B for v in h.values())
            assert all(outgoing[x, y] >= F(g * g, 8) for x, y, _, _ in group)
            assert sum(outgoing.values()) >= F(len(group) * g * g, 8)
            for (x, y), t in incoming.items():
                jump = levels[x] - levels[y]
                J = maxima[tuple(sorted((x, y)))]
                assert extra[x, y] <= max(F(), jump) ** 2 / 2
                assert t <= max(F(), jump + J) <= (2 * g if J < g else 2 * J)
            assert sum(extra.values()) <= F(8 * len(group), K) * B * B
            S = sum(v for v in maxima.values() if v >= g)
            assert (
                sum(incoming.values())
                <= 8 * g * (len(U) + sum(v >= z + B for v in h.values())) + 4 * S
            )
            tests += 1
    assert min(repeats, vanished, higher, outside, tilted) > 0
    print(
        "tilted tests:",
        edges,
        "grid edges,",
        tests,
        "bands,",
        charged,
        "exit charges | repeated centers, vanished gaps, higher neighbors,",
        "exterior entries, positive tilted inputs:",
        repeats,
        vanished,
        higher,
        outside,
        tilted,
    )


def dyadic_mass_controls():
    """Constants, incidence sums, dyadic absorption and the cutoff."""
    delta = F(1, 10**6)
    assert F(24 + 120, 10**6) + F(234, 2**12) < F(1, 16)
    assert 2 + 3 * 8 == 26 and 16 * 26 * 4 == 1664 and 16 * 12 * 4 == 768
    assert 2 * 2 * 1664 == 6656 and 2 * 2 * 768 == 3072
    assert 16 / delta + 6656 <= (1 - 3072 * delta) * 2 * 10**7
    assert (delta * 1000) ** 2 == F(1, 10**6)
    assert F(1, 2 * 10**3) ** 2 / 32 > F(1, 10**5) ** 2
    assert 3 + 3 - 60 < -25 and F(1, 1 - F(1, 4)) == F(4, 3)
    checks = 0
    for k in range(2, 11):
        b = 2**k
        scales = [b * 2**j for j in range(6)]
        assert sum(F(b, g) for g in scales) < 2
        for h in (b - 1, b, b + F(1, 3), 3 * b, 7 * b, 13 * b + 1, 32 * b, 49 * b):
            if h >= b:
                assert h <= 2 * sum(g for g in scales if h >= g)
            for g in scales:
                B = F(g, 3)
                bands = sum(h >= B + F(i * g, 4) for i in range(2, 4 * 50))
                assert bands * g <= 4 * h * int(h >= B)
            for ratio in (delta, F(1, 9), F(3, 4)):
                assert sum(g for g in scales if h >= ratio * b * g) <= 2 * h / (ratio * b)
            checks += 1
    # The two dyadic costs and the averaging trick with ties, tails and padding.
    for m, rootL, bstar in product((2, 7, 12), (1, 2, 5), (7, 24)):
        M = (m * bstar + rootL - 1) // rootL
        for arr in ([0], [17, 17, 17, 17], [120] + [4] * 200, list(range(45))):
            mass = sum(sorted(arr, reverse=True)[:M])
            U = F(mass, M)
            w = U / rootL
            assert M >= m and M <= F(2 * m * bstar, rootL)
            u = 1 + 2 * w + bstar
            assert u * u >= bstar * w and rootL * u > U
            assert sum(x for x in arr if x >= rootL * u) <= mass
            assert F(mass, m) / u <= 2 * bstar * w / u
            assert sum(4**i for i in range(12) if m * 4**i < mass) <= F(4 * mass, 3 * m)
            checks += 1
    print(
        "dyadic mass:", checks, "tail and averaging examples | absorption and exponents passed"
    )


def admissible_strip_controls():
    """Exact checks of the modified transverse extension, including both tapers."""
    tests = stages = 0
    for n in (2, 3, 5, 7):
        W, p, width = 2, n + 2, n + 2
        B, U = 2 + (W + 4) * n * n, W + n * n
        unit = 2 ** (n * n)
        period = [0, 2 * n * n] + [n * (p - i) for i in range(2, p)]

        # Store B*unit times the array as integers.
        def entry(i, q):
            weight = max(0, B - max(0, abs(i) - width))
            peak = 2 + period[i % p] + n * n * W
            q = abs(q)
            if q <= W:
                v = unit * (2 + period[i % p] + n * n * q)
            else:
                v = max(0, B * unit - (B - peak) * 2 ** (U - min(q, U)) - unit * max(0, q - U))
            return weight * v

        for q in range(U + B + 1):
            for i in range(-width - B, width + B + 1):
                z = entry(i, q)
                step = entry(i, q + 1) - z
                drop = z - min(entry(i + a, q + b) for a, b in E)
                assert 0 <= z <= B**2 * unit
                assert step >= -B * unit and drop <= 4 * max(0, step) + 2 * B * unit
                if q <= W and abs(i) < width:
                    assert step >= n * n * B * unit
                    assert (
                        entry(i + 1, q) - z == (period[(i + 1) % p] - period[i % p]) * B * unit
                    )
                if q == U + B or abs(i) == width + B:
                    assert not z
                tests += 1
        for i, q in (
            (0, 0),
            (1, 0),
            (2, W),
            (1, W + 1),
            (width + 1, U),
            (width + B - 1, U + 1),
        ):
            target = F(entry(i, q), B * unit)
            current = F(1, 2)
            for k in range(B):
                for partial in (F(0), F(1, 3), F(1)):
                    now = current + partial * target / B + F(1, 8)
                    assert abs(now - k * target / B) < 2
                    stages += 1
                current += target / B
            assert current + F(1, 8) + F(1, 4) - target < 2
    for k in (1, 2, 19, 10**6):
        g = 10**6 * k * k
        assert F(g - 6, 4) - k - 4 > F(g, 256 * k)
    assert 10 + 9 < 21 and 10 + 7 < 21 and F(257 - 1, 2) - 10 == 118
    assert 2 * 21 < F(118, 2) and 21 * F(2, 5) < 10 < F(21, 2) < 11
    radius = F(21, 2)
    assert radius - 1 < F(21, 2) < radius - 1 + 2 and F(21, 4) > 2
    assert 10 + 1 > radius and 4 + F(4096, 128) <= F(4096, 100)
    # The vertical ray retains a strict margin
    # after the adverse tube perturbations at both endpoints.
    for g in (10**6, 7 * 10**6, 10**12):
        k = 1
        while k * k * 10**6 <= g:
            assert F(g - 6, 4) - k - 4 > F(g, 256 * k)
            k += 1
    print(
        "admissible strip:",
        tests,
        "sites,",
        stages,
        "proportional stages | ray and stop constants passed",
    )


def high_component_controls():
    """Geometry and constants for disconnected exterior branches."""
    cases = boundary = remote = 0

    def radius(x):
        return max(map(abs, x))

    for q in (1, 2, 3):
        r, R = 2**q, 4**q
        Q = set(product(range(-R, R + 1), repeat=2))
        assert len(Q) <= 9 * R * R

        def ramp(k):
            return sum(min(F(1), max(F(), F(k - 2**j, 2**j))) for j in range(q, 2 * q)) / q

        energy = sum((8 * k + 4) * (ramp(k + 1) - ramp(k)) ** 2 for k in range(R + 1))
        assert ramp(r) == 0 and ramp(R) == 1 and energy <= F(16, q)
        assert sum(add(x, e) not in Q for x, e in product(Q, E)) == 8 * R + 4
        # Positive excess above the exterior level, with a remote island.
        for lengths in ((1, 2, 3, 4), (0, 0, 0, 0), (2, 7, 0, 5)):
            high = {mul(t, e) for e, l in zip(E, lengths) for t in range(R + 1, R + l + 1)}
            high.update([(R + 12, R + 12), (R + 12, R + 13)])
            unseen = high.copy()
            S = set(Q)
            front = [x for x in Q if radius(x) == R]
            while front:
                x = front.pop()
                for e in E:
                    y = add(x, e)
                    if y in unseen:
                        unseen.remove(y)
                        S.add(y)
                        front.append(y)
            assert len(unseen) == 2 and len(S - Q) == sum(lengths)
            for x, e in product(S, E):
                y = add(x, e)
                if y not in S:
                    assert y not in high and radius(x) >= R
                    boundary += 1
            assert len(S - Q) <= (8 * R + 4) * max(lengths)
            remote += len(unseen)
            cases += 1

    # Variable thresholds can give positive excess even when the source
    # does not yet qualify as high. Replacing the exterior by the bare
    # square can instead leave a source ABOVE its threshold.
    def excess_entry(source_lo, source_hi, destination, src_z, dst_z, source_outside):
        # An exterior source stays outside the selected set regardless of its height.
        if destination <= dst_z:
            return F()
        end = source_hi if source_outside else min(src_z, source_hi)
        if end <= source_lo:
            return F()
        return hazard_pieces((source_lo - destination,) * 4, end - source_lo) / 4 - (
            end - source_lo
        )

    assert excess_entry(F(1), F(6), F(3), F(4), F(2), False) == F(1, 2)
    # With destination already at 6 the excursion comes back across
    # the boundary when the exterior source grows from 6 to 10.
    assert excess_entry(F(6), F(10), F(6), F(5), F(5), True) == 8
    assert excess_entry(F(6), F(10), F(6), F(5), F(5), False) == 0
    assert 12 * 257 * F(1, 10**7) + F(24 + 120, 10**6) < F(1, 8)
    assert F(1, 100) ** 2 * F(1, 1000) == F(1, 10**7)
    assert 3 * F(1, 2) - 2 < 0 and F(3, 2) * F(1, 2) + 1 - 2 < 0
    assert 3 * F(1, 4) - 1 < 0 and F(3, 2) * F(1, 4) - 1 < 0
    assert 6 - 60 < -25 and 2**6 > 16
    print(
        "high components:",
        cases,
        "squares,",
        boundary,
        "boundary edges,",
        remote,
        "remote sites excluded | cluster constants passed",
    )


# 3. Crossings, reflections and clock comparisons


def plus(x, d):
    return (x[0] + d[0], x[1] + d[1])


def trace(word, width):
    """Return vertices, then each axis's list of (arrival index, sign)."""
    x = [(0, 0)]
    last = [0, 0]
    hits = [[], []]
    for j, e in enumerate(word, 1):
        x.append(plus(x[-1], e))
        for i in (0, 1):
            diff = x[-1][i] - last[i]
            assert abs(diff) <= width
            if abs(diff) == width:
                hits[i].append((j, diff // width))
                last[i] += diff
    return x, hits


def skeleton_checks():
    clocks = coarse = intervals = 0
    for letters in product(E, repeat=6):
        for r in (1, 2, 3):
            x, hits = trace(letters, r)
            _, big = trace(letters, 2 * r)
            for i in (0, 1):
                subtotal = 0
                reduced = []
                for j, s in hits[i]:
                    subtotal += s
                    if abs(subtotal) == 2:
                        reduced.append((j, subtotal // 2))
                        subtotal = 0
                assert reduced == big[i]
                coarse += len(reduced)
                for k in range(len(x)):
                    sign_sum = sum(s for t, s in hits[i] if t <= k)
                    assert abs(x[k][i] - r * sign_sum) < r
                    clocks += 1
                # A forced run towards the nearer endpoint always suffices.
                offset = x[-1][i] - r * sum(s for _, s in hits[i])
                step = E[2 * i + int(offset < 0)]
                n = r - abs(offset)
                assert 1 <= n <= r
                _, forced = trace(letters + (step,) * n, r)
                assert forced[i][:-1] == hits[i] and forced[i][-1][0] == 6 + n
                intervals += 1
    assert coarse
    # AM-GM estimate for the forced holding-time windows.
    for r in (1, 2, 3, 6, 17, 100):
        offsets = {plus((j, 0), e) for j in range(-r + 1, r) for e in E + ((0, 0),)}
        assert len(offsets) <= 10 * r
        assert sum((abs(a) + abs(b)) ** 3 for a, b in offsets) <= 10 * r**4
        for k in range(1, r + 1):
            vals = [F((j + r) ** 2, 4) for j in range(k)]
            assert sum(v * v for v in vals) <= 80 * r**4
            rates = [r + 8 + 8 * v for v in vals]
            assert sum(x * x for x in rates) <= (162 + 128 * 5 * 80) * r**4 < 256**2 * r**4
            # Use the padded r-factor product, not a k-factor average.
            p = 1
            for x in rates:
                p *= x
            assert p * p <= (256**2 * r**3) ** r and all(x >= r for x in rates)
    assert 10 * 2 <= 80 // 4 and 3 * 256 <= 1024
    print(
        "coordinate exits:",
        clocks,
        "prefixes,",
        coarse,
        "coarse marks,",
        intervals,
        "forced completions | window constants passed",
    )


def density(x, times):
    """Pair (product of rates, integrated hazard) for a stopped path."""
    h = defaultdict(F)
    rate, hazard = F(1), F()
    for u, v, t in zip(x, x[1:], times):
        for e in E:
            gap = h[u] - h[plus(u, e)]
            hazard += t + (max(F(), gap + t) ** 2 - max(F(), gap) ** 2) / 2
        h[u] += t
        rate *= 1 + max(F(), h[u] - h[v])
    return rate, hazard


def reflect(x, hits, counts):
    end, i = max((hits[i][k - 1][0], i) for i, k in enumerate(counts) if k)
    assert end == len(x) - 1
    old = hits[i][counts[i] - 2][0] if counts[i] >= 2 else 0
    level = x[old][i]
    b = max(j for j in range(end) if x[j][i] == level)
    assert b >= old

    def mirror(u):
        y = list(u)
        y[i] = 2 * level - y[i]
        return tuple(y)

    y = x[: b + 1] + [mirror(u) for u in x[b + 1 :]]
    return y, i, b, mirror


def mirror_score(x, times, b, mirror):
    # Keep the old profile fixed through the entire departure hold.
    old = defaultdict(F)
    for j in range(b + 1):
        old[x[j]] += times[j]

    def rate(h, u, v):
        return 1 + max(F(), h[u] - h[v])

    u, v = x[b : b + 2]
    departure = rate(old, u, mirror(v)) / rate(old, u, v)
    ratio, delta = departure, F()
    post = defaultdict(F)
    for j in range(b + 1, len(times)):
        u, v, t = x[j], x[j + 1], times[j]

        def diff(w, changed):
            f = mirror if changed else lambda a: a
            return old[f(u)] - old[f(w)] + post[u] - post[w]

        for e in E:
            w = plus(u, e)
            for changed, sign in ((True, 1), (False, -1)):
                d = diff(w, changed)
                # Independently integrate the excess rate by split trapezoids.
                mid = max(F(), min(t, -d))
                delta += sign * (t - mid) * (max(F(), d + mid) + max(F(), d + t)) / 2
        ratio *= (1 + max(F(), diff(v, True) + t)) / (1 + max(F(), diff(v, False) + t))
        post[u] += t
    return ratio, delta, departure


def reflection_checks():
    tests = changed_hazard = changed_departure = overlap = 0
    durations = (F(5, 3), F(2, 7), F(11, 9), F(1, 8), F(7, 4), F(5, 11))
    for n in range(2, 7):
        for word in product(E, repeat=n):
            # Representatives of both orientations; restrict the longer runs.
            if n >= 5 and word[0] != E[0]:
                continue
            for r in (1, 2, 3):
                x, hits = trace(word, r)
                for k1, k2 in ((2, 0), (0, 2), (2, 2), (4, 0), (0, 4)):
                    ks = (k1, k2)
                    if not all(len(h) >= k for h, k in zip(hits, ks)):
                        continue
                    if max(h[k - 1][0] for h, k in zip(hits, ks) if k) != n:
                        continue
                    y, i, b, mirror = reflect(x, hits, ks)
                    word2 = tuple((v[0] - u[0], v[1] - u[1]) for u, v in zip(y, y[1:]))
                    assert all(e in E for e in word2)
                    y2, hits2 = trace(word2, r)
                    assert y == y2 and reflect(y, hits2, ks)[:3] == (x, i, b)
                    for a in (0, 1):
                        assert [t for t, s in hits2[a]] == [t for t, s in hits[a]]
                        for j, (_, s) in enumerate(hits[a]):
                            assert hits2[a][j][1] == (-s if a == i and j == ks[a] - 1 else s)
                    times = durations[:n]
                    p, h = density(x, times)
                    q, g = density(y, times)
                    ratio, delta, departure = mirror_score(x, times, b, mirror)
                    assert ratio == q / p and delta == g - h
                    changed_hazard += delta != 0
                    changed_departure += departure != 1
                    overlap += any(b < t < n for t, s in hits[1 - i])
                    # Formal weights A=p*exp(-h), B=q*exp(-g).
                    # Check (A+B)(A-B)=A^2-B^2 coefficient by coefficient.
                    coeff = defaultdict(F)
                    for a, t in ((p, h), (q, g)):
                        for d, w in ((p, h), (-q, g)):
                            coeff[t + w] += a * d
                    coeff[2 * h] -= p * p
                    coeff[2 * g] += q * q
                    assert not any(coeff.values())
                    tests += 1
    x, hits = trace((E[0], E[1]), 1)
    y, _, b, mirror = reflect(x, hits, (2, 0))
    assert b == 1 and mirror_score(x, (F(1), F(1)), b, mirror) == (F(2), 0, F(2))
    assert density(y, (F(1), F(1))) == (4, density(x, (F(1), F(1)))[1])
    assert changed_hazard and changed_departure and overlap
    print(
        "last excursion:",
        tests,
        "stopped paths,",
        changed_hazard,
        "hazard changes,",
        changed_departure,
        "departure changes,",
        overlap,
        "intervening other-axis hits",
    )


def word_checks():
    tests = nonuniform = 0
    for k in (1, 2, 3):
        words = list(product((-1, 1), repeat=2 * k))
        for m in range(4):

            def mass(w):
                # Average over coordinate reflections and interchange.
                def base(a, b):
                    return 1 + m * (sum(a) + b[-1] + 2 * a[0] * b[0]) ** 2

                x, y = w[:k], w[k:]
                return sum(
                    base(tuple(i * t for t in a), tuple(j * t for t in b))
                    for (a, b) in ((x, y), (y, x))
                    for i, j in product((-1, 1), repeat=2)
                )

            raw = {w: mass(w) for w in words}
            p = {w: F(t, sum(raw.values())) for w, t in raw.items()}
            power = F()
            for mask in product((0, 1), repeat=2 * k):
                if not any(mask):
                    continue
                moment = F()
                for w in words:
                    sign = 1
                    for a, b in zip(w, mask):
                        if b:
                            sign *= a
                    moment += p[w] * sign
                if sum(mask[:k]) % 2 or sum(mask[k:]) % 2:
                    assert moment == 0
                power += moment**2
            agree = sum(u * v for a, u in p.items() for b, v in p.items() if a == b)
            assert power == 4**k * agree - 1 >= 0
            assert (sum(abs(t - F(1, len(p))) for t in p.values())) ** 2 <= power
            nonuniform += bool(power)
            tests += 1
    # Repeating a fair bit along an axis passes one-letter fairness.
    assert 4**2 * F(1, 4) - 1 == 3 and nonuniform
    # Scalar clock transforms from an exactly enumerated two-point mixture.
    assert (F(1, 4) ** 2 + F(3, 4) ** 2) / 2 > ((F(1, 4) + F(3, 4)) / 2) ** 2
    # Many rapid cancellations need not contribute a terminal second moment.
    for k in (1, 2, 8, 32):
        word = (E[0], E[1]) * (k * k)
        x, h = trace(word, 1)
        assert x[-1][0] == 0 and len(h[0]) == 2 * k * k
    print(
        "replica and Walsh identities:",
        tests,
        "laws,",
        nonuniform,
        "nonuniform | clock mixture and cancelling runs passed",
    )


def stopped_tail_checks():
    tests = terms = 0
    for word in product(E, repeat=5):
        for r in (1, 2):
            x, hits = trace(word, r)
            bits = [s for _, s in hits[0]]
            for K in (0, 1, 2, 3):
                value = 0
                for j in range(K + 1, len(bits) + 1):
                    value += 1 + 2 * sum(bits[K : j - 1]) * bits[j - 1]
                    t = hits[0][j - 1][0]
                    _, prefix = trace(word[:t], r)
                    y, _, b, _ = reflect(x[: t + 1], prefix, (j, 0))
                    assert y[-1][0] - x[t][0] == -2 * r * bits[j - 1]
                    assert x[: b + 1] == y[: b + 1]
                    terms += 1
                assert value == sum(bits[K:]) ** 2
                tests += 1
    samples = [(a, a * c, b, b * c) for a, b, c in product((-1, 1), repeat=3)]
    assert len(set(w[:2] for w in samples)) == len(set(w[2:] for w in samples)) == 4
    assert all(a * b * c * d == 1 for a, b, c, d in samples)
    assert sum(a == b and c == d for a, b, c, d in samples) == 4
    print(
        "stopped square:",
        tests,
        "cases,",
        terms,
        "stopped terms | correlated two-axis control passed",
    )


def low_checks():
    """Test strict lower sets including zero threshold, and the rim issue."""

    def height(x, q, u):
        r = 2**q
        dist = max(map(abs, x))
        slope = sum(max(F(), min(F(1), F(dist - 2**j, 2**j))) for j in range(q, 2 * q))
        return u * (1 - slope / q)

    tests = charges = tilted = fresh = 0
    paths = list(product(E, repeat=3))
    paths.extend([(E[0],) * 7 + (E[1],) * 4, (E[0], E[1]) * 5, (E[0], E[2], E[1], E[3]) * 3])
    g = F(2)
    z, u = g / 2, 3 * g / 4
    q = 1
    for ix, word in enumerate(paths):
        h = defaultdict(F)
        entry, base, extra = defaultdict(F), defaultdict(F), defaultdict(F)
        pos = (0, 0)
        nin = nout = cont = 0
        for j, mark in enumerate(word):
            t = (F(1, 4), F(7, 2), F(4, 5), F(3, 2))[(j + ix) % 4]
            a, b = h[pos], h[pos] + t
            v = height(pos, q, u)
            cont += a < v <= b
            for e in E:
                dst = plus(pos, e)
                w = height(dst, q, u)
                target = h[dst] < w
                cuts = sorted({a, b} | {s for s in (v, h[dst]) if a < s < b})
                for left, right in zip(cuts, cuts[1:]):
                    middle = (left + right) / 2
                    p = max(F(), middle - h[dst])
                    if middle < v and not target:
                        base[pos, dst] += right - left
                        extra[pos, dst] += p * (right - left)
                        tilted += p > 0
                        fresh += w == h[dst] == 0
                    elif middle >= v and target:
                        entry[pos, dst] += (1 + p) * (right - left)
                assert base[pos, dst] <= v
                assert extra[pos, dst] <= max(F(), v - w) ** 2 / 2
            h[pos] = b
            y = plus(pos, mark)
            new = h[y] < height(y, q, u)
            nin += b >= v and new
            nout += b < v and not new
            assert nin - nout == int(new) - 1 + cont
            pos = y
            for top in list(h):
                if h[top] < z + g / 2 or max(map(abs, top)) > 2**q:
                    continue
                for e in E:
                    low = plus(top, e)
                    if h.get(low, 0) <= z and height(low, q, u) > z:
                        assert entry[top, low] >= g * g / 32
                        charges += 1
            tests += 1
    assert charges and tilted and fresh
    # At the inner rim a steep taper can miss an unadjusted level z.
    assert height((3, 0), 1, u) < z
    assert F(6, 1000) < F(1, 4) and F(144, 10**6) < F(1, 32)
    for q in range(1, 7):
        r = 2**q
        assert 4 * (2 * r + 1) ** 2 <= 36 * r * r
        assert F(36 * r * r * q, 10**6) < (F(q * r, 4)) ** 2
    print(
        "compact lower thresholds:",
        tests,
        "prefixes,",
        charges,
        "edge charges,",
        tilted,
        "tilted exits,",
        fresh,
        "fresh boundary exits",
    )


def taller_strip_checks():
    """Test both baselines in exact integer units."""
    tests = rays = phases = 0
    for n, raised in product((2, 3, 4), (0, 1)):
        m = n * n
        B = 2 + m * (m + 1) // 2
        cap = B * (1 + raised)
        width = n + 2
        period = [0, 2 * m] + [n * (width - j) for j in range(2, width)]
        # Units are 1/(m*cap). One central period and both tapers.
        unit = m * cap

        def alpha(i):
            return max(0, cap - max(0, abs(i) - width))

        def a(i, v):
            v = abs(v)
            d = max(0, m - v)
            row = (
                m * (cap - d * (d + 1) // 2) + period[i % width] * d
                if v <= m
                else m * max(0, cap + m - v)
            )
            return alpha(i) * row

        def site(i, v):
            return F(a(i, v), unit)

        for i in range(-width - cap, width + cap + 1):
            for v in range(m + cap + 1):
                d = max(0, m - v)
                z = a(i, v)
                drop = z - min(a(i + j, v + l) for j, l in E)
                assert 0 <= z <= (cap + 2) * unit
                assert drop <= 2 * alpha(i) * d * m + 2 * unit
                assert a(i, v + 1) - z >= alpha(i) * d * m - 2 * unit
                if v >= m and v <= m + cap // 2 and abs(i) <= width:
                    assert 2 * z >= cap * unit
                if raised and v <= m:
                    assert z >= B * m * alpha(i)
                if abs(i) < width and v <= m:
                    err = a(i + 1, v) - z - unit * (period[(i + 1) % width] - period[i % width])
                    assert abs(err) <= 2 * v * unit
                tests += 1
        for i, v in (
            (0, 0),
            (1, 0),
            (1, m // 2),
            (width + 1, m - 1),
            (width + cap // 2, 0),
            (0, m + 2),
        ):
            for lam in (F(0), F(1, 5), F(3, 4), F(1)):
                current = lam * site(i, v)
                d = lam * F(alpha(i), cap) * max(0, m - v)
                gap = current - min(lam * site(i + j, v + l) for j, l in E) + 4
                assert gap <= 2 * d + 6
                for length in (1, 2, 3, 7, m, m + cap):
                    assert (
                        lam * site(i, v + length) - current - 4 >= length * (d - length - 2) - 4
                    )
                    rays += 1
            target = site(i, v)
            for k in range(cap + 2):
                for partial in (F(0), F(1, 2), F(1)):
                    now = F(1, 2) + F(1, 8) + (k + partial) * target / (cap + 2)
                    assert abs(now - k * target / (cap + 2)) < 2
                    phases += 1
        assert site(1, 0) - site(0, 0) == 2 * m
        assert site(0, 0) == 2 + raised * B
    # Scaling and the constants in the two strip arguments.
    assert 16 + 1 + 4 == 21 and 21 + 4 + 4 == 21 + 8 < 33
    assert 16 + 1 + 2 + 2 == 21 and 21 + 4 - 2 == 23
    assert 2 * 33 < F(240, 2) and 16 - F(513 - 1, 2) == -240
    assert 33 * F(2, 5) < 16 < F(33, 2) < 17
    assert F(33, 2) - 2 < 16 and F(33, 2) - 1 < 16 and F(33, 4) > 2
    assert F(1, 2) + F(1, 32) < 1 and F(1, 8) > F(1, 16)
    assert F(1, 12) > F(1, 20)
    for n in (10**6, 10**7):
        assert 2 * 513 + 4 + F(n, 128) < F(n, 100)
    print(
        "two transverse strips:",
        tests,
        "sites,",
        rays,
        "ray tests,",
        phases,
        "proportional stages | powers and stop constants passed",
    )


def discovery_checks():
    """Stopped records, first departures, and the need to skip one column."""
    tests = discoveries = shared = parity = 0
    for width in (1, 2, 3, 4):
        for length in range(2 * width, 13, 2):
            for path in product((-1, 1), repeat=length):
                x = [0]
                for mark in path:
                    x.append(x[-1] + mark)
                a = next((j for j, z in enumerate(x) if abs(z) == width), None)
                if a is None:
                    continue
                sig = x[a] // width
                v = [sig * z for z in x]
                b = next((j for j in range(a + 1, len(v)) if v[j] in (0, 2 * width)), None)
                if b != length:
                    continue
                success = v[b] == 2 * width
                new = [j for j in range(a, b) if v[j] > max(v[:j])]
                assert new[0] == a and [v[j] for j in new] == list(
                    range(width, width + len(new))
                )
                assert success == (
                    next((j for j, z in enumerate(v) if abs(z) == 2 * width), None) == b
                )
                assert not success or len(new) == width
                f = sum(v[j + 1] - v[j] for j in new)
                other = sum(v[j + 1] - v[j] for j in range(a, b) if j not in new)
                assert f + other == width * (2 * success - 1)
                assert abs(other) <= 2 * width
                assert sum(any(y >= width + j for y in v[a:b]) for j in range(width)) == len(
                    new
                )
                for k, j in enumerate(new):
                    discoveries += 1
                    assert v[j] not in v[:j] and v[j] + 1 not in v[:j]
                    if k:
                        shared += new[k - 1] + 1 == j
                    if k >= 2:
                        assert new[k - 2] + 1 <= j - 1
                        parity += 1
                tests += 1
    assert min(parity, shared, discoveries) > 0
    # Fresh forward column, arbitrary vertical motion before a horizontal jump.
    corners = 0
    for u, v, w, z in product((F(0), F(1, 9), F(1, 5), F(3), F(17, 3)), repeat=4):
        right, left = 1 + u, 1 + max(0, u - v)
        rates = [right, left, 1 + max(0, u - w), 1 + max(0, u - z)]
        assert right - left == min(u, v) and sum(rates) <= 4 * right
        if u <= F(1, 5) <= v:
            assert right - left == u
        corners += 1
    # A used outward neighbor could reverse the drift.
    assert 1 + max(0, 2 - 3) < 1 + max(0, 2 - 0)
    l = F(1, 5)
    assert 4 * l + 2 * l * l < 1 and l * l / 6 == F(1, 150)
    gamma = l * l / 6 / 12
    assert gamma == F(1, 1800) and (2 - gamma) / 2 - 1 == -F(1, 3600)
    for delta in (gamma, gamma / 2, gamma / 5):
        theta = delta / 2
        assert theta * (gamma - delta) - gamma * theta + theta**2 == -(delta**2) / 4
    for m in range(2, 41):
        for j in range(1, m):
            # Verify the two-barrier mean-value and boundary equations at all states.
            value = [F(z, m + j) for z in range(m + j + 1)]
            assert value[0] == 0 and value[-1] == 1
            assert all(2 * value[z] == value[z - 1] + value[z + 1] for z in range(1, m + j))
            assert value[m] == 1 / (1 + F(j, m))
    print(
        "fresh columns:",
        tests,
        "stopped horizontal paths,",
        discoveries,
        "discoveries,",
        shared,
        "shared jumps,",
        parity,
        "parity checks,",
        corners,
        "rate profiles | deficit and exit constants passed",
    )


def asynchronous_clock_checks():
    """Check the deterministic crossing comparison on coupled finite lists."""
    m, J, c = 9, 6, F(3, 2)
    a, b = F(17, 50), F(1, 3)  # spatial widths in the two paths
    tests = distinct = 0
    for bits in product((-1, 1), repeat=J):
        sums = [0]
        for s in bits:
            sums.append(sums[-1] + s)
        # The physical clocks can explicitly depend on the shared signs.
        for flip in (-1, 1):
            t = [F()] + [c * j / m + F(flip * bits[j - 1], 31) for j in range(1, J + 1)]
            u = [F()] + [F(j, m) - F(flip * bits[j - 1], 37) for j in range(1, J + 1)]
            assert all(x < y for seq in (t, u) for x, y in zip(seq, seq[1:]))
            grid_err = max(abs(t[j] - c * j / m) for j in range(0, J + 1, 2))
            err = max(abs(t[j] - c * j / m) for j in range(J + 1))
            assert err <= grid_err + 2 * c / m
            delta = max(err, max(abs(u[j] - F(j, m)) for j in range(J + 1)))
            slope = max(b / (v - w) for w, v in zip(u, u[1:]))
            # First path is piecewise constant, second linearly interpolated.
            T = min(t[-1], c * u[-1])
            knots = sorted({v for v in t + [c * z for z in u] if v < T} | {T})
            for v, w in zip(knots, knots[1:]):
                for time in (v, (v + w) / 2):
                    j = max(k for k in range(J) if t[k] <= time)
                    k = max(k for k in range(J) if u[k] <= time / c)
                    target = b * (sums[k] + bits[k] * (time / c - u[k]) / (u[k + 1] - u[k]))
                    dt = delta + delta / c + F(1, m)
                    assert abs(time / c - u[j]) <= dt
                    assert abs(target - b * sums[j]) <= slope * dt
                    assert abs(a * sums[j] - target) <= a + J * abs(a - b) + slope * dt
                    distinct += j != k
                    tests += 1
    assert distinct
    # Matching every sign without matching elapsed time can leave order-one error.
    assert abs(sum([1] * 5) - sum([1] * 1)) * b > 1
    print(
        "asynchronous comparison:",
        tests,
        "sample times,",
        distinct,
        "with distinct record indices",
    )


def crossing_checks():
    skeleton_checks()
    asynchronous_clock_checks()
    reflection_checks()
    word_checks()
    stopped_tail_checks()
    low_checks()
    taller_strip_checks()
    discovery_checks()


# 4. Records, drawdowns and stopped paths


def flux_checks():
    # Compare cut currents and integrate in absolute height. Time is in 1/12 units.
    words = list(product(range(4), repeat=5))
    words += [(0, 1, 2, 3, 1, 0) * 3, (1, 1, 0, 0, 0, 3, 2, 1, 1, 1, 0, 0)]
    tests = wrong = revisits = 0
    for k, word in enumerate(words):
        h = defaultdict(int)
        v, q, up, down = ([0] * 6 for _ in range(4))
        clipped = [defaultdict(int) for _ in v]
        p = (0, 0)
        m = 0
        for j, mark in enumerate(word):
            dx, dy = E[mark]
            gap = m - p[0]
            x, y = p
            a = h[p]
            b = a + (2, 5, 13, 29, 43)[(j + k) % 5]
            neighbor = h[x + 1, y]
            for d in range(gap, len(v)):
                assert clipped[d][p] == a
                assert neighbor == (clipped[d - 1][x + 1, y] if d else 0)
                clipped[d][p] = b
                # All compensators multiplied by 2*12**2.
                v[d] += (b - a) * (24 + a + b)
                c = max(a, min(b, neighbor))
                q[d] += 24 * (b - a) + (b - c) * (b + c - 2 * neighbor)
                up[d] += dx == 1
                down[d] += dx == -1
                revisits += bool(a and neighbor)
            h[p] = b
            p = (x + dx, y + dy)
            m = max(m, p[0])
            for d, layer in enumerate(clipped):
                inc = down[d - 1] if d else 0
                assert up[d] == m + inc - min(d, m - p[0])
                assert v[d] == sum(t * (24 + t) for t in layer.values())
                prev = clipped[d - 1] if d else {}
                price = sum(
                    24 * t + max(0, t - prev.get((u + 1, w), 0)) ** 2
                    for (u, w), t in layer.items()
                )
                assert price <= q[d] <= v[d]
                other = v[d - 1] if d else 0
                assert max(0, v[d] - q[d] - other) ** 2 <= 4 * q[d] * other
                if not d:
                    assert q[d] == v[d] and up[d] == m
                wrong += v[d] > q[d] + other
                tests += 1
    assert wrong and revisits
    for d in range(1, 18):
        s = 2**d - 1
        assert 1 + s * s <= (s + 1) ** 2 and 2 * s + 1 == 2 ** (d + 1) - 1
    print(
        "frontier flux:",
        tests,
        "layer prefixes,",
        wrong,
        "failures without the square-root cross term",
    )


def count_checks():
    gamma = F(1, 1800)
    t = gamma / 16
    # Bound (exp(t)-1)/(2-exp(t)) using exp(t)<=1+t+t**2.
    for u in (t, F(1, 16), F(1, 8)):
        assert (u + u * u) / (1 - u - u * u) <= u + 4 * u * u
    assert (1 - gamma) * t + 4 * t * t - (1 - gamma / 2) * t == -gamma * t / 4
    tests = shared = fatal = 0
    for bits in product((-1, 1), repeat=11):
        x = m = h = 0
        fails = defaultdict(int)
        for i, step in enumerate(bits):
            old = x
            if old == m and step < 0:
                fails[m] += 1
                h += 1
            y = old + step
            if y > m:
                # On this proposed entering move, all counts for earlier
                # columns are known before its holding time.
                assert sum(fails[k] for k in range(y)) == h
                shared += i > 0 and bits[i - 1] == 1
            x, m = y, max(m, y)
            interior = 0
            z = top = 0
            for e in bits[: i + 1]:
                if z < top:
                    interior -= e
                z += e
                top = max(z, top)
            assert interior == -x + m - h
            tests += 1
        # Second-crossing accounting at the first hit on either side.
        for r in (1, 2, 3, 4):
            pos = [0]
            for e in bits:
                pos.append(pos[-1] + e)
            a = next((i for i, z in enumerate(pos) if abs(z) == r), None)
            if a is None:
                continue
            v = [z * (pos[a] // r) for z in pos]
            b = next((i for i in range(a + 1, len(v)) if v[i] in (0, 2 * r)), None)
            if b is None:
                continue
            discovered, attempts, loss = set(), [], []
            for j in range(a, b):
                if v[j] == max(v[: j + 1]):
                    discovered.add(v[j])
                    if v[j + 1] < v[j]:
                        attempts.append(v[j])
                        ret = next(s for s in v[j + 1 : b + 1] if s in (0, v[j]))
                        if ret == 0:
                            loss.append(v[j])
            assert len(loss) == (v[b] == 0)
            assert len(discovered) - sum(z + 1 for z in loss) == v[b] - r
            assert not loss or attempts[-1] == loss[0] == max(discovered)
            fatal += len(loss)
    # A finite experiment with an unequal chance of ruin on different attempts.
    examples = 0
    for j in range(1, 10):
        for bias in (gamma, F(1, 3)):
            for ruin in (F(1, j), F(2, j + 1), F(1, 2 * j)):
                first = (1 - bias) / 2
                p, count, lose, escape = F(1), F(), F(), F()
                for k in range(7):
                    inward = p * (first if k == 0 else F(1, 2))
                    assert inward <= (1 - bias) / 2 ** (k + 1)
                    q = ruin if k % 2 == 0 else ruin / 2
                    escape += p - inward
                    count += inward
                    lose += inward * q
                    p = inward * (1 - q)
                assert lose <= count <= 1 - bias
                # After seven returns end the experiment by forcing success.
                escape += p
                assert escape + lose == 1
                assert escape - j * lose == 1 - (j + 1) * lose
                # Compute the same probabilities backwards on the attempt tree.
                inc, expected = F(1), F()
                for k in reversed(range(7)):
                    f = first if not k else F(1, 2)
                    q = ruin if k % 2 == 0 else ruin / 2
                    inc = 1 - f + f * ((1 - q) * inc - q * j)
                    expected = f * (1 + (1 - q) * expected)
                assert inc == 1 - (j + 1) * lose and expected == count
                examples += 1
    assert fatal and shared
    print(
        "frontier counts:",
        tests,
        "prefixes,",
        shared,
        "consecutive discoveries,",
        fatal,
        "fatal descents,",
        examples,
        "finite attempt laws",
    )


def active_checks():
    # Horizontal records, vertical motion represented by intervening time.
    tests = idle = restarts = tails = skipped = 0
    for word in product((-1, 1), repeat=12):
        pos, depth, times = [0], [0], [0]
        for j, e in enumerate(word):
            pos.append(pos[-1] + e)
            depth.append(max(pos) - pos[-1])
            times.append(times[-1] + (5 * j + 7 * int(e > 0)) % 11 + 1)
        for L, r in ((1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (2, 3)):
            w = L * r
            active = False
            left = None
            s = lo = elapsed = 0
            records = []
            for k, z in enumerate(depth):
                if active:
                    elapsed += times[k] - times[k - 1]
                    assert depth[k - 1] > (L - 1) * r
                    if abs(z - depth[left]) == r:
                        sign = (z - depth[left]) // r
                        assert sign == (pos[left] - pos[k]) // r
                        records.append((left, k, sign))
                        s += sign
                        lo = min(s, lo)
                        active = z >= w
                        left = k if active else None
                elif z == w:
                    restarts += bool(records)
                    active, left = True, k
                if active:
                    assert depth[left] == w + r * (s - lo)
                    assert abs(depth[left] - z) < r
                else:
                    assert z < w and s == lo
                    idle += 1
                assert 0 <= z - r * (s - lo) <= (L + 1) * r
                if pos[k] <= -w:
                    a = max(j for j in range(k) if pos[j] > -w) + 1
                    terms = [(u, v, b) for u, v, b in records if u >= a]
                    assert all(b * r == pos[u] - pos[v] for u, v, b in terms)
                    total = sum(b for u, v, b in terms)
                    assert abs(-pos[k] - r * total) <= (L + 2) * r
                    tails += bool(terms)
                    skipped += any(u < a < v for u, v, b in records)
                else:
                    assert max(-pos[k], 0) <= w
                if records:
                    completed = sum(times[v] - times[u] for u, v, b in records)
                    assert elapsed == completed + (times[k] - times[left] if active else 0)
                tests += 1
    assert min(restarts, idle, tails, skipped)
    print(
        "active periods:",
        tests,
        "prefixes,",
        restarts,
        "restarts,",
        tails,
        "nonempty terminal sums,",
        skipped,
        "straddling steps",
    )


def recovery_checks():
    # Greedy 0 -> eps counts with an arbitrary initial offset. On the
    # portion after first touching that offset the two drawdowns agree.
    def hits(y, d):
        armed = False
        indices = []
        for j, z in enumerate(y):
            if z == 0:
                armed = True
            if armed and z >= d:
                indices.append(j)
                armed = False
        return indices

    n = offsets = split = 0
    for steps in product((-1, 1), repeat=9):
        v = [0]
        for s in steps:
            v.append(v[-1] + s)
        m = [max(v[: k + 1]) for k in range(len(v))]
        for d in (1, 2, 3):
            y = [u - t for t, u in zip(v, m)]
            base = hits(y, d)
            for k in range(len(v)):
                hits_after = hits(y[k:], d)
                error = sum(j > k for j in base) - len(hits_after)
                assert 0 <= error <= 1
                split += bool(error)
            for h in range(6):
                z = [max(h, u) - t for t, u in zip(v, m)]
                a = next((j for j, x in enumerate(v) if x >= h), None)
                if a is None:
                    assert not hits(z, d)
                else:
                    assert z[a:] == y[a:]
                    assert hits(z, d) == [j for j in base if j > a]
                    assert max(0, m[-1] - h) == m[-1] - m[a]
                    offsets += h > 0 and bool(hits(z, d))
                n += 1
    # A one-sided deterministic drawdown is not injective.
    assert [max(v[: k + 1]) - v[k] for v in (list(range(6)), [0] * 6) for k in range(6)] == [
        0
    ] * 12
    assert offsets and split
    print(
        "drawdown recovery:",
        n,
        "offsets,",
        offsets,
        "delayed nonempty lists,",
        split,
        "cuts through unfinished counts",
    )


def probe_checks():
    """Rational Taylor remainders, Fourier algebra and bounded stop tests."""

    def g(z, w):
        return max(F(), min(F(1), (z - w) / w))

    def ramp(z, w):
        return (max(0, z - w) ** 2 - max(0, z - 2 * w) ** 2) / (2 * w)

    def square(z):
        return max(0, -z - 1) ** 2

    remainders = rejected = terminal = 0
    for r in (1, 2, 3, 7):
        h = F(1, r)
        for w in (F(1), F(4, 3), F(5, 2)):
            for k in range(10 * r):
                z = k * h
                assert 0 <= z - ramp(z, w) <= 2 * w
                for step in (h, -h):
                    y = max(0, z - step)
                    diff = ramp(y, w) - ramp(z, w)
                    assert abs(diff + step * g(z, w)) <= h * h / (2 * w)
                    rejected += abs(diff - step * g(z, w)) > h * h / (2 * w)
                    remainders += 1
                    for x in (z, -z):
                        err = square(x + step) - square(x) + 2 * max(0, -x - 1) * step
                        assert 0 <= err <= h * h
                        terminal += 1
    assert rejected

    def harmonic(c, k):
        last, cur = F(1), c
        for _ in range(k):
            last, cur = cur, 2 * c * cur - last
        return last

    def circle(t):
        return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)

    # Average against a symmetric angular shift with rational sine and cosine.
    # This tests the finite Fourier identity, not a Gaussian approximation.
    polys = 0
    grid = tuple(F(i, 4) for i in range(-4, 6))
    for u, v, h in product(grid, repeat=3):
        a, _ = circle(u)
        b, d = circle(v)
        c, f = circle(h)
        coeff = [
            F(3, 8) + 3 * a * a + a**4,
            -3 * a - 4 * a**3,
            F(1, 2) + 3 * a * a,
            -a,
            F(1, 8),
        ]
        avg = ((b * c - d * f - a) ** 4 + (b * c + d * f - a) ** 4) / 2
        assert sum(z * harmonic(b, k) * harmonic(c, k) for k, z in enumerate(coeff)) == avg
        polys += 1

    # The absolute value of a fair walk has a cosine eigenfunction even at 0.
    # Check the future-time multiplier at a capped first displacement.
    stops = negative = early = 0
    for n, start, r, c in product((3, 5, 7), (0, 1, 3), (1, 2, 4), (F(3, 5), F(4, 5))):
        terms = wrong = F()
        for bits in product((-1, 1), repeat=n):
            x = start
            for j, b in enumerate(bits, 1):
                x = abs(x + b)
                if abs(x - start) >= r:
                    break
            early += j < n
            terms += c ** (n - j) * harmonic(c, x)
            wrong += harmonic(c, x)
        goal = c**n * harmonic(c, start) * 2**n
        assert terms == goal
        negative += wrong != goal
        stops += 1
    assert early and negative
    print(
        "interior probes:",
        remainders,
        "ramp jumps,",
        terminal,
        "negative-part jumps,",
        polys,
        "Fourier polynomials,",
        stops,
        "stopped laws,",
        negative,
        "failures without the time factor",
    )


def parameter_checks():
    # Polynomial with derivative -x at a reflecting boundary. Compare spatial
    # integration of the truncated derivative and integration in the cutoff.
    def chi(x, d):
        return max(F(), min(F(1), x / d - 1)) if d else F(1)

    def primitive(x, d):
        if d == 0:
            return x * x / 2
        a = max(d, min(x, 2 * d))
        return (a**3 - d**3) / (3 * d) - (a * a - d * d) / 2 + max(0, x * x - 4 * d * d) / 2

    def difference(x, d):
        # Integral in the cutoff of d/d(delta)[x*chi(x,delta)].
        if x == 0 or d <= x / 2:
            return F()
        return x * x * (1 / min(d, x) - 2 / x)

    n = mixed = 0
    for x, d, y in product(
        [F(i, 7) for i in range(12)],
        [F(i, 11) for i in range(12)],
        [F(i, 5) for i in range(10)],
    ):
        price = x * chi(x, d)
        assert price - x == difference(x, d)
        assert abs(price - x) <= 2 * d
        assert 0 <= x * x / 2 - primitive(x, d) <= 2 * d * d
        assert abs(primitive(y, d) - primitive(x, d) - price * (y - x)) <= 3 * (y - x) ** 2 / 2
        if d:
            # Outside x's own band the derivative of a product may still change.
            correction = price * (1 - primitive(y, d)) - x * (1 - y * y / 2)
            mixed += x >= 2 * d and correction != 0
        n += 1
    assert mixed
    print(
        "cutoff variation:",
        n,
        "polynomial cases,",
        mixed,
        "product corrections outside one band",
    )


def frontier_checks():
    flux_checks()
    count_checks()
    active_checks()
    recovery_checks()
    probe_checks()
    parameter_checks()


# 5. Consistency of stored finite-torus summary statistics
# These inputs describe 1,024 walks on a square torus of side 512.
# Only summary values enter this check. No simulation is run here.

AGGREGATES = {
    "finite_control_3x3": {
        "n_pairs": 45,
        "max_adjoint_err": 7.891749476129917e-10,
        "pass": True,
    },
    "production_L512_B1024": {
        "L_torus": 512,
        "B_walkers": 1024,
        "snapshots": {
            "T=256": {
                "T": 256,
                "a_T2": 602.833931527923,
                "msd": 1544.931640625,
                "msd_se": 45.05407890247411,
                "msd_over_a_T2": 2.5627814889405234,
                "msd_over_a_T2_se": 0.07473713164798393,
                "ex2": 793.5751953125,
                "ey2": 751.3564453125,
                "excess_kurtosis_axis_avg": -0.05597629311941954,
                "excess_kurtosis_radial": -0.06499391389784281,
                "mean_max_local_time": 2.1744656434923657,
                "mean_visited_sites": 517.01953125,
                "mean_L2_local_time_over_T": 0.8165567809024759,
                "time_conservation_max_err": 7.958078640513122e-13,
            },
            "T=512": {
                "T": 512,
                "a_T2": 1278.8038827382238,
                "msd": 3171.884765625,
                "msd_se": 91.93569137414079,
                "msd_over_a_T2": 2.480352780000354,
                "msd_over_a_T2_se": 0.07189193950309611,
                "ex2": 1610.4306640625,
                "ey2": 1561.4541015625,
                "excess_kurtosis_axis_avg": -0.06399509554009675,
                "excess_kurtosis_radial": -0.07028637043356234,
                "mean_max_local_time": 2.4027103847634383,
                "mean_visited_sites": 980.060546875,
                "mean_L2_local_time_over_T": 0.85840014529979,
                "time_conservation_max_err": 2.1600499167107046e-12,
            },
            "T=1024": {
                "T": 1024,
                "a_T2": 2695.955300079779,
                "msd": 6491.7919921875,
                "msd_se": 188.7858951457231,
                "msd_over_a_T2": 2.407974639637161,
                "msd_over_a_T2_se": 0.07002560285036495,
                "ex2": 3337.158203125,
                "ey2": 3154.6337890625,
                "excess_kurtosis_axis_avg": -0.08612050889584583,
                "excess_kurtosis_radial": -0.06743085976231578,
                "mean_max_local_time": 2.6455502004904297,
                "mean_visited_sites": 1862.171875,
                "mean_L2_local_time_over_T": 0.8993782866488499,
                "time_conservation_max_err": 6.59383658785373e-12,
            },
            "T=2048": {
                "T": 2048,
                "a_T2": 5655.083545989777,
                "msd": 13859.2490234375,
                "msd_se": 427.6781845495869,
                "msd_over_a_T2": 2.450759376183857,
                "msd_over_a_T2_se": 0.07562720887702337,
                "ex2": 7126.431640625,
                "ey2": 6732.8173828125,
                "excess_kurtosis_axis_avg": -0.0007991694952098061,
                "excess_kurtosis_radial": -0.012919843056938385,
                "mean_max_local_time": 2.8970444688470733,
                "mean_visited_sites": 3548.544921875,
                "mean_L2_local_time_over_T": 0.9410247116389304,
                "time_conservation_max_err": 1.546140993013978e-11,
            },
            "T=4096": {
                "T": 4096,
                "a_T2": 11813.084255034433,
                "msd": 28451.978515625,
                "msd_se": 840.2262629956966,
                "msd_over_a_T2": 2.4085139749595452,
                "msd_over_a_T2_se": 0.07112674766859585,
                "ex2": 14506.6484375,
                "ey2": 13945.330078125,
                "excess_kurtosis_axis_avg": -0.082570931793847,
                "excess_kurtosis_radial": -0.05391954173940916,
                "mean_max_local_time": 3.1301409072353614,
                "mean_visited_sites": 6790.509765625,
                "mean_L2_local_time_over_T": 0.9795565124424608,
                "time_conservation_max_err": 4.547473508864641e-11,
            },
            "T=8192": {
                "T": 8192,
                "a_T2": 24590.89584253389,
                "msd": 55108.8486328125,
                "msd_se": 1741.7773906545492,
                "msd_over_a_T2": 2.241026475232876,
                "msd_over_a_T2_se": 0.0708301723454038,
                "ex2": 27498.20703125,
                "ey2": 27610.6416015625,
                "excess_kurtosis_axis_avg": 0.015471959950042136,
                "excess_kurtosis_radial": 0.010961597050372474,
                "mean_max_local_time": 3.3788742164323278,
                "mean_visited_sites": 13001.876953125,
                "mean_L2_local_time_over_T": 1.0190601301757916,
                "time_conservation_max_err": 1.2732925824820995e-10,
            },
            "T=16384": {
                "T": 16384,
                "a_T2": 51038.357270215165,
                "msd": 115383.7548828125,
                "msd_se": 3340.0288184369842,
                "msd_over_a_T2": 2.2607262665592858,
                "msd_over_a_T2_se": 0.06544154234341218,
                "ex2": 59900.892578125,
                "ey2": 55482.8623046875,
                "excess_kurtosis_axis_avg": -0.0778525091115217,
                "excess_kurtosis_radial": -0.07139549626944897,
                "mean_max_local_time": 3.6337517762110663,
                "mean_visited_sites": 24926.353515625,
                "mean_L2_local_time_over_T": 1.0591995357387596,
                "time_conservation_max_err": 4.674802767112851e-10,
            },
            "T=32768": {
                "T": 32768,
                "a_T2": 105659.43767275782,
                "msd": 233618.119140625,
                "msd_se": 7002.666406274923,
                "msd_over_a_T2": 2.211048291437754,
                "msd_over_a_T2_se": 0.06627582505183464,
                "ex2": 119888.3271484375,
                "ey2": 113729.7919921875,
                "excess_kurtosis_axis_avg": -0.06917768392552032,
                "excess_kurtosis_radial": -0.040421749460744616,
                "mean_max_local_time": 3.920366728935407,
                "mean_visited_sites": 47326.8896484375,
                "mean_L2_local_time_over_T": 1.1101707082731167,
                "time_conservation_max_err": 1.1641532182693481e-09,
            },
            "T=65536": {
                "T": 65536,
                "a_T2": 218249.1959873235,
                "msd": 449012.15625,
                "msd_se": 13643.183536152921,
                "msd_over_a_T2": 2.057337046392051,
                "msd_over_a_T2_se": 0.06251195324882367,
                "ex2": 224763.3193359375,
                "ey2": 224248.8369140625,
                "excess_kurtosis_axis_avg": -0.04709550321956546,
                "excess_kurtosis_radial": -0.027762051828666312,
                "mean_max_local_time": 4.261019979772751,
                "mean_visited_sites": 87131.443359375,
                "mean_L2_local_time_over_T": 1.1919726991593103,
                "time_conservation_max_err": 2.7794158086180687e-09,
            },
        },
        "elapsed_s": 1825.67,
    },
}


def aggregate_checks():
    # Check consistency of aggregate fields. This does not rerun a GPU path.
    raw = AGGREGATES
    control = raw["finite_control_3x3"]
    assert control["n_pairs"] == 45 and control["pass"] is True
    assert control["max_adjoint_err"] == 7.891749476129917e-10
    run = raw["production_L512_B1024"]
    L, B = run["L_torus"], run["B_walkers"]
    assert (L, B) == (512, 1024)
    snapshots = run["snapshots"]
    assert set(snapshots) == {"T=%d" % (1 << n) for n in range(8, 17)}
    last_max = last_range = last_collision = 0
    for n in range(8, 17):
        t = 1 << n
        row = snapshots["T=%d" % t]
        assert row["T"] == t and all(isfinite(v) for v in row.values())
        scale = t * sqrt(log(t))
        m, se = row["msd"], row["msd_se"]

        def check(x, y):
            assert isclose(x, y, rel_tol=3e-14, abs_tol=2e-15), (t, x, y)

        check(scale, row["a_T2"])
        check(row["ex2"] + row["ey2"], m)
        check(m / scale, row["msd_over_a_T2"])
        check(se / scale, row["msd_over_a_T2_se"])
        q4 = 2 * (1 + row["excess_kurtosis_radial"]) * m * m
        check(q4, m * m + (B - 1) * se * se)
        assert abs(B * q4 - round(B * q4)) <= 0.1
        assert (round(B * q4) - round(B * m)) % 2 == 0
        assert all(
            (row[key] * B).is_integer() for key in ("ex2", "ey2", "msd", "mean_visited_sites")
        )
        r, c, maximum = (
            row[k]
            for k in ("mean_visited_sites", "mean_L2_local_time_over_T", "mean_max_local_time")
        )
        err = row["time_conservation_max_err"]
        assert 0 <= err < 3e-9
        assert 0 < r <= L**2 and last_range <= r
        assert last_max <= maximum and last_collision <= c * t
        assert (t - err) ** 2 / (t * r) <= c <= maximum * (1 + err / t)
        assert c >= (t - err) ** 2 / (t * L**2)
        last_max, last_range, last_collision = maximum, r, c * t
    assert (m, se) == (449012.15625, 13643.183536152921)
    assert row["excess_kurtosis_axis_avg"] == -0.04709550321956546
    assert maximum == 4.261019979772751 and c == 1.1919726991593103
    assert round(B * q4) == 401438220259794
    assert m > 2 * (L / 2) ** 2
    # Uniform margins for the two finite-batch implications under the stored normalization.
    tol = F(1, 10**6)
    gap = F(str(m)) - tol - F(L**2, 2)
    var = (B - 1) * (F(str(se)) + tol) ** 2
    count = B * gap**2 / (gap**2 + var)
    assert gap > 0 and 355 < count < 356
    upper = B * (F(str(c)) + tol) - (B - 1) ** 2 * (t - tol) ** 2 / (
        t * (B * (F(str(r)) + tol) - 1)
    )
    assert 0 < upper < 452 and F(t, 4 * 452) > 36 and 24**7 > t * t
    print(
        "batch bounds: >=356 endpoints outside centered square |"
        " effective support >36 on final half"
    )
    print("Aggregate consistency:", len(snapshots), "snapshots, no raw-path replay")
    print(
        "T=65536 MSD/a^2 %.9f (SE %.9f), radial fourth/a^4 %.9f"
        % (m / scale, se / scale, q4 / scale**2)
    )
    print(
        "RMS/L %.6f | collision/T %.9f | centered collision/T %.9f"
        % (sqrt(m) / L, c, c - t / L**2)
    )


def main():
    print("Stationary models | exact finite identities and negative controls")
    stationary_checks()
    assert bracket_controls() == (45, 44, 45)
    print("Supplementary checks | marked chains and finite lattice paths")
    marked_second_moment()
    path_controls()
    variance_identity()
    overlap_check()
    lazy_controls()
    spatial_controls()
    other_controls()
    deterministic_obstruction()
    shell_controls()
    concentration_controls()
    dyadic_controls()
    forecast_convexity_controls()
    forecast_tree_controls()
    filter_controls()
    likelihood_controls()
    loop_erasure_controls()
    signed_lag_controls()
    level_flow_controls()
    first_passage_controls()
    asymmetric_profile_controls()
    layer_construction_controls()
    tilted_level_controls()
    dyadic_mass_controls()
    admissible_strip_controls()
    high_component_controls()
    crossing_checks()
    frontier_checks()
    print("Supplementary checks | numerical summaries")
    aggregate_checks()
    print("PASS: all finite checks passed. No scaling limit is tested.")


if __name__ == "__main__":
    main()
