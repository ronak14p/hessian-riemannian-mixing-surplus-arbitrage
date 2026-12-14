#!/usr/bin/env python3
"""Primary verification for "Hessian-Riemannian Mixing Surplus and
Inter-Population Gyroscopic Arbitrage".

Python 3 standard library only.  Exact checks use fractions.Fraction and
forward-mode dual numbers over the rationals.  Numerical diagnostics use
classical fourth-order Runge-Kutta integration in double precision.
The program is deterministic and stops at the first failure.
"""
import math
import random
import sys
from fractions import Fraction as Fr

COUNT = {"exact": 0, "adversarial": 0, "numerical": 0}


def _report(kind, ok, name, detail=""):
    tag = {"exact": "EXACT", "adversarial": "ADVERSARIAL",
           "numerical": "NUMERICAL"}[kind]
    if not ok:
        print("FAIL [%s] %s %s" % (tag, name, detail))
        sys.exit(1)
    COUNT[kind] += 1
    print("PASS [%s] %s %s" % (tag, name, detail))


def exact(ok, name, detail=""):
    _report("exact", ok, name, detail)


def adversarial(ok, name, detail=""):
    _report("adversarial", ok, name, detail)


def numerical(err, tol, name):
    _report("numerical", err <= tol, name, "error %.2e tol %.0e" % (err, tol))


def numcheck(ok, name, detail=""):
    """Floating-point diagnostic with a qualitative (sign or range) criterion."""
    _report("numerical", ok, name, detail)


# ---------------------------------------------------------------------------
# Dual numbers over a field (first-order forward differentiation)
# ---------------------------------------------------------------------------
class Dual:
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a = a
        self.b = b

    @staticmethod
    def lift(v):
        return v if isinstance(v, Dual) else Dual(v, 0)

    def __add__(self, o):
        o = Dual.lift(o)
        return Dual(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.a, -self.b)

    def __sub__(self, o):
        o = Dual.lift(o)
        return Dual(self.a - o.a, self.b - o.b)

    def __rsub__(self, o):
        return Dual.lift(o) - self

    def __mul__(self, o):
        o = Dual.lift(o)
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual.lift(o)
        return Dual(self.a / o.a, (self.b * o.a - self.a * o.b) / (o.a * o.a))

    def __rtruediv__(self, o):
        return Dual.lift(o) / self


class Jet2:
    """Truncated Taylor series c0 + c1 e + c2 e^2 (for exact second derivatives)."""
    __slots__ = ("c",)

    def __init__(self, c0, c1=0, c2=0):
        self.c = (c0, c1, c2)

    @staticmethod
    def lift(v):
        return v if isinstance(v, Jet2) else Jet2(v)

    def __add__(self, o):
        o = Jet2.lift(o)
        return Jet2(*[u + v for u, v in zip(self.c, o.c)])

    __radd__ = __add__

    def __sub__(self, o):
        o = Jet2.lift(o)
        return Jet2(*[u - v for u, v in zip(self.c, o.c)])

    def __rsub__(self, o):
        return Jet2.lift(o) - self

    def __mul__(self, o):
        o = Jet2.lift(o)
        a, b = self.c, o.c
        return Jet2(a[0] * b[0], a[0] * b[1] + a[1] * b[0],
                    a[0] * b[2] + a[1] * b[1] + a[2] * b[0])

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Jet2.lift(o)
        b = o.c
        r0 = Fr(1) / b[0]
        r1 = -b[1] * r0 * r0
        r2 = (b[1] * b[1] - b[0] * b[2]) * r0 * r0 * r0
        return self * Jet2(r0, r1, r2)

    def __rtruediv__(self, o):
        return Jet2.lift(o) / self

    def __pow__(self, k):
        out = Jet2(Fr(1))
        base = self if k >= 0 else Jet2(Fr(1)) / self
        for _ in range(abs(k)):
            out = out * base
        return out


def second_derivative(f, x):
    j = f(Jet2(Fr(x), Fr(1), Fr(0)))
    return 2 * j.c[2]


# ---------------------------------------------------------------------------
# Exact linear algebra on nested lists
# ---------------------------------------------------------------------------
def zeros(r, c):
    return [[Fr(0)] * c for _ in range(r)]


def eye(n):
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = Fr(1)
    return m


def T(a):
    return [list(r) for r in zip(*a)]


def mm(a, b):
    bt = T(b)
    return [[sum((x * y for x, y in zip(r, c)), Fr(0)) for c in bt] for r in a]


def mv(a, v):
    return [sum((x * y for x, y in zip(r, v)), Fr(0)) for r in a]


def madd(a, b):
    return [[x + y for x, y in zip(r, s)] for r, s in zip(a, b)]


def msub(a, b):
    return [[x - y for x, y in zip(r, s)] for r, s in zip(a, b)]


def smul(c, a):
    return [[c * x for x in r] for r in a]


def tr(a):
    return sum((a[i][i] for i in range(len(a))), Fr(0))


def dot(u, v):
    return sum((x * y for x, y in zip(u, v)), Fr(0))


def outer(u, v):
    return [[x * y for y in v] for x in u]


def inv(a):
    n = len(a)
    m = [list(r) + [Fr(1) if i == j else Fr(0) for j in range(n)]
         for i, r in enumerate(a)]
    for c in range(n):
        piv = None
        for r in range(c, n):
            val = m[r][c].a if isinstance(m[r][c], Dual) else m[r][c]
            if val != 0:
                piv = r
                break
        if piv is None:
            raise ZeroDivisionError("singular")
        m[c], m[piv] = m[piv], m[c]
        pv = m[c][c]
        m[c] = [x / pv for x in m[c]]
        for r in range(n):
            if r != c:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [r[n:] for r in m]


def det(a):
    n = len(a)
    m = [list(r) for r in a]
    d = Fr(1)
    for c in range(n):
        piv = None
        for r in range(c, n):
            val = m[r][c].a if isinstance(m[r][c], Dual) else m[r][c]
            if val != 0:
                piv = r
                break
        if piv is None:
            return Fr(0)
        if piv != c:
            m[c], m[piv] = m[piv], m[c]
            d = -d
        d = d * m[c][c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return d


def rank(rows):
    m = [list(r) for r in rows]
    if not m:
        return 0
    rk = 0
    ncol = len(m[0])
    for c in range(ncol):
        piv = None
        for r in range(rk, len(m)):
            if m[r][c] != 0:
                piv = r
                break
        if piv is None:
            continue
        m[rk], m[piv] = m[piv], m[rk]
        pv = m[rk][c]
        m[rk] = [x / pv for x in m[rk]]
        for r in range(len(m)):
            if r != rk and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[rk])]
        rk += 1
    return rk


def is_zero(a):
    return all(x == 0 for r in a for x in r)


def is_skew(a):
    return all(a[i][j] == -a[j][i] for i in range(len(a)) for j in range(len(a)))


def charpoly(a):
    """Faddeev-LeVerrier: coefficients c with det(lI-a)=sum c[k] l^(n-k)."""
    n = len(a)
    c = [Fr(1)]
    mk = zeros(n, n)
    for k in range(1, n + 1):
        mk = madd(mm(a, mk), smul(c[-1], eye(n)))
        ck = -tr(mm(a, mk)) / k
        c.append(ck)
    return c


RNG = random.Random(20261214)


def rfr(lo=-9, hi=9, den=4):
    return Fr(RNG.randint(lo, hi), RNG.randint(1, den))


def rmat(r, c):
    return [[rfr() for _ in range(c)] for _ in range(r)]


def rskew(n):
    m = zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            v = rfr()
            m[i][j] = v
            m[j][i] = -v
    return m


def rsimplex(n):
    k = [RNG.randint(1, 9) for _ in range(n)]
    s = sum(k)
    return [Fr(v, s) for v in k]


# ---------------------------------------------------------------------------
# Multi-population geometry
# ---------------------------------------------------------------------------
def offsets(ns):
    o = [0]
    for n in ns:
        o.append(o[-1] + n)
    return o


def blocks_of(x, ns):
    o = offsets(ns)
    return [x[o[a]:o[a + 1]] for a in range(len(ns))]


def block(Mat, ns, a, b):
    o = offsets(ns)
    return [row[o[b]:o[b + 1]] for row in Mat[o[a]:o[a + 1]]]


def chart(n):
    """Columns e_i - e_n, i < n."""
    F = zeros(n, n - 1)
    for i in range(n - 1):
        F[i][i] = Fr(1)
        F[n - 1][i] = Fr(-1)
    return F


def hess(kind, x, data=None):
    n = len(x)
    if kind == "quad":
        return [list(r) for r in data]
    H = [[Fr(0) * x[0] for _ in range(n)] for _ in range(n)]
    for i in range(n):
        if kind == "shannon":
            H[i][i] = 1 / x[i]
        elif kind == "burg":
            H[i][i] = 1 / (x[i] * x[i])
        elif kind == "tsallis3":
            H[i][i] = x[i]
        elif kind == "sepquad":
            H[i][i] = 1 / data[i]
        else:
            raise ValueError(kind)
    return H


def projected_mobility(kind, x, data=None):
    n = len(x)
    F = chart(n)
    H = hess(kind, x, data)
    Ht = mm(T(F), mm(H, F))
    return mm(F, mm(inv(Ht), T(F))), det(Ht)


def joint_G(kinds, x, ns, datas):
    xs = blocks_of(x, ns)
    N = sum(ns)
    G = [[Fr(0) * x[0] for _ in range(N)] for _ in range(N)]
    rho = Fr(1)
    o = offsets(ns)
    for a, n in enumerate(ns):
        Ga, da = projected_mobility(kinds[a], xs[a], datas[a])
        rho = rho * da
        for i in range(n):
            for j in range(n):
                G[o[a] + i][o[a] + j] = Ga[i][j]
    return G, rho


def surplus_h(kinds, x, ns, A, datas):
    G, _ = joint_G(kinds, x, ns, datas)
    o = offsets(ns)
    tot = Fr(0)
    for a, n in enumerate(ns):
        Ga = [row[o[a]:o[a + 1]] for row in G[o[a]:o[a + 1]]]
        tot += -tr(mm(Ga, block(A, ns, a, a)))
    return tot


def gsurplus(A, y):
    n = len(y)
    return sum((y[i] * y[j] * (A[i][j] + A[j][i] - A[i][i] - A[j][j])
                for i in range(n) for j in range(i + 1, n)), Fr(0))


def ftrl_field(kinds, x, ns, M, datas):
    G, rho = joint_G(kinds, x, ns, datas)
    return mv(G, mv(M, x)), rho


def omega_divergence(kinds, x, ns, M, datas):
    """(1/rho) sum_i d_i (rho F_i) in the affine chart, by dual numbers."""
    o = offsets(ns)
    total = Fr(0)
    rho0 = None
    for a, n in enumerate(ns):
        for i in range(n - 1):
            xd = [Dual(v) for v in x]
            xd[o[a] + i] = Dual(x[o[a] + i], Fr(1))
            xd[o[a] + n - 1] = Dual(x[o[a] + n - 1], Fr(-1))
            Fx, rho = ftrl_field(kinds, xd, ns, M, datas)
            prod = rho * Fx[o[a] + i]
            total += prod.b
            rho0 = rho.a
    return total / rho0


def sym0_element(ns):
    """Random symmetric element of B_BB(S): sum_b (u_b e_b^T + e_b u_b^T)
    with sum_b u_b = sum_a c_a e_a, sum_a c_a = 0."""
    K = len(ns)
    N = sum(ns)
    o = offsets(ns)
    e = []
    for a in range(K):
        v = [Fr(0)] * N
        for i in range(o[a], o[a + 1]):
            v[i] = Fr(1)
        e.append(v)
    us = [[rfr() for _ in range(N)] for _ in range(K - 1)]
    c = [rfr() for _ in range(K - 1)]
    c.append(-sum(c, Fr(0)))
    target = [sum((c[a] * e[a][i] for a in range(K)), Fr(0)) for i in range(N)]
    last = [target[i] - sum((u[i] for u in us), Fr(0)) for i in range(N)]
    us.append(last)
    S = zeros(N, N)
    for b in range(K):
        S = madd(S, madd(outer(us[b], e[b]), outer(e[b], us[b])))
    return S, c


def tangent_projector_rows(ns):
    """Matrix whose rows span T^perp (block indicators)."""
    N = sum(ns)
    o = offsets(ns)
    rows = []
    for a in range(len(ns)):
        v = [Fr(0)] * N
        for i in range(o[a], o[a + 1]):
            v[i] = Fr(1)
        rows.append(v)
    return rows


def blockwise_constant(v, ns):
    return all(len(set(b)) == 1 for b in blocks_of(v, ns))


def rjoint(ns):
    x = []
    for n in ns:
        x += rsimplex(n)
    return x


def rtangent(ns):
    z = []
    for n in ns:
        w = [rfr() for _ in range(n - 1)]
        w.append(-sum(w, Fr(0)))
        z += w
    return z


# ===========================================================================
print("== Theorem 1: gauge reduction, dual volume, trace and Bregman laws ==")
NS = [2, 3, 4]
N = sum(NS)
K = len(NS)

# 1a. Symmetric gauge elements are budget balanced and dynamically inert.
for trial in range(4):
    S, c = sym0_element(NS)
    exact(all(S[i][j] == S[j][i] for i in range(N) for j in range(N)) and
          sum(c, Fr(0)) == 0, "gauge element symmetric, sum c = 0", "trial %d" % trial)
    ok_bal = True
    ok_inert = True
    for _ in range(6):
        x = rjoint(NS)
        ok_bal &= dot(x, mv(S, x)) == 0
        ok_inert &= blockwise_constant(mv(S, x), NS)
    exact(ok_bal, "x^T B_sym x = 0 on joint simplex", "trial %d" % trial)
    exact(ok_inert, "(B_sym x)^(a) in R1 for every population", "trial %d" % trial)
    z1, z2 = rtangent(NS), rtangent(NS)
    exact(dot(z1, mv(S, z2)) == 0, "B_sym vanishes on T x T", "trial %d" % trial)
    kinds = ["shannon", "burg", "tsallis3"]
    x = rjoint(NS)
    G, _ = joint_G(kinds, x, NS, [None] * K)
    exact(all(v == 0 for v in mv(G, mv(S, x))), "G_h(x) B_sym x = 0 (mixed regularizers)",
          "trial %d" % trial)

# 1b. Dimension of B_BB(S) by exact rank of the sampled quadratic constraints.
def sym_basis(N):
    out = []
    for i in range(N):
        for j in range(i, N):
            m = zeros(N, N)
            m[i][j] = Fr(1)
            m[j][i] = Fr(1)
            out.append(m)
    return out


def dim_balanced_sym(ns, samples):
    Nn = sum(ns)
    basis = sym_basis(Nn)
    rows = []
    for _ in range(samples):
        x = rjoint(ns)
        rows.append([dot(x, mv(Bm, x)) for Bm in basis])
    return len(basis) - rank(rows)


for ns in ([2, 2], [2, 3], [3, 3], [2, 2, 3]):
    Nn, Kk = sum(ns), len(ns)
    predicted = Nn * Kk - Kk * (Kk - 1) // 2 - (Nn - Kk + 1)
    got = dim_balanced_sym(ns, Nn * (Nn + 1) // 2 + 12)
    exact(got == predicted, "dim(B_BB cap Sym) = NK - K(K-1)/2 - (N-K+1)",
          "ns=%s dim=%d" % (ns, got))
got1 = dim_balanced_sym([4], 20)
exact(got1 == 0, "single population: balanced symmetric part is zero", "n=4")

# 1c. Dual-volume divergence law with mixed regularizers.
zvec = [Fr(1), Fr(1), Fr(-2)]
Cq = madd(eye(3), outer(zvec, zvec))
Hq = inv(Cq)
REG_SETS = [
    (["shannon", "burg", "tsallis3"], [None, None, None]),
    (["sepquad", "quad", "shannon"], [[Fr(2), Fr(5)], Hq, None]),
    (["burg", "shannon", "sepquad"], [None, None, [Fr(1), Fr(3), Fr(1, 2), Fr(7)]]),
]
for (kinds, datas) in REG_SETS:
    A = rmat(N, N)
    S, _ = sym0_element(NS)
    B = madd(rskew(N), S)
    M = madd(A, B)
    for _ in range(2):
        x = rjoint(NS)
        div = omega_divergence(kinds, x, NS, M, datas)
        exact(div == -surplus_h(kinds, x, NS, A, datas),
              "div_Omega F_{A+B} = -sum_a dW_mix^(h_a)(A^aa)", "%s" % kinds)

# Shannon chart density equals Akin's product of reciprocals.
x = rsimplex(4)
_, d = projected_mobility("shannon", x)
prod = Fr(1)
for v in x:
    prod /= v
exact(d == prod, "Shannon dual density det(F^T H F) = prod 1/x_i", "n=4")

# Separable reduction to the mobility-weighted classical surplus.
for kind in ("shannon", "burg", "tsallis3", "sepquad"):
    for _ in range(3):
        n = RNG.randint(2, 5)
        A = rmat(n, n)
        x = rsimplex(n)
        data = [Fr(RNG.randint(1, 9), RNG.randint(1, 4)) for _ in range(n)]
        Ga, _ = projected_mobility(kind, x, data)
        lhs = -tr(mm(Ga, A))
        H = hess(kind, x, data)
        m = [1 / H[i][i] for i in range(n)]
        Mt = sum(m, Fr(0))
        rhs = Mt * gsurplus(A, [v / Mt for v in m])
        exact(lhs == rhs, "separable surplus = M_tot * dW_mix(A, m_hat)", "%s n=%d" % (kind, n))

# Projected inverse Hessian equals the intrinsic F (F^T H F)^{-1} F^T.
for _ in range(3):
    n = 4
    x = rsimplex(n)
    H = hess("burg", x)
    Hi = inv(H)
    one = [Fr(1)] * n
    Hi1 = mv(Hi, one)
    G1 = msub(Hi, smul(1 / dot(one, Hi1), outer(Hi1, Hi1)))
    G2, _ = projected_mobility("burg", x)
    exact(G1 == G2, "H^-1 - H^-1 11^T H^-1/(1^T H^-1 1) = F(F^T H F)^-1 F^T", "Burg n=4")

# 1d. Equilibrium Jacobian, trace and Bregman law.
def place(A, p, ns):
    """Block-diagonal skew welfare-preserving placement B_0."""
    Nn = sum(ns)
    o = offsets(ns)
    Ap = mv(A, p)
    B0 = zeros(Nn, Nn)
    for a, n in enumerate(ns):
        pa = p[o[a]:o[a + 1]]
        fa = Ap[o[a]:o[a + 1]]
        Wa = dot(pa, fa)
        v = [Wa - f for f in fa]
        nn = dot(pa, pa)
        blk = smul(1 / nn, msub(outer(v, pa), outer(pa, v)))
        for i in range(n):
            for j in range(n):
                B0[o[a] + i][o[a] + j] = blk[i][j]
    return B0


for (kinds, datas) in REG_SETS:
    A = rmat(N, N)
    p = rjoint(NS)
    B0 = place(A, p, NS)
    S, _ = sym0_element(NS)
    M = madd(madd(A, B0), S)
    Mp = mv(M, p)
    exact(is_skew(B0) and blockwise_constant(Mp, NS), "B_0 skew and places p", "%s" % kinds[0])
    o = offsets(NS)
    Ap = mv(A, p)
    A0p = mv(madd(A, B0), p)
    welfare_ok = all(dot(p[o[a]:o[a + 1]], A0p[o[a]:o[a + 1]]) ==
                     dot(p[o[a]:o[a + 1]], Ap[o[a]:o[a + 1]]) and
                     len(set(A0p[o[a]:o[a + 1]])) == 1 for a in range(K))
    exact(welfare_ok, "A+B_0 places p with each population's welfare W_a(p) kept", kinds[0])
    shifts = [dot(p[o[a]:o[a + 1]], mv(S, p)[o[a]:o[a + 1]]) for a in range(K)]
    exact(sum(shifts, Fr(0)) == 0, "gauge term is a lump-sum inter-population transfer",
          "shifts=%s" % ",".join(str(v) for v in shifts))
    z = rtangent(NS)
    xd = [Dual(pi, zi) for pi, zi in zip(p, z)]
    Fd, _ = ftrl_field(kinds, xd, NS, M, datas)
    Gp, _ = joint_G(kinds, p, NS, datas)
    GMz = mv(Gp, mv(M, z))
    exact([f.b for f in Fd] == GMz, "J(p)z = G_h(p) M z at equilibrium", kinds[0])
    # trace on T via frame F
    Fb = zeros(N, N - K)
    col = 0
    for a, n in enumerate(NS):
        for i in range(n - 1):
            Fb[o[a] + i][col] = Fr(1)
            Fb[o[a] + n - 1][col] = Fr(-1)
            col += 1
    Hfull = zeros(N, N)
    xs = blocks_of(p, NS)
    for a, n in enumerate(NS):
        Ha = hess(kinds[a], xs[a], datas[a])
        for i in range(n):
            for j in range(n):
                Hfull[o[a] + i][o[a] + j] = Ha[i][j]
    Ht = mm(T(Fb), mm(Hfull, Fb))
    Jcoord = mm(inv(Ht), mm(T(Fb), mm(M, Fb)))
    exact(tr(Jcoord) == -surplus_h(kinds, p, NS, A, datas), "tr J(p)|_T = -dW_mix^(h)(A,p)",
          kinds[0])
    # Bregman: d/dt sum D(p||x) = (x-p)^T H(x) xdot = (x-p)^T A (x-p)
    x = rjoint(NS)
    Fx, _ = ftrl_field(kinds, x, NS, M, datas)
    Hx = zeros(N, N)
    xs = blocks_of(x, NS)
    for a, n in enumerate(NS):
        Ha = hess(kinds[a], xs[a], datas[a])
        for i in range(n):
            for j in range(n):
                Hx[o[a] + i][o[a] + j] = Ha[i][j]
    w = [xi - pi for xi, pi in zip(x, p)]
    exact(dot(w, mv(Hx, Fx)) == dot(w, mv(A, w)),
          "d/dt sum D_h(p||x) = (x-p)^T A (x-p)", kinds[0])

# Direct Bregman derivative for a polynomial regularizer (Tsallis q=3).
def breg_t3(p, x):
    h = lambda v: sum((t * t * t - t) / 6 for t in v)
    g = [(3 * t * t - 1) / 6 for t in x]
    return h(p) - h(x) - sum((gi * (pi - xi) for gi, pi, xi in zip(g, p, x)), Fr(0) * x[0])


ns2 = [3, 3]
A = rmat(6, 6)
p = rjoint(ns2)
M = madd(A, place(A, p, ns2))
x = rjoint(ns2)
Fx, _ = ftrl_field(["tsallis3", "tsallis3"], x, ns2, M, [None, None])
xd = [Dual(xi, fi) for xi, fi in zip(x, Fx)]
pb, xb = blocks_of(p, ns2), blocks_of(xd, ns2)
val = breg_t3(pb[0], xb[0]) + breg_t3(pb[1], xb[1])
w = [xi - pi for xi, pi in zip(x, p)]
exact(val.b == dot(w, mv(A, w)), "Bregman derivative by dual numbers, Tsallis q=3", "")

# 1e. Pure polymatrix impossibility.
for (kinds, datas) in REG_SETS:
    A = rmat(N, N)
    o = offsets(NS)
    for a, n in enumerate(NS):
        for i in range(n):
            for j in range(n):
                A[o[a] + i][o[a] + j] = Fr(0)
    S, _ = sym0_element(NS)
    M = madd(madd(A, rskew(N)), S)
    x = rjoint(NS)
    exact(omega_divergence(kinds, x, NS, M, datas) == 0,
          "pure polymatrix: div_Omega = 0 for every regularizer and balanced B", kinds[0])
A2 = zeros(4, 4)
for i in range(2):
    for j in range(2, 4):
        A2[i][j] = rfr()
        A2[j][i] = rfr()
for kinds in (["shannon", "shannon"], ["burg", "tsallis3"]):
    x = rjoint([2, 2])
    exact(omega_divergence(kinds, x, [2, 2], madd(A2, rskew(4)), [None, None]) == 0,
          "bimatrix (2x2): zero dual-volume divergence", kinds[1])

# Adversarial controls for Theorem 1.
x = rjoint(NS)
Dg = zeros(N, N)
Dg[0][0] = Fr(1)
adversarial(dot(x, mv(Dg, x)) != 0, "non-skew diagonal transfer is not budget balanced")
# a gauge-type element with sum c != 0
e0 = [Fr(1) if i < NS[0] else Fr(0) for i in range(N)]
bad = madd(outer(e0, e0), outer(e0, e0))
x = rjoint(NS)
adversarial(dot(x, mv(bad, x)) != 0, "block-constant symmetric term with sum c != 0 leaks welfare")
A = rmat(N, N)
x = rjoint(NS)
kinds = ["shannon", "burg", "tsallis3"]
divA = omega_divergence(kinds, x, NS, A, [None] * 3)
divAD = omega_divergence(kinds, x, NS, madd(A, smul(Fr(3), eye(N))), [None] * 3)
adversarial(divA != divAD, "non-balanced symmetric transfer changes the divergence")
# Jacobian formula needs equilibrium.
A = rmat(N, N)
p = rjoint(NS)
z = rtangent(NS)
xd = [Dual(pi, zi) for pi, zi in zip(p, z)]
Fd, _ = ftrl_field(kinds, xd, NS, A, [None] * 3)
Gp, _ = joint_G(kinds, p, NS, [None] * 3)
adversarial([f.b for f in Fd] != mv(Gp, mv(A, z)),
            "off equilibrium the mobility derivative does not drop out")
# Bregman law needs equilibrium.
x = rjoint(NS)
Fx, _ = ftrl_field(["shannon"] * 3, x, NS, A, [None] * 3)
Hx = zeros(N, N)
for i in range(N):
    Hx[i][i] = 1 / x[i]
w = [xi - pi for xi, pi in zip(x, p)]
adversarial(dot(w, mv(Hx, Fx)) != dot(w, mv(A, w)),
            "Bregman law fails when p is not an equilibrium")
# Self-interaction breaks the bimatrix volume law.
A3 = madd(A2, zeros(4, 4))
A3[0][1] = Fr(1)
x = rjoint([2, 2])
adversarial(omega_divergence(["shannon", "shannon"], x, [2, 2], A3, [None, None]) != 0,
            "adding a diagonal-block payoff makes the divergence nonzero")

# ===========================================================================
print("== Theorem 2: placement, lift, phase boundary and arbitrage ==")


def lift_rational(kinds, p, ns, datas, Zt):
    """K = P^T H F Y F^T H P with Y = Ht^-1 Zt Ht^-1 so that F^T K F = Zt."""
    Nn = sum(ns)
    o = offsets(ns)
    Kk = len(ns)
    Fb = zeros(Nn, Nn - Kk)
    col = 0
    for a, n in enumerate(ns):
        for i in range(n - 1):
            Fb[o[a] + i][col] = Fr(1)
            Fb[o[a] + n - 1][col] = Fr(-1)
            col += 1
    Hfull = zeros(Nn, Nn)
    xs = blocks_of(p, ns)
    for a, n in enumerate(ns):
        Ha = hess(kinds[a], xs[a], datas[a])
        for i in range(n):
            for j in range(n):
                Hfull[o[a] + i][o[a] + j] = Ha[i][j]
    P = zeros(Nn, Nn)
    for a, n in enumerate(ns):
        for i in range(n):
            for j in range(n):
                P[o[a] + i][o[a] + j] = (Fr(1) if i == j else Fr(0)) - xs[a][i]
    Ht = mm(T(Fb), mm(Hfull, Fb))
    Hti = inv(Ht)
    Y = mm(Hti, mm(Zt, Hti))
    HF = mm(Hfull, Fb)
    Kmat = mm(T(P), mm(HF, mm(Y, mm(T(HF), P))))
    return Kmat, Fb, Ht, Hfull, P


for (kinds, datas) in REG_SETS:
    p = rjoint(NS)
    d = N - K
    Zt = rskew(d)
    Km, Fb, Ht, Hfull, P = lift_rational(kinds, p, NS, datas, Zt)
    exact(is_skew(Km), "lift K(Z) is skew", kinds[0])
    exact(all(v == 0 for v in mv(Km, p)), "K(Z) p = 0: zero payoff shift in every population",
          kinds[0])
    exact(mm(T(Fb), mm(Km, Fb)) == Zt, "F^T K(Z) F = Z (surjective tangent lift)", kinds[0])
    A = rmat(N, N)
    B0 = place(A, p, NS)
    M = madd(madd(A, B0), Km)
    J = mm(inv(Ht), mm(T(Fb), mm(M, Fb)))
    exact(tr(J) == -surplus_h(kinds, p, NS, A, datas),
          "tangent trace independent of the lift parameter", kinds[0])
    adversarial(not all(v == 0 for v in mv(mm(Hfull, mm(Fb, mm(Zt, T(mm(Hfull, Fb))))), p)),
                "lift without the projector P_p moves the equilibrium payoff")

# Numerical orthonormal frame and the Givens + triangular optimum.
def cholesky(Mf):
    n = len(Mf)
    Lc = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(Lc[i][k] * Lc[j][k] for k in range(j))
            if i == j:
                Lc[i][j] = math.sqrt(Mf[i][i] - s)
            else:
                Lc[i][j] = (Mf[i][j] - s) / Lc[j][j]
    return Lc


def fmm(a, b):
    bt = list(zip(*b))
    return [[sum(x * y for x, y in zip(r, c)) for c in bt] for r in a]


def fT(a):
    return [list(r) for r in zip(*a)]


def finv_lower(Lc):
    n = len(Lc)
    out = [[0.0] * n for _ in range(n)]
    for c in range(n):
        for i in range(n):
            s = (1.0 if i == c else 0.0) - sum(Lc[i][k] * out[k][c] for k in range(i))
            out[i][c] = s / Lc[i][i]
    return out


def equal_diagonal(Sf):
    """Givens rotations producing Q with Q^T S Q of constant diagonal."""
    d = len(Sf)
    mu = sum(Sf[i][i] for i in range(d)) / d
    Q = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    Sw = [row[:] for row in Sf]
    free = list(range(d))
    while len(free) > 1:
        lo = min(free, key=lambda i: Sw[i][i])
        hi = max(free, key=lambda i: Sw[i][i])
        if abs(Sw[lo][lo] - mu) < 1e-15:
            free.remove(lo)
            continue
        a, b, r = Sw[lo][lo], Sw[hi][hi], Sw[lo][hi]
        t = (-r + math.sqrt(r * r + (b - mu) * (mu - a))) / (b - mu)
        cth, sth = 1 / math.sqrt(1 + t * t), t / math.sqrt(1 + t * t)
        R = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        R[lo][lo], R[hi][lo], R[lo][hi], R[hi][hi] = cth, sth, -sth, cth
        Sw = fmm(fT(R), fmm(Sw, R))
        Q = fmm(Q, R)
        free.remove(lo)
    return Q, Sw, mu


for (kinds, datas) in REG_SETS[:2]:
    p = rjoint(NS)
    A = rmat(N, N)
    Km, Fb, Ht, Hfull, P = lift_rational(kinds, p, NS, datas, zeros(N - K, N - K))
    Lc = cholesky([[float(v) for v in r] for r in Ht])
    # orthonormal frame L = F Lc^{-T}
    Lf = fmm([[float(v) for v in r] for r in Fb], fT(finv_lower(Lc)))
    Hf = [[float(v) for v in r] for r in Hfull]
    LtHL = fmm(fT(Lf), fmm(Hf, Lf))
    err = max(abs(LtHL[i][j] - (1.0 if i == j else 0.0)) for i in range(N - K) for j in range(N - K))
    numerical(err, 1e-12, "H(p)-orthonormal frame L^T H L = I (%s)" % kinds[0])
    Gp, _ = joint_G(kinds, p, NS, datas)
    LLt = fmm(Lf, fT(Lf))
    err = max(abs(LLt[i][j] - float(Gp[i][j])) for i in range(N) for j in range(N))
    numerical(err, 1e-12, "L L^T = G_h(p) (%s)" % kinds[0])
    Af = [[float(v) for v in r] for r in A]
    Sym = [[(Af[i][j] + Af[j][i]) / 2 for j in range(N)] for i in range(N)]
    Sf = fmm(fT(Lf), fmm(Sym, Lf))
    Q, Sw, mu = equal_diagonal(Sf)
    err = max(abs(Sw[i][i] - mu) for i in range(N - K))
    numerical(err, 1e-11, "Givens rotations equalize the tangent diagonal (%s)" % kinds[0])
    dd = N - K
    Zp = [[0.0] * dd for _ in range(dd)]
    for i in range(dd):
        for j in range(i + 1, dd):
            Zp[i][j] = Sw[i][j]
            Zp[j][i] = -Sw[i][j]
    Zf = fmm(Q, fmm(Zp, fT(Q)))
    Nmat = [[Sf[i][j] + Zf[i][j] for j in range(dd)] for i in range(dd)]
    Ut = fmm(fT(Q), fmm(Nmat, Q))
    err = max([abs(Ut[i][j]) for i in range(dd) for j in range(i)] +
              [abs(Ut[i][i] - mu) for i in range(dd)])
    numerical(err, 1e-11, "S+Z triangular with diagonal -dW/d (%s)" % kinds[0])
    mu_exact = float(-surplus_h(kinds, p, NS, A, datas)) / dd
    numerical(abs(mu - mu_exact), 1e-12, "optimal abscissa equals -dW_mix^(h)/d (%s)" % kinds[0])

# Minimal (2,2) Shannon arbitrage example, exact.
p1, p2 = Fr(1, 4), Fr(1, 2)
a_, b_ = p1 * (1 - p1), p2 * (1 - p2)
s1, s2 = Fr(-1), Fr(4)
dW1, dW2 = a_ * s1, b_ * s2
exact(dW1 == Fr(-3, 16) and dW2 == 1 and dW1 + dW2 == Fr(13, 16),
      "(2,2) example: dW_1 = -3/16 < 0, dW_2 = 1, total 13/16")


def J22(tau, a, b, s1, s2, b1=Fr(0), b2=Fr(0)):
    return [[-a * s1, a * (tau + b1)], [-b * (tau - b2), -b * s2]]


for tau, hurwitz in ((Fr(0), False), (Fr(2), False), (Fr(3), True), (Fr(-3), True)):
    Jm = J22(tau, a_, b_, s1, s2)
    t_, dt_ = tr(Jm), det(Jm)
    ok = (t_ < 0 and dt_ > 0)
    exact(ok == hurwitz and t_ == -Fr(13, 16), "(2,2) Hurwitz iff |tau|>2", "tau=%s" % tau)
Jm = J22(Fr(19, 4), a_, b_, s1, s2)
exact(det(J22(Fr(0), a_, b_, s1, s2)) == Fr(-3, 16), "(2,2) det at tau=0 is -3/16")
tau2 = Fr(361, 48)
detv = -a_ * s1 * (-b_ * s2) + a_ * b_ * tau2
exact(detv == Fr(169, 1024), "(2,2) optimal double root -13/32 at tau^2 = 361/48")
adversarial(-a_ * s1 > 0, "population-wise balance: frozen 1x1 block 3/16 > 0 is unstable")

# Population-wise balance characterization and dimension.
def popwise_element(ns):
    Nn = sum(ns)
    o = offsets(ns)
    B = zeros(Nn, Nn)
    Kk = len(ns)
    bvec = {}
    for a in range(Kk):
        for b in range(Kk):
            if a != b:
                bvec[(a, b)] = [rfr() for _ in range(ns[a])]
    for a, n in enumerate(ns):
        Sk = rskew(n)
        cvec = [sum((bvec[(a, b)][i] for b in range(Kk) if b != a), Fr(0)) for i in range(n)]
        for i in range(n):
            for j in range(n):
                B[o[a] + i][o[a] + j] = Sk[i][j] - cvec[i]
        for b in range(Kk):
            if b != a:
                for i in range(n):
                    for j in range(ns[b]):
                        B[o[a] + i][o[b] + j] = bvec[(a, b)][i]
    return B


for _ in range(3):
    B = popwise_element(NS)
    ok = True
    ok2 = True
    o = offsets(NS)
    for _ in range(5):
        x = rjoint(NS)
        Bx = mv(B, x)
        for a in range(K):
            ok &= dot(x[o[a]:o[a + 1]], Bx[o[a]:o[a + 1]]) == 0
            cvec = [sum((B[o[a] + i][o[b]] for b in range(K) if b != a), Fr(0))
                    for i in range(NS[a])]
            skew_part = [[B[o[a] + i][o[a] + j] + cvec[i]
                          for j in range(NS[a])] for i in range(NS[a])]
            ok2 &= is_skew(skew_part)
            ok2 &= Bx[o[a]:o[a + 1]] == mv(skew_part, x[o[a]:o[a + 1]])
    exact(ok, "population-wise balanced family satisfies every population's balance")
    exact(ok2, "population-wise balance acts as block-diagonal skew transfer")
    z1, z2 = rtangent(NS), rtangent(NS)
    cross = all(dot(z1[o[a]:o[a + 1]], mv(block(B, NS, a, b), z2[o[b]:o[b + 1]])) == 0
                for a in range(K) for b in range(K) if a != b)
    exact(cross, "population-wise balance: Pi_Ta B^ab Pi_Tb = 0 for a != b")


def dim_popwise(ns, samples):
    Nn = sum(ns)
    o = offsets(ns)
    rows = []
    for _ in range(samples):
        x = rjoint(ns)
        for a in range(len(ns)):
            row = []
            for i in range(Nn):
                for j in range(Nn):
                    row.append(x[i] * x[j] if o[a] <= i < o[a + 1] else Fr(0))
            rows.append(row)
    return Nn * Nn - rank(rows)


for ns in ([2, 2], [2, 3], [2, 2, 2]):
    Kk = len(ns)
    pred = sum(n * (n - 1) // 2 + (Kk - 1) * n for n in ns)
    got = dim_popwise(ns, 3 * sum(ns) ** 2)
    exact(got == pred, "dim population-wise balanced space", "ns=%s dim=%d" % (ns, got))

Bx = zeros(4, 4)
u1 = [Fr(3, 4), Fr(-1, 4)]
v2 = [Fr(1, 2), Fr(-1, 2)]
for i in range(2):
    for j in range(2):
        Bx[i][2 + j] = u1[i] * v2[j]
        Bx[2 + j][i] = -u1[i] * v2[j]
x = [Fr(1, 3), Fr(2, 3), Fr(1, 5), Fr(4, 5)]
Bxx = mv(Bx, x)
adversarial(dot(x[:2], Bxx[:2]) != 0 and dot(x, Bxx) == 0,
            "cross-population skew transfer is aggregate- but not population-wise balanced")
# negative aggregate surplus: trace positive for every lift
for (kinds, datas) in REG_SETS[:2]:
    p = rjoint(NS)
    A = rmat(N, N)
    sh = surplus_h(kinds, p, NS, A, datas)
    if sh > 0:
        A = smul(Fr(-1), A)
    sh = surplus_h(kinds, p, NS, A, datas)
    ok = True
    for _ in range(3):
        Km, Fb, Ht, _, _ = lift_rational(kinds, p, NS, datas, rskew(N - K))
        Jm = mm(inv(Ht), mm(T(Fb), mm(madd(madd(A, place(A, p, NS)), Km), Fb)))
        ok &= tr(Jm) == -sh and tr(Jm) > 0
    adversarial(ok, "negative aggregate surplus: every lift has positive trace (%s)" % kinds[0])
# decoupled populations under population-wise balance
Adec = zeros(4, 4)
Adec[0][1] = Adec[1][0] = Fr(-1, 2)
Adec[2][3] = Adec[3][2] = Fr(2)
p = [p1, 1 - p1, p2, 1 - p2]
d1 = surplus_h(["shannon", "shannon"], p, [2, 2], [[Adec[i][j] if i < 2 and j < 2 else Fr(0)
                                                     for j in range(4)] for i in range(4)],
               [None, None])
dt = surplus_h(["shannon", "shannon"], p, [2, 2], Adec, [None, None])
adversarial(d1 < 0 and dt > 0,
            "decoupled game: aggregate surplus %s > 0 but population 1 surplus %s < 0" % (dt, d1))

# ===========================================================================
print("== Theorem 3: regularizer hierarchy and Tsallis phase reversal ==")


def class3_quadratic_trace(A, n):
    z = [Fr(1), Fr(1), Fr(-2)] + [Fr(0)] * (n - 3)
    Gq = madd(msub(eye(n), smul(Fr(1, n), outer([Fr(1)] * n, [Fr(1)] * n))), outer(z, z))
    return -tr(mm(Gq, A))


for n in range(3, 9):
    A = zeros(n, n)
    A[0][1] = A[1][0] = Fr(-1)
    sig = [A[i][j] + A[j][i] - A[i][i] - A[j][j] for i in range(n) for j in range(i + 1, n)]
    exact(max(sig) == 0, "class-3 witness: every pairwise surplus <= 0", "n=%d" % n)
    z = [Fr(1), Fr(1), Fr(-2)] + [Fr(0)] * (n - 3)
    exact(dot(z, mv(A, z)) == -2, "class-3 witness: z^T A z = -2 < 0", "n=%d" % n)
    Hq_n = inv(madd(eye(n), outer(z, z)))
    Gq, _ = projected_mobility("quad", rsimplex(n), Hq_n)
    exact(-tr(mm(Gq, A)) == 2 - Fr(2, n) and class3_quadratic_trace(A, n) == 2 - Fr(2, n),
          "coupled quadratic regularizer gives dW^(h) = 2 - 2/n > 0", "n=%d" % n)
    ok = True
    for _ in range(25):
        y = rsimplex(n)
        ok &= gsurplus(A, y) < 0
    adversarial(ok, "class-3 witness fails every separable regularizer (25 random mobilities, n=%d)" % n)
A = zeros(3, 3)
A[0][1] = A[1][0] = Fr(-10)
Hq3 = inv(madd(eye(3), outer(zvec, zvec)))
Gq3, _ = projected_mobility("quad", [Fr(1, 3)] * 3, Hq3)
exact(dot(zvec, mv(A, zvec)) == -20 and -tr(mm(Gq3, A)) == Fr(40, 3),
      "scaled witness A12=A21=-10: z^T A z=-20, dW^(h)=40/3")
exact(Hq3 == msub(eye(3), smul(Fr(1, 7), outer(zvec, zvec))),
      "explicit Hessian (I+zz^T)^{-1} = I - zz^T/7")

# Class 2 but not class 1.
A = zeros(3, 3)
A[0][1] = A[1][0] = Fr(1)
A[0][2] = A[2][0] = A[1][2] = A[2][1] = Fr(-1)
pu = [Fr(1, 3)] * 3
exact(gsurplus(A, pu) == Fr(-2, 9), "class-2 witness fails Shannon at uniform p: g=-2/9")
Gs, _ = projected_mobility("sepquad", pu, [Fr(4), Fr(4), Fr(1)])
exact(-tr(mm(Gs, A)) > 0, "class-2 witness stabilizable with separable weights (4,4,1)",
      "dW=%s" % (-tr(mm(Gs, A))))
exact(-tr(mm(Gs, A)) == 9 * gsurplus(A, [Fr(4, 9), Fr(4, 9), Fr(1, 9)]) and
      gsurplus(A, [Fr(4, 9), Fr(4, 9), Fr(1, 9)]) == Fr(16, 81),
      "separable value equals M_tot * g(m_hat) = 9 * 16/81")
for n in range(3, 8):
    for _ in range(2):
        p = rsimplex(n)
        A = zeros(n, n)
        c = 1 + p[0] * p[1] / ((p[0] + p[1]) * (1 - p[0] - p[1]))
        A[0][1] = A[1][0] = Fr(1, 2)
        for j in range(2, n):
            A[0][j] = A[j][0] = A[1][j] = A[j][1] = -c / 2
        exact(gsurplus(A, p) < 0 and max(A[i][j] + A[j][i] for i in range(n)
                                         for j in range(i + 1, n)) > 0,
              "class 2 minus class 1 witness at random p", "n=%d" % n)
# n = 2 collapse.
ok = True
for _ in range(40):
    A = rmat(2, 2)
    p = rsimplex(2)
    sig = A[0][1] + A[1][0] - A[0][0] - A[1][1]
    z = [Fr(1), Fr(-1)]
    c1_ = gsurplus(A, p) > 0
    c3_ = dot(z, mv(A, z)) < 0
    ok &= (c1_ == c3_ == (sig > 0))
adversarial(ok, "n=2: Shannon, separable and general classes coincide (40 random games)")

# Tsallis family.
pT = [Fr(1, 2), Fr(1, 4), Fr(1, 4)]
Aplus = [[Fr(0), Fr(-3), Fr(-3)], [Fr(-3), Fr(0), Fr(8)], [Fr(-3), Fr(8), Fr(0)]]
Aminus = [[Fr(0), Fr(3), Fr(3)], [Fr(3), Fr(0), Fr(-16)], [Fr(3), Fr(-16), Fr(0)]]


def tsallis_surplus_exact(A, p, q):
    m = [v ** (2 - q) for v in p]
    Mt = sum(m, Fr(0))
    return Mt * gsurplus(A, [v / Mt for v in m])


expected = {("+", 0): Fr(-1, 3), ("+", 1): Fr(-1, 2), ("+", 2): Fr(4, 3),
            ("-", 0): Fr(1, 6), ("-", 1): Fr(-1, 2), ("-", 2): Fr(-20, 3)}
for q in (0, 1, 2):
    exact(tsallis_surplus_exact(Aplus, pT, q) == expected[("+", q)],
          "Tsallis surplus A+", "q=%d value %s" % (q, expected[("+", q)]))
    exact(tsallis_surplus_exact(Aminus, pT, q) == expected[("-", q)],
          "Tsallis surplus A-", "q=%d value %s" % (q, expected[("-", q)]))
for q, kind in ((0, "burg"), (1, "shannon"), (3, "tsallis3")):
    Ga, _ = projected_mobility(kind, pT)
    exact(-tr(mm(Ga, Aplus)) == tsallis_surplus_exact(Aplus, pT, q),
          "Tsallis closed form matches projected mobility", "q=%d" % q)
for q in range(-3, 6):
    t = Fr(2) ** (q - 2) if q >= 2 else Fr(1, 2 ** (2 - q))
    exact(tsallis_surplus_exact(Aplus, pT, q) == t * t * (16 * t - 12) / (1 + 2 * t) and
          tsallis_surplus_exact(Aminus, pT, q) == t * t * (12 - 32 * t) / (1 + 2 * t),
          "Tsallis surplus = t^2 (16t-12)/(1+2t), t=2^(q-2)", "q=%d" % q)


def tsallis_float(A, p, q):
    m = [float(v) ** (2 - q) for v in p]
    Mt = sum(m)
    y = [v / Mt for v in m]
    return Mt * sum(y[i] * y[j] * float(A[i][j] + A[j][i] - A[i][i] - A[j][j])
                    for i in range(3) for j in range(i + 1, 3))


qs = math.log2(3)
numerical(abs(tsallis_float(Aplus, pT, qs)), 1e-14, "A+ surplus vanishes at q* = log2 3")
numerical(abs(tsallis_float(Aminus, pT, qs - 1)), 1e-14,
          "A- surplus vanishes at q* = log2(3/2)")
grid = [-1 + 0.01 * k for k in range(401)]
sp = [tsallis_float(Aplus, pT, q) > 0 for q in grid]
sm = [tsallis_float(Aminus, pT, q) > 0 for q in grid]
adversarial(all(sp[k] == (grid[k] > qs) for k in range(len(grid))),
            "A+: Tsallis stabilizable exactly for q > log2 3 on grid [-1,3]")
adversarial(all(sm[k] == (grid[k] < qs - 1) for k in range(len(grid))),
            "A-: Tsallis stabilizable exactly for q < log2(3/2) on grid [-1,3]")
adversarial(all(tsallis_surplus_exact(Aplus, [Fr(1, 3)] * 3, q) ==
                tsallis_surplus_exact(Aplus, [Fr(1, 3)] * 3, 1) * Fr(3) ** (q - 1)
                if q >= 1 else True for q in range(1, 4)) and
            all((tsallis_surplus_exact(Aplus, [Fr(1, 3)] * 3, q) > 0) ==
                (gsurplus(Aplus, [Fr(1, 3)] * 3) > 0) for q in range(-2, 5)),
            "uniform target: no Tsallis phase reversal is possible")


def phi_prime(q, t):
    if q == 1:
        return math.log(t) + 1
    if q == 0:
        return -1 / t
    return (q * t ** (q - 1) - 1) / (q * (q - 1))


adversarial(phi_prime(2, 1e-12) > -1 and phi_prime(3, 1e-12) > -1 and
            phi_prime(0.5, 1e-12) < -1e5 and phi_prime(0, 1e-12) < -1e11 and
            phi_prime(1, 1e-12) < -25,
            "steepness: phi_q'(0+) finite for q>1, divergent for q<=1")

# ===========================================================================
print("== Theorem 4: (2,2) equipartition, Melnikov law, heteroclinic index ==")
# Polynomial identity x(1-x) = pq + (q-p) xi - xi^2.
for _ in range(5):
    pp = rsimplex(2)[0]
    xx = rsimplex(2)[0]
    xi = xx - pp
    exact(xx * (1 - xx) == pp * (1 - pp) + (1 - 2 * pp) * xi - xi * xi,
          "mobility x(1-x) is quadratic in xi with leading coefficient -1")


def corner_data(tau, p1, p2, s1, s2, b1, b2, g1=Fr(0), g2=Fr(0)):
    """Return list of (contracting |c|, expanding e) along the boundary cycle."""
    q1, q2 = 1 - p1, 1 - p2

    def P1(xi, et):
        return -s1 * xi + (tau + b1) * et + g1

    def P2(xi, et):
        return -(tau - b2) * xi - s2 * et + g2

    out = []
    for (X, Y) in ((0, 0), (0, 1), (1, 1), (1, 0)):
        xi = -p1 if X == 0 else q1
        et = -p2 if Y == 0 else q2
        lx = P1(xi, et) if X == 0 else -P1(xi, et)
        ly = P2(xi, et) if Y == 0 else -P2(xi, et)
        out.append((lx, ly))
    return out


def rho_het(tau, *args):
    cd = corner_data(tau, *args)
    r = Fr(1)
    for lx, ly in cd:
        if lx < 0 < ly:
            r *= -lx / ly
        elif ly < 0 < lx:
            r *= -ly / lx
        else:
            return None
    return r


cases = [
    (Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4), Fr(0), Fr(0), Fr(0), Fr(0)),
    (Fr(1, 5), Fr(13, 20), Fr(-3), Fr(7), Fr(2), Fr(-5), Fr(1), Fr(-2)),
    (Fr(2, 7), Fr(3, 5), Fr(5), Fr(-2), Fr(-1), Fr(3), Fr(-3), Fr(1, 2)),
]
for (pp1, pp2, ss1, ss2, bb1, bb2, gg1, gg2) in cases:
    dW = pp1 * (1 - pp1) * ss1 + pp2 * (1 - pp2) * ss2
    lim = -dW / (pp1 * (1 - pp1) * pp2 * (1 - pp2))
    for sgn in (1, -1):
        prev = None
        errs = []
        for k in (3, 4, 5, 6):
            tau = sgn * Fr(10) ** k
            r = rho_het(tau, pp1, pp2, ss1, ss2, bb1, bb2, gg1, gg2)
            val = abs(float(tau)) * math.log(float(r))
            errs.append(abs(val - float(lim)) * 10 ** k)
        numcheck(max(errs) < 1e4,
              "corner cycle well formed, |tau| log rho_het = limit + O(1/tau)",
              "sign %d, max tau*error %.2f" % (sgn, max(errs)))
        numerical(abs(abs(float(Fr(10) ** 6)) * math.log(float(
            rho_het(sgn * Fr(10) ** 6, pp1, pp2, ss1, ss2, bb1, bb2, gg1, gg2))) - float(lim)),
            1e-3, "|tau| log rho_het -> -dW/(p1q1p2q2) = %.6f (sign %d)" % (float(lim), sgn))
    r_big = rho_het(Fr(10) ** 4, pp1, pp2, ss1, ss2, bb1, bb2, gg1, gg2)
    if dW > 0:
        exact(r_big < 1, "dW>0: boundary cycle repelling, rho_het < 1", "dW=%s" % dW)
    else:
        adversarial(r_big > 1, "dW<0: boundary cycle attracting, rho_het > 1 (dW=%s)" % dW)

# Exact first-order coefficient of rho_het via a rational series check.
pp1, pp2, ss1, ss2 = Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4)
dW = pp1 * (1 - pp1) * ss1 + pp2 * (1 - pp2) * ss2
c1 = dW / (pp1 * (1 - pp1) * pp2 * (1 - pp2))
resids = []
for k in (4, 6, 8, 10):
    tau = Fr(10) ** k
    r = rho_het(tau, pp1, pp2, ss1, ss2, Fr(0), Fr(0))
    resids.append((r - 1 + c1 / tau) * tau * tau)
exact(all(abs(v) < 1000 for v in resids) and abs(resids[-1] - resids[-2]) < Fr(1, 10 ** 3),
      "rho_het = 1 - dW/(tau p1q1p2q2) + O(tau^-2) in exact arithmetic",
      "tau^2 residuals %s" % ",".join("%.6f" % float(v) for v in resids))
# zero aggregate surplus: second-order behavior
r0 = rho_het(Fr(10) ** 6, Fr(1, 4), Fr(1, 2), Fr(-16, 3), Fr(4), Fr(0), Fr(0))
adversarial(abs(float(Fr(10) ** 6) * math.log(float(r0))) < 1e-4,
            "dW_tot = 0: |tau| log rho_het -> 0 (no first-order index)")
# small gain: no heteroclinic cycle
def edges_cycle(tau, p1, p2, s1, s2, b1=Fr(0), b2=Fr(0)):
    q1, q2 = 1 - p1, 1 - p2
    P1 = lambda xi, et: -s1 * xi + (tau + b1) * et
    P2 = lambda xi, et: -(tau - b2) * xi - s2 * et
    sg = 1 if tau > 0 else -1
    # affine in the free coordinate: endpoint signs decide
    e1 = all(sg * P2(-p1, et) > 0 for et in (-p2, q2))
    e2 = all(sg * P1(xi, q2) > 0 for xi in (-p1, q1))
    e3 = all(sg * P2(q1, et) < 0 for et in (-p2, q2))
    e4 = all(sg * P1(xi, -p2) < 0 for xi in (-p1, q1))
    return e1 and e2 and e3 and e4


exact(edges_cycle(Fr(50), Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4)) and
      edges_cycle(Fr(-50), Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4)),
      "tau = +-50: every edge is a monotone connection of the corner cycle")
adversarial(not edges_cycle(Fr(1, 2), Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4)),
            "tau = 1/2: an edge carries a boundary rest point, no heteroclinic cycle")

# Average Lyapunov weights certifying permanence at tau = 50.
tau = Fr(50)
cd = corner_data(tau, Fr(1, 4), Fr(1, 2), Fr(-1), Fr(4), Fr(0), Fr(0))
(c00x, c00y), (c01x, c01y), (c11x, c11y), (c10x, c10y) = cd
r00, r01, r11, r10 = -c00x / c00y, -c01y / c01x, -c11x / c11y, -c10y / c10x
rho = r00 * r01 * r11 * r10
exact(rho < 1, "tau=50: rho_het < 1", "rho=%.6f" % float(rho))
b1w = Fr(1)
gamma = Fr(1) + (1 - rho) / 8
a2w = gamma * b1w * r10
b2w = gamma * a2w * r11
a1w = gamma * b2w * r01
psi = {
    (0, 0): a1w * c00x + b1w * c00y,
    (0, 1): a1w * c01x + b2w * c01y,
    (1, 1): a2w * c11x + b2w * c11y,
    (1, 0): a2w * c10x + b1w * c10y,
}
exact(all(v > 0 for v in psi.values()) and min(a1w, a2w, b1w, b2w) > 0,
      "explicit average Lyapunov weights positive at all four corners",
      "psi=%s" % ",".join("%.4f" % float(v) for v in psi.values()))
cdn = corner_data(Fr(50), Fr(1, 4), Fr(1, 2), Fr(3), Fr(-4), Fr(0), Fr(0))
rn = 1
for i, (lx, ly) in enumerate(cdn):
    rn *= (-lx / ly) if lx < 0 else (-ly / lx)
adversarial(rn > 1, "dW<0: chain inequalities for positive weights are infeasible (rho>1)")

# --------------------------- numerical orbits ------------------------------


def rk4(f, s, h):
    k1 = f(s)
    k2 = f([a + h / 2 * b for a, b in zip(s, k1)])
    k3 = f([a + h / 2 * b for a, b in zip(s, k2)])
    k4 = f([a + h * b for a, b in zip(s, k3)])
    return [a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(s, k1, k2, k3, k4)]


def orbit(mu, p1, p2, x0, h, pert=None, eps=0.0):
    """One revolution from (x0, p2), x0 > p1, back to the section eta = 0.
    Returns [x, y, int xi^2, int eta^2, int xi, int eta, int xi*eta, t]."""
    def f(s):
        x, y = s[0], s[1]
        xi, et = x - p1, y - p2
        P1, P2 = et, -xi
        if pert:
            u, v = pert(xi, et)
            P1 += eps * u
            P2 += eps * v
        return [mu(x) * P1, mu(y) * P2, xi * xi, et * et, xi, et, xi * et, 1.0]

    s = [x0, p2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    n = 0
    while True:
        s2 = rk4(f, s, h)
        n += 1
        if n > 10 and s[1] - p2 > 0 and s2[1] - p2 <= 0:
            def g(st):
                d_ = f(st)
                return [di / d_[1] for di in d_]
            return rk4(g, s, p2 - s[1])
        s = s2


def KL(p, x):
    return p * math.log(p / x) + (1 - p) * math.log((1 - p) / (1 - x))


def IS(p, x):
    return (p / x - math.log(p / x) - 1 + (1 - p) / (1 - x) - math.log((1 - p) / (1 - x)) - 1)


def D_t3(p, x):
    phi = lambda t: (t ** 3 - t) / 6
    dphi = lambda t: (3 * t * t - 1) / 6
    return (phi(p) + phi(1 - p) - phi(x) - phi(1 - x) - (dphi(x) - dphi(1 - x)) * (p - x))


def D_euc(p, x):
    return (x - p) ** 2


def solve_level(D, p1, E):
    lo, hi = p1, 1 - 1e-15
    for _ in range(200):
        m = (lo + hi) / 2
        if D(p1, m) < E:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


mu_sh = lambda x: x * (1 - x)
mu_burg = lambda x: x * x * (1 - x) ** 2 / (x * x + (1 - x) ** 2)
mu_euc = lambda x: 0.5
mu_t3 = lambda x: 1.0

for (pp1, pp2) in ((0.2, 0.65), (0.25, 0.5), (0.7, 0.4)):
    for E in (0.05, 0.5, 2.0):
        x0 = solve_level(KL, pp1, E)
        s = orbit(mu_sh, pp1, pp2, x0, 0.002)
        Tp = s[7]
        a, b = pp1 * (1 - pp1), pp2 * (1 - pp2)
        c1v, c2v = s[2] / Tp / a, s[3] / Tp / b
        err = max(abs(c1v - c2v), abs(s[4] / Tp), abs(s[5] / Tp), abs(s[6] / Tp),
                  abs(KL(pp1, s[0]) + KL(pp2, s[1]) - E))
        numerical(err, 1e-11, "Shannon equipartition p=(%.2f,%.2f) E=%.2f c=%.6f T=%.4f"
                  % (pp1, pp2, E, c1v, Tp))
        numcheck(0 < c1v < 1, "orbit multiplier c(E) in (0,1)", "c=%.6f" % c1v)

# Melnikov comparison for a perturbation with cross blocks.
pp1, pp2 = 0.25, 0.5
ss1, ss2, bb1, bb2 = -1.0, 4.0, 3.0, -2.0
a, b = pp1 * (1 - pp1), pp2 * (1 - pp2)
dWt = a * ss1 + b * ss2
for E in (0.3, 1.0):
    x0 = solve_level(KL, pp1, E)
    s = orbit(mu_sh, pp1, pp2, x0, 0.002)
    Tp, cE = s[7], s[2] / s[7] / a
    for eps in (1e-3, 5e-4):
        sp = orbit(mu_sh, pp1, pp2, x0, 0.002,
                   lambda xi, et: (-ss1 * xi + bb1 * et, bb2 * xi - ss2 * et), eps)
        dH = KL(pp1, sp[0]) + KL(pp2, sp[1]) - E
        pred = -eps * Tp * cE * dWt
        numerical(abs(dH - pred) / abs(pred), 30 * eps,
                  "Melnikov dH = -eps T c dW_tot (E=%.1f eps=%.0e, cross blocks on)" % (E, eps))

# Semi-global Shannon arbitrage convergence at gain tau = 20.
def real_time_22(mu, p1, p2, s1, s2, tau, b1=0.0, b2=0.0):
    def f(s):
        xi, et = s[0] - p1, s[1] - p2
        return [mu(s[0]) * (-s1 * xi + (tau + b1) * et),
                mu(s[1]) * (-(tau - b2) * xi - s2 * et)]
    return f


f22 = real_time_22(mu_sh, 0.25, 0.5, -1.0, 4.0, 20.0)
worst = 0.0
for k in range(6):
    ang = 2 * math.pi * k / 6
    # start on H = 1.5 along direction ang in logit coordinates
    lo, hi = 0.0, 20.0
    for _ in range(100):
        r = (lo + hi) / 2
        xs = 1 / (1 + math.exp(-(math.log(1 / 3) + r * math.cos(ang))))
        ys = 1 / (1 + math.exp(-(r * math.sin(ang))))
        if KL(0.25, xs) + KL(0.5, ys) < 1.5:
            lo = r
        else:
            hi = r
    st = [xs, ys]
    for _ in range(40000):
        st = rk4(f22, st, 0.002)
    worst = max(worst, KL(0.25, st[0]) + KL(0.5, st[1]))
numerical(worst, 1e-12, "semi-global: six starts on {H=1.5} converge to p at tau=20 (t=80)")

# ===========================================================================
print("== Theorem 5: averaged Lyapunov function and non-Shannon breaking ==")
# Homological identity Q + L0 W = -dW H2.
for _ in range(6):
    a, b = rfr(1, 9), rfr(1, 9)
    s1, s2, beta = rfr(), rfr(), rfr()
    xi, et = rfr(), rfr()
    Wx = -beta * xi / (2 * a) + (s2 * b - s1 * a) * et / (2 * a * b)
    We = beta * et / (2 * b) + (s2 * b - s1 * a) * xi / (2 * a * b)
    L0W = Wx * a * et + We * (-b * xi)
    Q = -s1 * xi * xi + beta * xi * et - s2 * et * et
    H2 = xi * xi / (2 * a) + et * et / (2 * b)
    exact(Q + L0W == -(a * s1 + b * s2) * H2, "homological equation Q + L0 W = -dW H2")

# Exact Bregman energy derivative for the gain system: dH/ds = eps*Q.
for kind, mu_f in (("shannon", lambda t: t * (1 - t)),
                   ("burg", lambda t: t * t * (1 - t) ** 2 / (t * t + (1 - t) ** 2))):
    p1, p2 = Fr(1, 4), Fr(1, 2)
    x, y = Fr(2, 7), Fr(5, 9)
    s1, s2, b1, b2, tau = Fr(-1), Fr(4), Fr(3), Fr(-2), Fr(17)
    xi, et = x - p1, y - p2
    xd = mu_f(x) * (-s1 * xi + (tau + b1) * et)
    yd = mu_f(y) * (-(tau - b2) * xi - s2 * et)
    dH = xi / mu_f(x) * xd + et / mu_f(y) * yd
    exact(dH == -s1 * xi * xi + (b1 + b2) * xi * et - s2 * et * et,
          "energy derivative independent of gain", kind)

# Tsallis effective mobilities.
def mu_q(q):
    def f(x):
        y = 1 - x
        if q == 1:
            return x * y
        if q == 2:
            return Fr(1, 2) + 0 * x
        if q == 3:
            return Fr(1) + 0 * x
        s = q - 2
        return 1 / (x ** s + y ** s)
    return f


for q in (1, 2, 3):
    vals = set(second_derivative(mu_q(q), Fr(k, 11)) for k in range(1, 11))
    exact(len(vals) == 1, "mu_q'' constant (exact equipartition at every amplitude)", "q=%d" % q)
for q in (0, -1, 4, 5):
    vals = set(second_derivative(mu_q(q), Fr(k, 11)) for k in range(1, 6))
    adversarial(len(vals) > 1, "q=%d: mu_q'' non-constant, equipartition coefficient not identically zero" % q)

# Burg: mu_0 = w^2/(1-2w), mu_0'' = 3/u^2 - 2/u^3 + 1 with u = 1-2w.
for k in range(1, 10):
    x = Fr(k, 19)
    w = x * (1 - x)
    u = 1 - 2 * w
    exact(mu_q(0)(x) == w * w / (1 - 2 * w) and
          second_derivative(mu_q(0), x) == 3 / u ** 2 - 2 / u ** 3 + 1,
          "Burg mobility and its second derivative in closed form", "x=%s" % x)
vals = [second_derivative(mu_q(0), Fr(k, 40)) for k in range(1, 21)]
exact(all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)),
      "Burg mu'' strictly decreasing on (0,1/2] (20 rational nodes)")
kappa = (second_derivative(mu_q(0), Fr(1, 4)) - second_derivative(mu_q(0), Fr(1, 2))) / 4
exact(kappa == Fr(109, 125), "Burg kappa(1/4,1/2) = 109/125")
exact(mu_q(0)(Fr(1, 4)) == Fr(9, 160) and mu_q(0)(Fr(1, 2)) == Fr(1, 8),
      "Burg mobilities a = 9/160, b = 1/8")
adversarial(second_derivative(mu_q(0), Fr(1, 4)) == second_derivative(mu_q(0), Fr(3, 4)),
            "Burg with p1 = 1-p2: kappa = 0 (reflection symmetry)")
v1, v2, v3 = (second_derivative(mu_q(-1), Fr(3, 25)), second_derivative(mu_q(-1), Fr(11, 50)),
              second_derivative(mu_q(-1), Fr(8, 25)))
adversarial(v2 > v1 and v2 > v3,
            "q=-1: mu'' not monotone on (0,1/2), so kappa vanishes for some p1 != p2, 1-p2")

# Numerical small-amplitude equipartition defect.
pp1, pp2 = 0.25, 0.5
aB, bB = float(mu_q(0)(Fr(1, 4))), float(mu_q(0)(Fr(1, 2)))
ests = []
for E in (0.002, 0.001):
    x0 = solve_level(IS, pp1, E)
    s = orbit(mu_burg, pp1, pp2, x0, 0.01)
    Tp = s[7]
    ests.append((s[2] / Tp / aB - s[3] / Tp / bB) / E ** 2)
rich = 2 * ests[1] - ests[0]
numerical(abs(rich - 109 / 125), 2e-3, "Burg Delta(E)/E^2 -> kappa = 109/125 (Richardson %.5f)" % rich)
adversarial(abs(ests[1]) > 0.5, "Burg breaks equipartition: Delta(0.001)/E^2 = %.4f" % ests[1])
x0 = solve_level(IS, 0.25, 0.001)
s = orbit(mu_burg, 0.25, 0.75, x0, 0.01)
numerical(abs(s[2] / s[7] / aB - s[3] / s[7] / aB) / 0.001 ** 2, 2e-3,
          "Burg with p2 = 1-p1: no O(E^2) defect")
for (mu_f, D, nm) in ((mu_euc, D_euc, "Euclidean q=2"), (mu_t3, D_t3, "Tsallis q=3")):
    x0 = solve_level(D, 0.25, 0.01)
    s = orbit(mu_f, 0.25, 0.5, x0, 0.01)
    m1, m2 = mu_f(0.25), mu_f(0.5)
    numerical(abs(s[2] / s[7] / m1 - s[3] / s[7] / m2), 1e-13, "%s exact equipartition" % nm)

# Burg Melnikov sign reversal and the unstable cycle.
ss1, ss2 = -10.0, 5.0
delta = aB * ss1 + bB * ss2
lam = (aB * ss1 - bB * ss2) / 2
exact(Fr(9, 160) * (-10) + Fr(1, 8) * 5 == Fr(1, 16) and
      (Fr(9, 160) * (-10) - Fr(1, 8) * 5) / 2 == Fr(-19, 32),
      "Burg example: aggregate surplus 1/16 > 0, lambda = -19/32")
Ml = {}
for E in (0.02, 0.08, 0.12, 0.16, 0.25):
    x0 = solve_level(IS, pp1, E)
    s = orbit(mu_burg, pp1, pp2, x0, 0.02)
    Ml[E] = (-ss1 * s[2] - ss2 * s[3]) / s[7]
numcheck(Ml[0.02] < 0 and Ml[0.08] < 0 and Ml[0.12] < 0,
      "Burg Melnikov negative for small amplitudes (contraction)",
      "M/T=%.2e,%.2e,%.2e" % (Ml[0.02], Ml[0.08], Ml[0.12]))
adversarial(Ml[0.16] > 0 and Ml[0.25] > 0,
            "Burg Melnikov reverses sign at finite amplitude (M/T=%.2e at E=0.16)" % Ml[0.16])
pert = lambda xi, et: (-ss1 * xi, -ss2 * et)
for E, sign in ((0.12, -1), (0.16, 1)):
    x = solve_level(IS, pp1, E)
    Hs = [E]
    for _ in range(3):
        s = orbit(mu_burg, pp1, pp2, x, 0.02, pert, 1e-3)
        x = s[0]
        Hs.append(IS(pp1, s[0]) + IS(pp2, s[1]))
    mono = all((Hs[i + 1] - Hs[i]) * sign > 0 for i in range(3))
    numcheck(mono, "Burg tau=1000 return map: energy %s from E=%.2f"
          % ("decreases" if sign < 0 else "increases", E),
          "dH=%s" % ",".join("%.2e" % (Hs[i + 1] - Hs[i]) for i in range(3)))
# Shannon control with the same surplus split: no reversal
dsh = 0.0
x0s = {}
for E in (0.02, 0.12, 0.25, 1.0):
    x0 = solve_level(KL, 0.25, E)
    s = orbit(mu_sh, 0.25, 0.5, x0, 0.02)
    a, b = 0.1875, 0.25
    s1s, s2s = (-19 / 32 + 1 / 32) / a, (19 / 32 + 1 / 32) / b
    x0s[E] = (-s1s * s[2] - s2s * s[3]) / s[7]
adversarial(all(v < 0 for v in x0s.values()),
            "Shannon with the same split (surplus 1/16, lambda -19/32): Melnikov negative at all E")

print("SUMMARY EXACT %d ADVERSARIAL %d NUMERICAL %d TOTAL %d" % (
    COUNT["exact"], COUNT["adversarial"], COUNT["numerical"], sum(COUNT.values())))
