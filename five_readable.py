import cv2 as C, numpy as N, cmath as M

U = lambda z: z / _(z)
d = lambda a, b: (a * b.conjugate()).real
D = lambda a, b, c: _(c - a - (b - a) * X(0, I(1, ((c - a) / (b - a)).real)))
P = 34 + 34j, 34 + 966j, 1966 + 34j, 1966 + 966j, 1000 - 12j, 1000 + 1012j
G = N.arange(-30, 31, 2)
G = G + 1j * G[:, None]
S = lambda v, l: I(v * v + 0.001648 * l, (v * v + 101e-6 * l) / 0.521) ** 0.5
E = (1, 25), (-1, -1975), (1j, 25), (-1j, -975)
L = lambda a, b, Y, k=51.4: all(D(a, b, x) > k for x in Y)
O = [x + 1j * y for x in (27, 1000, 1973) for y in (27, 973)]
Z = (
    lambda p, u: (47 * _(u.imag) if p.real == 1000 else 31.4 * (_(u.real) + _(u.imag)))
    - 23
)
_ = abs
I = min
X = max
Q = lambda v: v[0]
T = lambda r, Y: [
    (
        p,
        S(f + 13e-6 * l, l),
        0.4 * _(o) + 0.65 * _(f - 0.21) + 0.23 * (f < 0.15) + 0.37 - h / 30 + 28e-5 * l,
    )
    for t in P
    for u in [U(t - r)]
    if (h := Z(t, u)) > 1
    for o in (0, -0.5, 0.5, -0.78, 0.78)
    if L(r, p := t + 1j * u * h * o / 0.6, Y)
    for l in [_(p - r)]
    for f in (0.21, 0.155, 0.27, 0.36, 0.45, 0.12, 0.55)
]
H = lambda a, b, t, v, Y: [
    (
        g,
        U(g - a) * s,
        c,
        sum(
            R(b - 50 * u, z, u, l, I(l, 2.5 * (h - l)), Y) * f
            for h, f in [(s, 0.56), (s * 0.955, 0.22), (s * 1.045, 0.22)]
            for l in [X(1e-6, h * h - 0.001644 * w, 0.54 * h * h - 101e-6 * w) ** 0.5]
        ),
    )
    for u in [U(t - b)]
    for z in [U(b - 50 * u - a)]
    if (c := d(z, u)) > 0.19
    for i in [v / (0.89 + 0.042 * c) / c]
    for g in [b - 50 * u * M.exp(-1j * (u / z).imag * (0.022 * i - 0.0256 + 0.008 * c))]
    if (s := S(i, w := _(g - a))) < 2.13 and L(a, g, Y)
]


def F(I, x, y):
    i = (I[y, x, 2] <= 140) * (1 + (I[y, x, 1] >= 120))
    a, b, h = [
        (178, 52, 0.776 - 1.066j),
        (168, 37, 0.798 - 0.995j),
        (183, 42, 0.789 - 1.014j),
    ][i]
    t = (I[y - 15 : y + 16, x - 15 : x + 16, 0] * 1.0 - a).clip(0, b)
    return i, x, y, complex(2 * x + 2j * y + h + (t * G).sum() / t.sum())


def R(g, a, b, v, s, Y, N=9, m=12):
    c = d(a, b)
    x, z = (
        (v * (a - (0.956 * c - 0.026 * (1 - c * c) * v) * b), s * (a - 0.063 * c * b))
        if v
        else (a, b)
    )
    q = x - (e := (x - z) / 3.5)
    t = I(1, 0.11 / (1e-9 + _(e)))
    w = (
        (609 * t * (2 * x - e * t) * _(e) if (r := _(e) > 0.001) else 9920 * q * _(q))
        + 1e-8
        + 1e-8j
    )
    T = lambda n, k: (k * (d(w, n) > 0) + 25 - d(g, n)) / d(w, n)
    i = T(1, 1950)
    j = T(1j, 950)
    f, p = I(
        [(i, 1), (j, 1j), (1, 0)]
        + [
            (u.real - _((50 / _(w)) ** 2 - u.imag**2) ** 0.5, y)
            for y in Y
            if D(g, g + w, y) < 50 and (u := (y - g) / w).real > 0
        ],
        key=Q,
    )
    f = X(f, 1e-7)
    G = g + w * f
    m += _(G - g) / 53
    A = lambda Z, h: X(
        [I(1.15, (h + m - D(g, G + 1e-8, p)) / m * 0.67) for p in Z] + [0]
    )
    n = p * (_(p) <= 1)
    q *= 1 if r else (1 - f) ** 0.5
    e *= 1 - f * t
    x = q + e
    z = q - 2.5 * e
    B = lambda *a: R(*a, [k for k in Y if k != p], N - 1, m + 9)
    return X(
        A(O, 57),
        0.25 * A(Y, 48),
        0.18
        + 0.72
        * X(
            B(G, U(x), h := U(p - G), _(x), z / U(x)),
            B(p, 0.924 * d(x, h) * h, 0, 0, 0),
        )
        if _(p) > 1 and N * x
        else R(
            G,
            x - 0.03 * x * _(n) - 1.76 * d(x, n) * n,
            z - 0.08 * d(z, n) * n,
            0,
            0,
            Y,
            N - 1,
            m + 15 * _(n),
        )
        if N * x
        else 0,
    )


B = lambda R, Y: [
    (
        C,
        (q * I(i * q + 0.001644 * a, (i * q + 101e-6 * a) / 0.54)) ** 0.5,
        T,
        0.34 * (k < 1) + _(e - 0.2) + 0.0007 * _(z) + 38e-5 * (_(C - R) + _(T - C)),
    )
    for N, H in E
    for T in P
    if (b := d(T, N) - H) > 120
    for a in [d(R, N) - H]
    for e in (0.19, 0.25, 0.16, 0.31)
    if (z := d(T - R, 1j * N), s := z / (a + 3 * b), i := 0.5)
    and [
        (
            q := _(s + 1j),
            k := I(1, (6.25 + 0.010275 * a / q / i) ** 0.5 - 2.5),
            n := 0.565 - 0.25 * k,
            r := (0.695 + 0.28 * k) / n,
            h := _(s * r + 1j),
            j := 0.104 * _(0.8 + 0.92 * k + 1j * (0.97 - k) * s),
            i := (1008e-7 * b + e * e / h) / (n * n * h + 0.168 * j * (0.8 + n)),
            s := z / (a + r * b - 1667 * j * (0.8 * r - 0.97) * i),
        )
        for g in range(16)
    ]
    if _(
        d(C := R + a * N * (1j * s * (1.108 - 0.088 * (k == 1)) - 1), 1j * N) % 1000
        - 500
    )
    < 399
    and L(R, C, Y, 54)
    and L(C, T, Y, 54)
]
K = lambda w, r, Y: [
    (
        2.4
        / (
            1
            + H
            * (1.5 + _(t) * y * (0.014 + 0.012 * F * F + 0.05 * (1 - k) * F**3))
            / (85 * c * r0)
        )
        - 2.12
        - 0.18 * _(s - 1.6)
        - 0.2 * X(0, v - 0.8)
        - 1.6
        * R(g, a, u, v, v if F == 1 else (A - B / 0.286 + 2.5 * B * F) * N / a, Y),
        s * U(b - w),
    )
    for p in P
    if L(r, p, Y, 52)
    for H, u in [(_(p - r), U(p - r))]
    if (r0 := Z(p, u)) > 1
    for g in [r - 50 * u]
    for N, h in E
    if (y := d(g, N) - h) > 0
    for x, z in [(d(w, N) - h, d(g - w, 1j * N))]
    for s in (0.94, 1.07, 1.2, 1.34, 1.45, 1.55, 1.64, 1.72, 1.81, 1.9, 2, 2.09)
    if (
        t := z / (l := x + 1.4 * y),
        [
            (
                q := _(1j + t),
                V := X(1e-4, s * s - 0.001648 * x * q, 0.55 * s * s - 101e-6 * x * q)
                ** 0.5,
                n := V / q,
                k := I(0.99, 2.524 * s / V - 2.5),
                f := 0.034 / X(0.35, _(k + 1j * t)),
                A := n * (0.792 - 0.016 * k + 0.027 * k * k + 1j * t * (1 - f)),
                B := 0.286 * (A + n * (k - 0.005) * (1 - 2.5 * f - 1j * t)),
                T := 1214 * _(B),
                m := (y + 2.3 * n) / T,
                F := I(1, 2 * m / (A.real + X(0, A.real**2 - 2 * m * B.real) ** 0.5)),
                W := A - B * F,
                J := (A + W) * F * T / 2,
                G := (T * m - J.real) * W / W.real,
                v := X(0, _(W) ** 2 - 101e-6 * _(G)) ** 0.5,
                a := N * U(W),
                c := d(a, u),
                e := x * t
                + (J + G).imag
                - z
                - d(u, 1j * N * W) * (1.1 * v - 1.3 + 0.4 * c) * c / W.real,
                l := (o - e) / Q if i and Q else l,
                o := e,
                Q := e / X(60, l),
                t := t - Q,
            )
            for i in range(7)
        ],
        b := w + N * x * (1j * t - 1),
        C := b + N * (J / 2 + B * F * F * T / 8),
    )
    and _(e) < 0.5
    and c > 0.25
    and v * v * c * c > 221e-6 * H + 0.031
    and _(d(b, 1j * N) % 1000 - 500) < 402
    and D(w, b, r) > 52
    and L(w, b, Y, 54)
    and L(b, C, Y, 54)
    and L(C, g, Y, 54)
]


def play(I):
    w, r, *Y = [
        z[-1]
        for z in sorted(
            F(I, x, y)
            for x, y in C.connectedComponentsWithStats(I[:, :, 0] // 151)[3][1:]
            .round()
            .astype(int)
        )
    ]
    V = (
        [
            (2 * c - 0.33 * _(m) - k - 2.55 * j, m)
            for p, v, k in T(r, Y)
            for g, m, c, j in H(w, r, p, v, Y)
        ]
        + [
            (
                c
                - 0.27 * _(m)
                - k
                - 38e-5 * _(g - w)
                - 1.25 * j
                - 1.5
                * (
                    D(p, t, g + (U(m) / c - 0.912 * U(p - r)) * (_(p - r) + _(g - p)))
                    < 105
                )
                - 0.65 * X(0, _(m) - 1.75),
                m,
            )
            for p, v, t, k in B(r, Y)
            for g, m, c, j in H(w, r, p, v, Y)
            if c > 0.32
        ]
        + [
            (
                c
                + h
                - 0.37 * _(n)
                - 0.97
                - _(g - z) * _(p - r) / (22e4 * c * h)
                - 1.6 * (i + j)
                - k * 0.3,
                n,
            )
            for z in Y
            for y in [[l for l in Y if l != z]]
            for p, v, k in T(r, y) + [(J, V, 3.85 + h) for J, V, t, h in B(r, y)]
            for g, m, c, j in H(z, r, p, v, y)
            for f, n, h, i in H(w, z, g, _(m), y + [r])
        ]
        + K(w, r, Y)
    )
    return [w, r, *Y], X(V, key=Q, default=(0, 0j))[1]
