"""Analytic one-dimensional illustration for the poster (not an experiment).

Decision z in [0, 1], written in standard form as z + s = 1 with z, s >= 0.
A predicted cost q_hat multiplies z; the true expected cost is Q_BAR.
Both regularizers act on (z, s), as R_{mu,rho} does in the paper:

  quadratic   z_rho(q) = clip(1/2 - q / (2 rho), 0, 1)
              F_rho(z) = Q_BAR z + (rho / 2) (z^2 + (1 - z)^2)
  log barrier z_mu(q)  = 2 mu / (q + 2 mu + sqrt(q^2 + 4 mu^2))
              F_mu(z)  = Q_BAR z - mu (log z + log(1 - z))

The regret of a prediction is evaluated with the matching regularized
objective, L(q) = F(z(q)) - min_z F(z), as in Theorem 2 of the paper.
Writes regret_curves.dat (next to this script) for pgfplots and prints
sanity checks. Standard library only: python3 make_regret_curves.py
"""

import math
from pathlib import Path

Q_BAR = 0.5   # true expected cost
RHO = 1.5     # quadratic coefficient
MU = 0.25     # log-barrier coefficient
Q_MIN, Q_MAX, N = -3.0, 3.0, 601


def z_quadratic(q):
    return min(1.0, max(0.0, 0.5 - q / (2.0 * RHO)))


def f_quadratic(z):
    return Q_BAR * z + 0.5 * RHO * (z * z + (1.0 - z) ** 2)


def z_barrier(q):
    return 2.0 * MU / (q + 2.0 * MU + math.sqrt(q * q + 4.0 * MU * MU))


def f_barrier(z):
    return Q_BAR * z - MU * (math.log(z) + math.log(1.0 - z))


def main():
    qs = [Q_MIN + i * (Q_MAX - Q_MIN) / (N - 1) for i in range(N)]
    quad_ref = f_quadratic(z_quadratic(Q_BAR))
    bar_ref = f_barrier(z_barrier(Q_BAR))
    reg_quad = [f_quadratic(z_quadratic(q)) - quad_ref for q in qs]
    reg_bar = [f_barrier(z_barrier(q)) - bar_ref for q in qs]

    # The barrier decision map solves the stationarity equation of
    # min_z q z - mu (log z + log(1 - z)).
    for q in qs:
        z = z_barrier(q)
        assert 0.0 < z < 1.0
        assert abs(q - MU / z + MU / (1.0 - z)) < 1e-9, "wrong barrier map"
    # The reference decisions minimize the matching objectives.
    for z in (i / 2000 for i in range(1, 2000)):
        assert f_quadratic(z) >= quad_ref - 1e-12
        assert f_barrier(z) >= bar_ref - 1e-12
    assert min(reg_quad) >= -1e-12 and min(reg_bar) >= -1e-12

    # Barrier regret: exactly one change of slope sign (at Q_BAR).
    slopes = [reg_bar[i + 1] - reg_bar[i] for i in range(N - 1)]
    signs = [1 if s > 0 else -1 for s in slopes]
    changes = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    assert changes == 1, "barrier regret should have a single stationary point"
    # Quadratic regret: zero slope and positive regret where |q| >= rho.
    quad_slopes = [reg_quad[i + 1] - reg_quad[i] for i in range(N - 1)]
    for i, q in enumerate(qs[:-1]):
        if q <= -RHO - 1e-9 or q >= RHO:
            assert abs(quad_slopes[i]) < 1e-12 and reg_quad[i] > 0.1

    i_min = min(range(N), key=lambda i: reg_bar[i])
    print(f"argmin of barrier regret: q = {qs[i_min]:.3f} (Q_BAR = {Q_BAR})")
    print(f"quadratic plateau regrets: left {reg_quad[0]:.4f}, right {reg_quad[-1]:.4f}")
    print(f"barrier regret at the ends: left {reg_bar[0]:.4f}, right {reg_bar[-1]:.4f}")
    print(f"z*: quadratic {z_quadratic(Q_BAR):.4f}, barrier {z_barrier(Q_BAR):.4f}")

    out = Path(__file__).with_name("regret_curves.dat")
    with out.open("w") as fh:
        fh.write("q quadratic barrier\n")
        for row in zip(qs, reg_quad, reg_bar):
            fh.write("{:.4f} {:.6f} {:.6f}\n".format(*row))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
