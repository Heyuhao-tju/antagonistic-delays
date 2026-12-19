"""Compute the maximum real part of the characteristic roots along each ellipse."""

from pathlib import Path
import csv

import numpy as np

S = 1000
SIGMA = 0.1
C = 0.1
D_A = 0.2
D = -2.0
R_B = SIGMA * np.sqrt(S * C)

RHOS = (-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 0.75)
STAGES = ((0.0, 0.0), (50.0, 0.0), (50.0, 50.0))
N_THETA = 200001
OUT_CSV = Path(__file__).resolve().with_suffix(".csv")


def characteristic_roots(b, mu, tau):
    """Solve lambda + d_A - D/(1+mu*lambda) - b/(1+tau*lambda) = 0."""
    b = np.atleast_1d(np.asarray(b, dtype=complex))
    constant = D_A - D - b

    if mu == 0.0 and tau == 0.0:
        return (-constant)[:, None]

    if mu > 0.0 and tau == 0.0:
        # mu*lambda^2 + [1+mu*(d_A-b)]*lambda + d_A-D-b = 0.
        A = mu
        B = 1.0 + mu * (D_A - b)
    elif mu > 0.0 and tau == mu:
        # Cancel the shared denominator before forming the quadratic.
        A = mu
        B = np.full(b.shape, 1.0 + mu * D_A, dtype=complex)
    else:
        raise ValueError("Supported stages: (0,0), (mu,0), (mu,mu).")

    discriminant = np.sqrt(B * B - 4.0 * A * constant + 0j)
    return np.column_stack((
        (-B + discriminant) / (2.0 * A),
        (-B - discriminant) / (2.0 * A),
    ))


def boundary_max_real(rho, mu, tau):
    """Maximum real part of the rightmost roots along one ellipse."""
    theta = np.linspace(0.0, 2.0 * np.pi, N_THETA)
    b = R_B * (
        (1.0 + rho) * np.cos(theta)
        + 1j * (1.0 - rho) * np.sin(theta)
    )
    roots = characteristic_roots(b, mu, tau)

    self_term = -D / (1.0 + mu * roots)
    interaction_term = b[:, None] / (1.0 + tau * roots)
    residual = roots + D_A + self_term - interaction_term
    scale = (
        1.0 + np.abs(roots) + D_A
        + np.abs(self_term) + np.abs(interaction_term)
    )
    error = float(np.max(np.abs(residual) / scale))
    if not np.isfinite(error) or error > 1e-9:
        raise ArithmeticError(f"Characteristic residual too large: {error}")

    indices = np.argmax(roots.real, axis=1)
    rightmost = roots[np.arange(b.size), indices]
    return float(np.max(rightmost.real))


def main():
    print(f"d_A={D_A:g}, D={D:g}, r_B={R_B:g}")
    print(f"Ellipse-boundary samples: {N_THETA}")
    print("Delay configurations (mu, tau):", STAGES)
    print()
    print("rho        (0,0)        (50,0)       (50,50)")

    rows = []
    for rho in RHOS:
        values = [boundary_max_real(rho, mu, tau) for mu, tau in STAGES]
        rows.append([rho, *values])
        print(f"{rho:+.2f}   " + "   ".join(f"{v:+.6f}" for v in values))

    print()
    print("| rho | (0,0) | (50,0) | (50,50) |")
    print("| --- | --- | --- | --- |")
    for rho, *values in rows:
        print(f"| {rho:+.2f} | " + " | ".join(f"{v:+.3f}" for v in values) + " |")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "rho",
            "max_real_mu0_tau0",
            "max_real_mu50_tau0",
            "max_real_mu50_tau50",
        ])
        writer.writerows(rows)

    print()
    print("Saved:", OUT_CSV)
    print("Negative values: stable; positive values: unstable.")


if __name__ == "__main__":
    main()
