"""Critical interaction delay and delay ratios at r_B=1 for Gamma kernels of shape 2."""

from pathlib import Path
import os

import matplotlib
if "MPLBACKEND" not in os.environ and os.name == "nt":
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter
from scipy.optimize import brentq, minimize_scalar

d_A = 0.4
D = -1.8
R0 = d_A - D
r_B = 1.0

OUT = Path(__file__).resolve().parent
STEM = "FigS4.f"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.44,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })


def export(fig):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{STEM}.{ext}", format=ext, dpi=300)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def nonnegative_points(coeff):
    """Return zero and all positive real roots, with coefficients in ascending order."""
    coeff = np.trim_zeros(np.asarray(coeff, dtype=float), "b")
    if len(coeff) < 2:
        return np.array([0.0])
    roots = np.roots(coeff[::-1] / np.max(np.abs(coeff)))
    real = np.abs(roots.imag) <= 1e-8 * np.maximum(1.0, np.abs(roots.real))
    return np.r_[0.0, roots.real[real & (roots.real > 0)]]


def L_gamma(omega, delay):
    return (1 + 1j * omega * delay / 2.0) ** (-2)


def radius(u, v):
    """Minimize |i*omega + d_A - D*L_mu| / |L_tau| over all frequencies."""
    # z = (omega*mu/2)^2, u = 2/mu, v = (tau/mu)^2.
    # For the infinite-delay limit take u=0 at fixed v.
    # The squared distance is (1+v*z)^2 * N(z)/(1+z)^2.
    p = -D
    n0 = (d_A + p)**2
    n1 = 2*d_A**2 + u**2 - 2*d_A*p - 4*p*u
    n2 = d_A**2 + 2*u**2
    n3 = u**2

    # Stationary equation (1+v*z)(1+z)N'(z) + 2(v-1)N(z) = 0.
    z = nonnegative_points([
        n1 + 2*(v-1)*n0,
        2*n2 + (3*v-1)*n1,
        3*n3 + 4*v*n2 + v*n1,
        (1+5*v)*n3 + 2*v*n2,
        3*v*n3,
    ])
    x = np.sqrt(z)
    distance = (1 + v*z) * np.abs(1j*u*x + d_A - D*L_gamma(x, 2.0))
    result = float(np.min(distance))
    if u == 0 and v == 0:
        result = min(result, d_A)
    return result


def R(mu, tau):
    if mu == 0:
        return R0
    return radius(2.0 / mu, (tau / mu)**2)


def critical_ratios(level):
    """Return (1-ks)/ks, (1-kc)/kc, and mu at the upper-bound contact."""
    p = -D

    def solve(at_infinity):
        # For fixed z, solve (1+v*z)*F(z) = level for v.
        def negative_v(z):
            real = d_A + p*(1-z)/(1+z)**2
            imag = 2*p*np.sqrt(z)/(1+z)**2 if at_infinity else 0.0
            return (1.0 - level / np.hypot(real, imag)) / z

        end = 3 + p/d_A if at_infinity else 3.0
        opt = minimize_scalar(negative_v, bounds=(0.0, end),
                              method="bounded", options={"xatol": 1e-13})
        if not opt.success or opt.fun >= 0:
            raise ValueError("The horizontal section must meet both phase boundaries.")
        return np.sqrt(-opt.fun), opt.x

    qs, contact_z = solve(False)
    qc, _ = solve(True)
    return qs, qc, (1 + contact_z)**2 / p


def repair_curve():
    upper, limiting, contact_mu = critical_ratios(r_B)
    onset = brentq(lambda m: R(m, 0) - r_B, 0.01, contact_mu, xtol=1e-14)
    # Resolve the steep rise near the onset as well as the tangency.
    mu = np.unique(np.r_[onset, onset + np.geomspace(1e-8, 1, 230),
                         np.geomspace(onset + 1, 1000, 850), contact_mu])
    tau = np.zeros_like(mu)
    for i, m in enumerate(mu[1:], start=1):
        q = brentq(lambda q: radius(2/m, q*q) - r_B, 0, upper + 1e-8, xtol=1e-13)
        tau[i] = q * m
    return mu, tau, upper, limiting


def main():
    set_style()
    mu, tau, upper, limiting = repair_curve()
    print(f"mu_star = {mu[0]:.9f}")
    print(f"Maximum ratio = {upper:.9f}, limiting ratio = {limiting:.9f}")

    ink = "#302a28"
    limits = (0.01, 1000.0)
    fig = plt.figure(figsize=(281 / 72, 180 / 72))
    ax = fig.add_axes([41 / 281, 28 / 180, 232 / 281, 132 / 180])
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=6))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=60))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", direction="out", length=2, width=0.44,
                   pad=2.6, labelsize=7.7, colors=ink)
    ax.tick_params(axis="x", which="major", pad=5)
    ax.tick_params(which="minor", length=1, width=0.34, colors=ink)
    for spine in ax.spines.values():
        spine.set_color(ink)

    # Before the onset, self-delay alone has not destabilized the system.
    x = np.r_[limits[0], mu]
    y = np.r_[limits[0], np.maximum(tau, limits[0])]
    ax.fill_between(x, y, limits[1], color="#d0e2ef", linewidth=0)
    ax.plot(mu[1:], tau[1:], color=ink, lw=1.15, zorder=4, label=r"$\tau^*(\mu)$")
    ref = np.geomspace(*limits, 900)
    ax.plot(ref, upper * ref, color="#892B27", lw=0.87, ls=(0, (5, 3)),
            label=r"$\frac{1-k_s(1)}{k_s(1)}\,\mu$")
    ax.plot(ref, limiting * ref, color="#D17E31", lw=0.87, ls=(0, (7, 2, 1.4, 2)),
            label=r"$\frac{1-k_c(1)}{k_c(1)}\,\mu$")

    ax.text(0.27, 0.72, "Stable", transform=ax.transAxes, fontsize=8, color=ink)
    ax.text(0.83, 0.54, "Unstable", transform=ax.transAxes, ha="center",
            fontsize=8, color=ink)
    ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.025), frameon=False,
              fontsize=8, borderaxespad=0.25, handlelength=2.2,
              labelspacing=0.48, labelcolor=ink)
    ax.set_title(r"Critical interaction delay ($r_B=1$)", fontsize=9.3, pad=5.8,
                 color=ink)
    ax.set_xlabel(r"Self-delay $\mu$", color=ink, fontsize=8.7, labelpad=3.2)
    ax.set_ylabel(r"$\tau^*(\mu)$", color=ink, fontsize=8.7, labelpad=3.4)
    export(fig)


if __name__ == "__main__":
    main()
