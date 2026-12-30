"""Recovery at fixed self-delay for Gamma kernels of shape 2."""

from pathlib import Path
import os

import matplotlib
if "MPLBACKEND" not in os.environ and os.name == "nt":
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import brentq

d_A = 0.4
D = -1.8
R0 = d_A - D
r_B = 1.0
mu_fixed = 10.0

COLORS = ["#d0e2ef", "#eed1b6", "#cba2a0"]

OUT = Path(__file__).resolve().parent
STEM = "FigS4.b"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.43,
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


def make_axes():
    fig = plt.figure(figsize=(322 / 72, 180 / 72))
    ax = fig.add_axes([41 / 322, 28 / 180, 232 / 322, 132 / 180])
    ax.tick_params(which="major", labelsize=7.7, length=1.9, width=0.43, pad=2.6)
    ax.tick_params(which="minor", length=1.1, width=0.32)
    ax.set_axisbelow("line")
    return fig, ax


def add_colorbar(fig, colors, labels):
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(len(colors)+1) - 0.5, len(colors))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([278.590361 / 322, 28 / 180, 6.632573 / 322, 132 / 180])
    bar = fig.colorbar(sm, cax=cax, ticks=np.arange(len(colors)))
    bar.ax.set_yticklabels(labels, fontsize=7.8, va="center_baseline")
    bar.ax.tick_params(which="major", length=1.9, width=0.43, pad=2.0)
    bar.ax.tick_params(which="minor", length=1.1, width=0.32)
    bar.outline.set_linewidth(0.43)


def format_axes(ax):
    ax.set(xscale="log", xlim=(0.1, 1000), ylim=(0, 3.0))
    ax.set_xticks(10.0**np.arange(-1, 4))
    ax.set_yticks(np.arange(0, 3.0 + 0.1, 0.5))
    ax.set_xlabel(r"Interaction delay $\tau$", fontsize=8.7, va="top")
    ax.set_ylabel(r"$R_{\mathrm{inter}}(\tau)$", fontsize=8.7, labelpad=4.1)
    ax.set_title(r"Stability recovery by interaction delay ($\mu=10$)", fontsize=9.3, pad=5.9)
    ax.grid(which="major", alpha=0.3, linewidth=0.43)


def draw_bands(ax, edges):
    for lo, hi, color in zip(edges, edges[1:], COLORS):
        ax.axhspan(lo, hi, color=color, linewidth=0, zorder=0)


def R_inter(tau):
    return R(mu_fixed, tau)


def main():
    set_style()
    delays = np.logspace(-1, 3, 1000)
    values = np.array([R_inter(x) for x in delays])
    tau_star = brentq(lambda x: R_inter(x) - r_B, delays[0], delays[-1])
    print(f"tau_star = {tau_star:.9f}")
    R_self = R(mu_fixed, 0.0)

    fig, ax = make_axes()
    format_axes(ax)
    draw_bands(ax, [0, R_self, R0, 3.0])
    ax.plot(delays, values, color="black", lw=1.08)
    ax.axhline(R0, color="black", ls="--", lw=0.54)
    ax.axhline(R_self, color="black", ls=":", lw=0.54)

    ax.axhline(r_B, color="black", ls="--", lw=0.5)
    ax.text(0.045, r_B + 0.10, rf"$r_B={r_B:g}$",
            transform=ax.get_yaxis_transform(), fontsize=8)
    ax.vlines(tau_star, 0, r_B, color="#892B27", linestyle="--", lw=0.65)
    ax.scatter(tau_star, r_B, s=8, facecolors="white", edgecolors="#892B27",
               linewidths=0.75, zorder=5)
    ax.annotate(rf"$\tau^*({mu_fixed:g})\approx {tau_star:.3f}$", (tau_star, 0.55*r_B),
                xytext=(4, 0), textcoords="offset points", ha="left",
                va="center", fontsize=8)
    add_colorbar(fig, COLORS, ["S", "R", "U2"])
    export(fig)


if __name__ == "__main__":
    main()
