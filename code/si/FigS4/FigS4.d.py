"""Four stability regimes at k=0.7 for Gamma kernels of shape 2."""

from pathlib import Path
import os

import matplotlib
if "MPLBACKEND" not in os.environ and os.name == "nt":
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

d_A = 0.4
D = -1.8
R0 = d_A - D
k = 0.7

COLORS = ["#d0e2ef", "#eed1b6", "#e3d4d0", "#cba2a0"]

OUT = Path(__file__).resolve().parent
STEM = "FigS4.d"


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


def phase_limits(k):
    """Return R_*(k), R_infinity(k), and the total delay at the minimum."""
    if k == 0:
        return R0, R0, 0.0
    p = -D
    v = ((1-k) / k)**2
    # At fixed z the imaginary part vanishes at mu=(1+z)^2/p.
    # The real part is positive here because d_A > p/8.
    z = nonnegative_points([
        v*(d_A+p) - 3*p,
        3*v*d_A + p*(1-3*v),
        3*v*d_A,
        v*d_A,
    ])
    envelope = (1 + v*z) * (d_A + p*(1-z)/(1+z)**2)
    i = int(np.argmin(envelope))
    alpha_star = (1+z[i])**2 / (p*k)
    return float(envelope[i]), radius(0.0, v), alpha_star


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
    cax = fig.add_axes([278.590361 / 322, 28 / 180, 6.623301 / 322, 132 / 180])
    bar = fig.colorbar(sm, cax=cax, ticks=np.arange(len(colors)))
    bar.ax.set_yticklabels(labels, fontsize=7.8, va="center_baseline")
    bar.ax.tick_params(which="major", length=1.9, width=0.43, pad=2.0)
    bar.ax.tick_params(which="minor", length=1.1, width=0.32)
    bar.outline.set_linewidth(0.43)


def format_axes(ax):
    ax.set(xscale="log", xlim=(0.1, 10000), ylim=(0, 2.5))
    ax.set_xticks(10.0**np.arange(-1, 5))
    ax.set_yticks(np.arange(0, 2.5 + 0.1, 0.5))
    ax.set_xlabel(r"Total delay $\alpha$", fontsize=8.7, va="top")
    ax.set_ylabel(r"$R(\alpha)$", fontsize=8.7, labelpad=3.7)
    ax.set_title(r"Stability regions for $k=0.7$", fontsize=9.3, pad=5.9)
    ax.grid(which="major", alpha=0.3, linewidth=0.43)


def draw_bands(ax, edges):
    for lo, hi, color in zip(edges, edges[1:], COLORS):
        ax.axhspan(lo, hi, color=color, linewidth=0, zorder=0)


def calc_R(alpha):
    return R(k * alpha, (1-k) * alpha)


def main():
    set_style()
    R_star, R_inf, alpha_star = phase_limits(k)
    alpha_vals = np.unique(np.r_[np.logspace(-1, 4, 2000), alpha_star])
    values = np.array([calc_R(alpha) for alpha in alpha_vals])
    print(f"R_star = {R_star:.9f}, R_inf = {R_inf:.9f}, R0 = {R0:.9f}")

    fig, ax = make_axes()
    format_axes(ax)
    draw_bands(ax, [0, R_star, R_inf, R0, 2.5])
    ax.plot(alpha_vals, values, color="black", lw=1.08)
    ax.axhline(R0, color="black", ls="--", lw=0.54)
    ax.axhline(R_inf, color="grey", ls=":", lw=0.54)
    ax.axhline(R_star, color="black", ls="-.", lw=0.54)

    ax.text(0.042, R0 + 0.10, r"$R_0$", transform=ax.get_yaxis_transform(),
            fontsize=8)
    ax.text(0.975, R_inf + 0.10, r"$R_\infty$", ha="right",
            transform=ax.get_yaxis_transform(), fontsize=8)
    ax.text(alpha_star, R_star - 0.06, r"$R_*$", ha="center", va="top", fontsize=8)

    add_colorbar(fig, COLORS, ["S", "R", "U1", "U2"])
    export(fig)


if __name__ == "__main__":
    main()
