"""Phase diagram at varying coupling strength for Gamma kernels of shape 2."""

from pathlib import Path
import os

import matplotlib
if "MPLBACKEND" not in os.environ and os.name == "nt":
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import minimize_scalar

d_A = 0.4
D = -1.8
R0 = d_A - D
r_B = 1.0

COLORS = ["#d0e2ef", "#eed1b6", "#e3d4d0", "#cba2a0"]

OUT = Path(__file__).resolve().parent
STEM = "FigS4.e"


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
    cax = fig.add_axes([278.590361 / 322, 28 / 180, 7.041 / 322, 132 / 180])
    bar = fig.colorbar(sm, cax=cax, ticks=np.arange(len(colors)))
    bar.ax.set_yticklabels(labels, fontsize=7.8, va="center_baseline")
    bar.ax.tick_params(which="major", length=1.9, width=0.43, pad=2.0)
    bar.ax.tick_params(which="minor", length=1.1, width=0.32)
    bar.outline.set_linewidth(0.43)


def main():
    set_style()
    # The two onsets occur at the level R0. The horizontal section uses r_B.
    qs0, qc0, _ = critical_ratios(R0)
    qs, qc, _ = critical_ratios(r_B)
    k_s, k_c = 1 / (1 + qs0), 1 / (1 + qc0)
    ks_r, kc_r = 1 / (1 + qs), 1 / (1 + qc)
    print(f"k_s = {k_s:.9f}, k_c = {k_c:.9f}")
    print(f"k_s({r_B:g}) = {ks_r:.9f}, k_c({r_B:g}) = {kc_r:.9f}")

    k_vals = np.unique(np.r_[np.linspace(0, 1, 1601), k_s, k_c, ks_r, kc_r])
    star, limit, _ = np.array([phase_limits(k) for k in k_vals]).T
    if np.any(star > limit + 1e-9):
        raise ArithmeticError("R_star exceeds R_infinity.")

    fig, ax = make_axes()
    ax.set(xlim=(0, 1), ylim=(0.01, 2.5))
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_yticks(np.arange(0.5, 2.51, 0.5))
    ax.set_xlabel("k", fontsize=8.7, labelpad=3.2)
    ax.set_ylabel(r"$r_B$", fontsize=8.7, labelpad=3.7)
    ax.set_title("Phase diagram", fontsize=9.3, pad=5.9)

    edges = (0.01, star, limit, R0, 2.5)
    for lo, hi, color in zip(edges, edges[1:], COLORS):
        ax.fill_between(k_vals, lo, hi, facecolor=color, linewidth=0)

    color_s, color_c = "#892B27", "#D17E31"
    for onset, values, color, dash in (
        (k_s, star, color_s, (5, 3)),
        (k_c, limit, color_c, (7, 2, 1.4, 2)),
    ):
        active = k_vals >= onset
        ax.plot(k_vals[active], values[active], color=color, lw=0.75,
                ls=(0, dash), zorder=3)

    ax.axhline(r_B, color="black", ls="--", lw=0.5)
    ax.text(0.045, r_B + 0.10, rf"$r_B={r_B:g}$", fontsize=8)
    for x, y, label, color, offset, ha, va in (
        (k_s, R0, r"$k_s$", color_s, (0, 2.5), "center", "bottom"),
        (k_c, R0, r"$k_c$", color_c, (2.5, 2.5), "left", "bottom"),
        (ks_r, r_B, r"$k_s(r_B)$", color_s, (-3.5, -4), "right", "top"),
        (kc_r, r_B, r"$k_c(r_B)$", color_c, (3.5, 4), "left", "bottom"),
    ):
        ax.scatter(x, y, s=6, facecolor="white", edgecolor=color,
                   linewidth=0.6, zorder=5)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=8, zorder=6)

    add_colorbar(fig, COLORS, ["S", "R", "U1", "U2"])
    export(fig)


if __name__ == "__main__":
    main()
