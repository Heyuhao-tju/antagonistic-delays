"""Rightmost characteristic roots for three delay settings with Gamma kernels of shape 2."""

from pathlib import Path
import os

import matplotlib
if "MPLBACKEND" not in os.environ and os.name == "nt":
    matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Polynomial as P
from threadpoolctl import threadpool_limits

d_A = 0.4
D = -1.8
S = 1000
C = 0.1
r_B = 1.0
sigma = r_B / np.sqrt(S * C)
SEED = 42

OUT = Path(__file__).resolve().parent
STEM = "FigS4.ghi"


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8 * 132 / 303.8,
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


def coupling_eigenvalues():
    """Generate one real interaction matrix for all three panels."""
    rng = np.random.RandomState(SEED)
    mask = rng.rand(S, S) < C
    np.fill_diagonal(mask, False)
    B = np.zeros((S, S))
    B[mask] = rng.normal(0.0, sigma, np.sum(mask))
    with threadpool_limits(limits=1):
        return np.linalg.eigvals(B)


def compute_lambdas(b_eig, mu, tau):
    """Retain one rightmost valid characteristic root for every eigenvalue b."""
    A2 = P([1, mu / 2])**2
    B2 = P([1, tau / 2])**2
    left = P([d_A, 1]) * A2 * B2 - D * B2
    result = np.empty(len(b_eig), dtype=complex)

    for i, b in enumerate(b_eig):
        roots = (left - b * A2).roots()
        # Exclude poles introduced by clearing denominators.
        roots = roots[(np.abs(1 + roots*mu/2) > 1e-8)
                      & (np.abs(1 + roots*tau/2) > 1e-8)]
        if roots.size == 0:
            raise ArithmeticError(f"No valid characteristic root for b = {b}")

        lam = roots[np.argmax(roots.real)]
        self_term = D / (1 + lam*mu/2)**2
        inter_term = b / (1 + lam*tau/2)**2
        residual = lam + d_A - self_term - inter_term
        scale = 1 + abs(lam) + d_A + abs(self_term) + abs(inter_term)
        if not np.isfinite(residual) or abs(residual) > 1e-9 * scale:
            raise ArithmeticError(f"Root check failed for b = {b}")
        result[i] = lam
    return result


def main():
    set_style()
    b_eig = coupling_eigenvalues()
    cases = [
        (0, 0, "No delay: stable", 3.3, np.arange(-3, 4)),
        (10, 0, "Self-delay only: unstable", 1.5, np.linspace(-1.5, 1.5, 7)),
        (10, 15, "With interaction delay: restored", 0.75, np.linspace(-0.6, 0.6, 7)),
    ]
    size = 132.0
    tops = (17.0, 190.647424, 364.355933)
    width, height = 179.0, tops[-1] + size + 27
    scale = size / 303.8
    fig = plt.figure(figsize=(width / 72, height / 72))
    for j, (mu, tau, title, span, ticks) in enumerate(cases):
        roots = compute_lambdas(b_eig, mu, tau)
        print(f"mu = {mu}, tau = {tau}, n = {len(roots)}, "
              f"max Re(lambda) = {roots.real.max():+.9f}")
        ax = fig.add_axes([29 / width, 1 - (tops[j] + size) / height,
                           size / width, size / height])
        ax.scatter(roots.real, roots.imag, s=2 * scale**2, color="#0346a5",
                   edgecolors="none", alpha=0.5)
        ax.axvline(0, color="black", lw=2 * scale)
        ax.fill_between([-span, 0], -span, span, color="lightgrey", alpha=0.3)
        ax.set(xlim=(-span, span), ylim=(-span, span), aspect="equal")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=7.7, length=3.5*scale, width=0.8*scale, pad=3.1)
        ax.grid(alpha=0.3, linewidth=0.8*scale)
        ax.set_title(title, fontsize=9.3, pad=5.8)
        ax.set_ylabel(r"Im($\lambda$)", fontsize=8.7, labelpad=4.0)
        ax.yaxis.set_label_position("right")
        ax.text(0.945, 0.945, rf"$\mu={mu}$" "\n" rf"$\tau={tau}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.7,
                zorder=5, bbox=dict(boxstyle="square,pad=0.27", edgecolor="#625A57",
                                   facecolor="white", linewidth=7.7 / 12))
        if j == 2:
            ax.set_xticks(ticks, ["", "−0.4", "", "0.0", "", "0.4", ""])
            ax.set_xlabel(r"Re($\lambda$)", fontsize=8.7, labelpad=3.2)
    export(fig)


if __name__ == "__main__":
    main()
