from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


OUT = Path(__file__).resolve().parent
D_A = 1.0
D = -0.8
MAY_BOUND = D_A - D
MU0 = (np.sqrt(1.0 - D_A / D) - 1.0) / D_A


def critical_frequency(mu):
    if mu <= MU0:
        return 0.0
    first_antiphase = brentq(
        lambda w: mu * w + np.arctan(w / D_A) - np.pi,
        0.0, np.pi / mu,
    )

    def normalized_derivative(w):
        x = mu * w
        return 1.0 + D * mu * (
            np.cos(x) + (1.0 + D_A * mu) * np.sinc(x / np.pi)
        )

    return brentq(normalized_derivative, 0.0, first_antiphase,
                  xtol=1e-13, rtol=1e-13)


def main():
    mu = np.unique(np.r_[np.linspace(0.0, MU0, 160),
                         MU0 + np.geomspace(1e-7, 3.0 - MU0, 700)])
    omega = np.array([critical_frequency(value) for value in mu])
    radius = np.abs(D_A + 1j * omega - D * np.exp(-1j * mu * omega))
    assert np.isclose(MU0, 0.5)
    assert np.allclose(radius[mu <= MU0], MAY_BOUND)
    assert np.all(np.diff(radius[mu > MU0]) < 0)
    assert np.all(omega[mu > MU0] > 0)

    # Independent dense-frequency checks of the one-dimensional minima.
    for value in (0.1, 0.5, 0.501, 0.75, 1.5, 3.0):
        w_star = critical_frequency(value)
        r_star = abs(D_A + 1j * w_star - D * np.exp(-1j * value * w_star))
        w_grid = np.linspace(0.0, 6.0, 160001)
        q_grid = abs(D_A + 1j * w_grid - D * np.exp(-1j * value * w_grid))
        assert r_star <= q_grid.min() + 2e-9

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "mathtext.fontset": "dejavusans",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.55))
    fig.subplots_adjust(left=0.057, right=0.985, bottom=0.18,
                        top=0.87, wspace=0.36)
    blue, teal, red = "#2563a6", "#218273", "#b34c49"
    dark_red = "#9b2c2c"

    for letter, ax in zip("abc", axes):
        ax.text(-0.14, 1.04, f"({letter})", transform=ax.transAxes,
                fontweight="bold", fontsize=12)
        ax.grid(axis="y", color="#dce3eb", linewidth=0.65, alpha=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=3)

    ax = axes[0]
    ax.plot(mu, omega, color=blue, linewidth=2.5)
    ax.axvline(MU0, color="#8b96a6", linestyle="--", linewidth=1)
    ax.scatter([MU0], [0.0], color=blue, s=32, zorder=5, clip_on=False)
    ax.set(xlim=(0, 3), ylim=(-0.025, 1.12 * omega.max()),
           xlabel=r"Self-delay $\mu$", ylabel=r"$\omega^*(\mu)$",
           title="Critical frequency")

    ax = axes[1]
    ax.plot(mu, radius, color=teal, linewidth=2.5)
    ax.axvline(MU0, color="#8b96a6", linestyle="--", linewidth=1)
    ax.axhline(MAY_BOUND, color="#9ba5b2", linestyle=":", linewidth=1)
    ax.set(xlim=(0, 3), ylim=(0.3, 2.02),
           xlabel=r"Self-delay $\mu$", ylabel=r"$R_{\rm self}(\mu)$",
           title="Minimum critical distance")

    ax = axes[2]
    positive = mu > MU0
    ax.plot(radius[positive], mu[positive], color=dark_red, linewidth=2.5)
    ax.plot([MAY_BOUND, 2.05], [0.0, 0.0], color=dark_red, linewidth=2.5,
            solid_capstyle="round", clip_on=False)
    ax.plot([MAY_BOUND, MAY_BOUND], [0.0, MU0], color=red, linestyle="--", linewidth=1.4)
    ax.scatter([MAY_BOUND], [MU0], facecolor="#ffffff", edgecolor=dark_red,
               linewidth=1.8, s=60, zorder=6)
    ax.scatter([MAY_BOUND], [0.0], color=dark_red, s=42, zorder=6, clip_on=False)
    ax.annotate(r"$\mu_0$", xy=(MAY_BOUND, MU0),
                xytext=(7, 7), textcoords="offset points",
                ha="left", va="bottom", color=dark_red, fontsize=10.5)
    ax.set(xlim=(0.35, 2.05), ylim=(-0.07, 3.0),
           xlabel=r"Coupling radius $r_B$", ylabel=r"Critical self-delay $\mu^*$",
           title="Critical self-delay")
    ax.set_xticks([0.5, 1.0, 1.5, MAY_BOUND])
    ax.set_xticklabels(["0.5", "1.0", "1.5", r"$d_A-D$"])
    ax.set_yticks([0, 0.5, 1, 2, 3])

    for extension in ("png", "pdf", "svg"):
        output = OUT / f"dirac_mu0_explanation.{extension}"
        fig.savefig(output, dpi=250, bbox_inches="tight", pad_inches=0.16)
        print(f"Saved: {output}")
    plt.close(fig)
    np.savez(OUT / "dirac_mu0_values.npz", mu=mu, omega=omega, radius=radius)
    print(f"mu0={MU0:.12g}; R(3)={radius[-1]:.12g}; omega(3)={omega[-1]:.12g}")
    print("Dense-frequency checks passed at six delay values.")


if __name__ == "__main__":
    main()
