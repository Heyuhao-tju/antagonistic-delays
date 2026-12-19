"""Compare stability thresholds for Gamma and Dirac delay kernels."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import brentq, minimize_scalar

D_A = 1.0
D = -0.8
MU_FIXED = 10.0
K = 0.5

DELAY_VALUES = np.logspace(-1, 3, 2000)
OMEGA_SCAN = np.r_[0.0, np.logspace(-4, 3, 50000)]
SCALED_OMEGA = np.linspace(0.0, 20.0, 400)
SCAN_CUTOFF = 100.0
OMEGA_MAX = 1e3

# None denotes the Dirac kernel.
SHAPES = (1, 5, 10, 100, None)
LABELS = tuple(rf"$n={shape}$" if shape is not None else "Dirac" for shape in SHAPES)
COLORS = np.array(
    [(144, 201, 231), (19, 103, 131), (0, 47, 73), (193, 18, 33), (120, 0, 1)]
) / 255.0


def numerator_modulus(omega, mu, shape):
    """Return the critical-curve distance for pure self-delay."""
    if shape is None:
        transform = np.exp(-1j * omega * mu)
    else:
        transform = (1 + 1j * omega * mu / shape) ** (-shape)
    return np.abs(1j * omega + D_A - D * transform)


def interaction_factor(omega, tau, shape):
    """Return the reciprocal modulus of the interaction transform."""
    if shape is None:
        return 1.0
    return (1 + (omega * tau / shape) ** 2) ** (shape / 2)


def scaled_minimum(distance, delay):
    """Refine a coarse minimum in scaled frequency."""
    coarse_values = distance(SCALED_OMEGA / delay)
    minimum_index = np.argmin(coarse_values)
    x0 = SCALED_OMEGA[minimum_index]

    def objective(x):
        omega = x / delay
        if not 0 <= omega <= OMEGA_MAX:
            return np.inf
        return float(distance(omega))

    result = minimize_scalar(
        objective,
        bounds=(max(0, x0 - 1), min(50, x0 + 1)),
        method="bounded",
    )
    minimum = result.fun if result.success else coarse_values[minimum_index]
    return min(minimum, objective(0.0))


def self_minimum(mu, shape):
    """Pure self-delay threshold for the kernels in panel (a)."""
    if mu == 0:
        return D_A - D
    if shape == 1:
        q = -2*D*mu - D*(2*D_A - D)*mu**2
        x = np.sqrt(max(0.0, np.sqrt(q) - 1.0))
        return numerator_modulus(x / mu, mu, shape)

    if shape is None:
        # The first positive stationary point gives the Dirac minimum.
        h = -D
        if h*mu*(2 + D_A*mu) <= 1:
            return D_A - D

        def derivative(x):
            return 1 - h*mu*((1 + D_A*mu)*np.sinc(x / np.pi) + np.cos(x))

        x = brentq(derivative, 0.0, np.pi, xtol=1e-13)
        return numerator_modulus(x / mu, mu, shape)

    # For the remaining Gamma kernels the two terms first oppose each
    # other at phase pi. Beyond that point the reverse-triangle bound
    # increases from the attained value since D_A > |D|.
    def phase(x):
        return np.arctan2(x / mu, D_A) + shape*np.arctan(x / shape)

    # At omega >= D_A + 2*|D| the distance already exceeds its value at zero.
    x_end = mu * (D_A - 2*D)
    if phase(x_end) > np.pi:
        x_end = brentq(lambda x: phase(x) - np.pi, 0.0, x_end)
    grid = np.linspace(0.0, x_end, len(SCALED_OMEGA))
    values = numerator_modulus(grid / mu, mu, shape)
    candidates = [values[0], values[-1]]
    minima = np.flatnonzero((values[1:-1] <= values[:-2]) &
                            (values[1:-1] <= values[2:])) + 1
    if values[0] <= values[1]:
        minima = np.r_[1, minima]
    if values[-1] <= values[-2]:
        minima = np.r_[minima, len(grid)-2]
    for j in minima:
        result = minimize_scalar(
            lambda x: numerator_modulus(x / mu, mu, shape),
            bounds=(grid[j-1], grid[j+1]), method="bounded",
            options={"xatol": 1e-12},
        )
        if not result.success:
            raise ArithmeticError(f"Failed to refine mu={mu}, n={shape}")
        candidates.append(result.fun)
    return min(candidates)


def self_curves():
    """Panel (a): vary self-delay with interaction delay absent."""
    return np.array([[self_minimum(mu, shape) for mu in DELAY_VALUES]
                     for shape in SHAPES])


def interaction_curves(match_kernel_shapes):
    """Panels (b) and (c): vary interaction delay at fixed self-delay."""
    curves = []
    dirac_numerator = numerator_modulus(OMEGA_SCAN, MU_FIXED, None)

    for shape in SHAPES:
        if shape is None:
            curves.append(np.full(DELAY_VALUES.shape, np.min(dirac_numerator)))
            continue

        self_shape = shape if match_kernel_shapes else None
        numerator = (
            numerator_modulus(OMEGA_SCAN, MU_FIXED, self_shape)
            if match_kernel_shapes
            else dirac_numerator
        )
        values = []
        for tau in DELAY_VALUES:
            if tau <= SCAN_CUTOFF:
                value = np.min(numerator * interaction_factor(OMEGA_SCAN, tau, shape))
            else:
                def distance(omega):
                    return (
                        numerator_modulus(omega, MU_FIXED, self_shape)
                        * interaction_factor(omega, tau, shape)
                    )

                value = scaled_minimum(distance, tau)
            values.append(value)
        curves.append(values)
    return np.asarray(curves)


def total_delay_curves():
    """Panel (d): vary total delay at a fixed self-delay fraction."""
    curves = []
    for shape in SHAPES:
        values = []
        for alpha in DELAY_VALUES:
            mu = K * alpha
            tau = (1 - K) * alpha

            def distance(omega):
                return numerator_modulus(omega, mu, shape) * interaction_factor(
                    omega, tau, shape
                )

            if alpha <= SCAN_CUTOFF:
                value = np.min(distance(OMEGA_SCAN))
            else:
                value = scaled_minimum(distance, alpha)
            values.append(value)
        curves.append(values)
    return np.asarray(curves)


def plot_panel(ax, letter, curves, xlabel, ylabel):
    """Plot the stability thresholds for each kernel."""
    ax.fill_between(DELAY_VALUES, D_A - D, 2.0, color="dimgrey", alpha=0.6)
    ax.fill_between(DELAY_VALUES, D_A + D, D_A - D, color="lightgrey", alpha=0.6)

    for values, color, label in zip(curves, COLORS, LABELS):
        ax.plot(DELAY_VALUES, values, color=color, linewidth=2, label=label)

    ax.axhline(
        D_A - D,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"May bound ($d_A - D = {D_A - D:.2f}$)",
    )
    ax.axhline(
        D_A + D,
        color="black",
        linestyle=":",
        linewidth=1.2,
        label=f"Lower bound ($d_A + D = {D_A + D:.2f}$)",
    )
    ax.set_xscale("log")
    ax.set_xlabel(xlabel, fontsize=29)
    ax.set_ylabel(ylabel, fontsize=29)
    ax.set_xlim(0.1, 1000)
    ax.set_ylim(0, 2)
    ax.tick_params(axis="both", labelsize=24, pad=5)
    ax.set_yticks(np.arange(0, 2.01, 0.25))
    ax.grid(alpha=0.3, which="major")
    ax.text(
        0.016, 0.95, f"({letter})",
        transform=ax.transAxes,
        ha="left", va="center",
        fontfamily="Arial", fontsize=30,
        bbox=dict(boxstyle="square,pad=0.05", facecolor="white",
                  edgecolor="0.3", linewidth=0.6),
        zorder=5,
    )


def build_figure(plt, curves):
    plot_width = 20.0
    figure_width = plot_width + 1.8
    fig = plt.figure(figsize=(figure_width, 12.0))
    grid = fig.add_gridspec(2, 2)
    xy_labels = (
        (r"Self-delay $\mu$", r"$R_{\mathrm{self}}(\mu)$"),
        (r"Interaction delay $\tau$", r"$R_{\mathrm{inter}}(\tau)$"),
        (r"Interaction delay $\tau$", r"$R_{\mathrm{inter}}(\tau)$"),
        (r"Total delay $\alpha = \mu+\tau$", r"$R(\alpha)$"),
    )
    for index, (letter, values, (xlabel, ylabel)) in enumerate(
        zip("abcd", curves, xy_labels)
    ):
        font = {"font.family": "sans-serif", "font.sans-serif": ["Arial"]} if index == 0 else {}
        with plt.rc_context(font):
            ax = fig.add_subplot(grid[index // 2, index % 2])
            plot_panel(ax, letter, values, xlabel, ylabel)
            if index == 0:
                for label in ax.findobj(match=matplotlib.text.Text):
                    label.set_fontfamily("Arial")
    fig.tight_layout(rect=(0, 0, plot_width / figure_width, 1))

    edges = np.arange(len(SHAPES) + 1)
    color_map = matplotlib.colors.ListedColormap(COLORS)
    norm = matplotlib.colors.BoundaryNorm(edges, color_map.N)
    top_right = fig.axes[1].get_position()
    bottom_right = fig.axes[3].get_position()
    scale_axis = fig.add_axes([
        top_right.x1 + 0.32 / figure_width,
        bottom_right.y0,
        0.32 / figure_width,
        top_right.y1 - bottom_right.y0,
    ])
    scale = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap=color_map),
        cax=scale_axis,
        ticks=edges[:-1] + 0.5,
        drawedges=True,
    )
    scale.set_ticklabels(
        LABELS, rotation=-90, ha="left", va="center", fontfamily="Arial", fontsize=36,
    )
    scale.ax.tick_params(length=0, pad=8)
    scale.dividers.set_linewidth(0.6)
    scale.ax.invert_yaxis()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("Fig4.svg"),
        help="Path for the SVG figure. A PDF is saved alongside it.",
    )
    parser.add_argument("--no-show", action="store_true", help="Save without opening a window.")
    args = parser.parse_args()

    matplotlib.use("Agg" if args.no_show else "TkAgg")
    import matplotlib.pyplot as plt

    curves = (
        self_curves(),
        interaction_curves(match_kernel_shapes=False),
        interaction_curves(match_kernel_shapes=True),
        total_delay_curves(),
    )
    fig = build_figure(plt, curves)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".svg"), format="svg", bbox_inches="tight")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(args.output.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
