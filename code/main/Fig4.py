import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numpy as np
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

D_A = 0.2

D = -2.0

RHOS = (-0.75, 0.0, 0.75)

PERMUTATIONS = list(itertools.permutations((1, 2, 3)))

COLORS = {
    (1, 2, 3): "#C9DFEE",
    (1, 3, 2): "#D5D0EC",
    (2, 1, 3): "#F3DEAC",
    (2, 3, 1): "#D7CCE6",
    (3, 1, 2): "#BCDAD2",
    (3, 2, 1): "#E8BDB0",
}

FIXED_MU = 5.0
# Entries use (label, tau, mu, ranking).
EXAMPLES = (
    ("A", .2, FIXED_MU, (1, 2, 3)),
    ("B", .8, FIXED_MU, (2, 1, 3)),
    ("C", 1.8, FIXED_MU, (2, 3, 1)),
    ("D", 4., FIXED_MU, (3, 2, 1)),
)

SPECTRAL_COLORS = ("#157F76", "#355F9C", "#AB5039")

LINE_STYLES = ("solid", (0, (5, 3)), (0, (1.2, 2)))

CURVE_COLOR = "#29313A"


def gamma(omega, mu, tau):
    return (1 + 1j * tau * omega) * (
        1j * omega + D_A - D / (1 + 1j * mu * omega)
    )


def objective(omega, rho, mu, tau):
    b = gamma(omega, mu, tau)
    return (b.real / (1 + rho)) ** 2 + (b.imag / (1 - rho)) ** 2


def polynomial_roots(coefficients):
    """Compute companion-matrix roots from coefficients in ascending order."""
    degree = coefficients.shape[-1] - 1
    companion = np.zeros(coefficients.shape[:-1] + (degree, degree))
    companion[..., 0, :] = -coefficients[..., -2::-1] / coefficients[..., -1:]
    index = np.arange(degree - 1)
    companion[..., index + 1, index] = 1.0
    return np.linalg.eigvals(companion)


def critical_coupling(mu, tau, rho):
    """First contact of a scaled ellipse with gamma(omega).

    For mu>0 set z=(mu*omega)^2. The squared ellipse gauge is
    N(z)/(1+z)^2, with N of degree four. Its stationary equation is
    (1+z)N'(z)-2N(z)=0. This is quartic (cubic when tau=0).
    """
    mu, tau = np.broadcast_arrays(np.asarray(mu, float), np.asarray(tau, float))
    shape = mu.shape
    mm, tt = mu.ravel(), tau.ravel()
    mean_strength = D_A - D
    capacity = np.full(mm.shape, mean_strength / (1 + rho))
    frequency = np.zeros(mm.shape)

    # At mu=0 the objective is quadratic in omega^2.
    instant = mm == 0
    if instant.any():
        ti = tt[instant]
        linear = (1 + mean_strength * ti) ** 2 / (1 - rho) ** 2
        linear -= 2 * mean_strength * ti / (1 + rho) ** 2
        quadratic = ti**2 / (1 + rho) ** 2
        w2 = np.maximum(np.divide(-linear, 2 * quadratic,
                                 out=np.zeros_like(ti), where=quadratic > 0), 0)
        wi = np.sqrt(w2)
        capacity[instant] = np.sqrt(objective(wi, rho, 0.0, ti))
        frequency[instant] = wi

    for interaction_present in (False, True):
        selected = (mm > 0) & ((tt > 0) if interaction_present else (tt == 0))
        if not selected.any():
            continue
        m, t = mm[selected], tt[selected]
        h = -D
        real0 = mean_strength
        real1 = D_A - t / m**2 + h * t / m
        real2 = -t / m**2
        imag0 = (1 + D_A * t + h * (t - m)) / m
        imag1 = (1 + D_A * t) / m
        ax, ay = (1 + rho) ** 2, (1 - rho) ** 2
        n0 = np.full(m.shape, real0**2 / ax)
        n1 = 2 * real0 * real1 / ax + imag0**2 / ay
        n2 = (real1**2 + 2 * real0 * real2) / ax + 2 * imag0 * imag1 / ay
        n3 = 2 * real1 * real2 / ax + imag1**2 / ay
        n4 = real2**2 / ax
        coefficients = [n1 - 2 * n0, 2 * n2 - n1, 3 * n3, n3 + 4 * n4]
        if interaction_present:
            coefficients.append(2 * n4)
        roots = polynomial_roots(np.stack(coefficients, axis=-1))
        admissible = (roots.real > 0) & (
            abs(roots.imag) <= 1e-7 * np.maximum(1.0, abs(roots.real))
        )
        frequencies = np.sqrt(np.maximum(roots.real, 0)) / m[:, None]
        # Evaluate gamma directly to avoid polynomial cancellation.
        values = objective(frequencies, rho, m[:, None], t[:, None])
        values[~admissible] = np.inf
        values = np.column_stack((np.full(m.size, real0**2 / ax), values))
        frequencies = np.column_stack((np.zeros(m.size), frequencies))
        best = np.argmin(values, axis=1)
        capacity[selected] = np.sqrt(values[np.arange(m.size), best])
        frequency[selected] = frequencies[np.arange(m.size), best]
    return capacity.reshape(shape), frequency.reshape(shape)


def direct_frequency_check(mu, tau, rho):
    """Independent log/linear frequency mesh and local scalar minimization."""
    zero_capacity = (D_A - D) / (1 + rho)
    # Beyond this bound the norm of gamma exceeds the zero-frequency gauge.
    bound = D_A + abs(D) + (1 + abs(rho)) * zero_capacity + 1
    ws = np.unique(np.r_[0, np.geomspace(1e-8, bound, 3000),
                         np.linspace(0, bound, 1500)])
    values = objective(ws, rho, mu, tau)
    minima = np.where((values[1:-1] < values[:-2]) &
                      (values[1:-1] < values[2:]))[0] + 1
    candidates = [float(values[0])]
    for j in minima:
        result = minimize_scalar(lambda w: objective(w, rho, mu, tau),
                                 bounds=(ws[j-1], ws[j+1]), method="bounded",
                                 options={"xatol": 1e-13})
        candidates.append(float(result.fun))
    return np.sqrt(min(candidates))


def ordering_grid(tau_axis, mu_axis):
    """Sort the three thresholds and return order codes and a near-tie mask."""
    tau = tau_axis[None, :]
    mu = mu_axis[:, None]
    with threadpool_limits(limits=4):
        capacity = np.stack(
            [critical_coupling(mu, tau, rho)[0] for rho in RHOS], axis=-1
        )
    assert np.all(np.isfinite(capacity)) and np.all(capacity > 0)
    ordering = np.argsort(-capacity, axis=-1) + 1
    codes = np.empty(capacity.shape[:2], dtype=np.int8)
    for code, order in enumerate(PERMUTATIONS):
        codes[np.all(ordering == order, axis=-1)] = code
    gaps = np.diff(np.sort(capacity, axis=-1), axis=-1).min(axis=-1)
    ties = gaps < 1e-8 * np.maximum(1., capacity.max(axis=-1))
    return codes, ties


def draw_order_colors(ax, tau, mu):
    """Draw the threshold orderings as discrete color regions."""
    codes, ties = ordering_grid(tau, mu)
    cmap = ListedColormap([COLORS[order] for order in PERMUTATIONS])
    cmap.set_bad("white")
    ax.pcolormesh(
        tau, mu, np.ma.array(codes, mask=ties), shading="nearest",
        cmap=cmap, norm=BoundaryNorm(np.arange(-.5, 6.5), 6), rasterized=True,
    )
    return codes, ties


def draw_log_map(ax):
    """Draw the log-log overview in panel (a)."""
    axis = np.geomspace(.01, 1000, 1001)
    codes, ties = draw_order_colors(ax, axis, axis)
    ax.set(xscale="log", yscale="log", xlim=(.01, 1000), ylim=(.01, 1000),
           xlabel=r"Interaction delay $\tau$", ylabel=r"Self-delay $\mu$")
    ticks = [.01, .1, 1, 10, 100, 1000]
    for plot_axis in (ax.xaxis, ax.yaxis):
        plot_axis.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        plot_axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        plot_axis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="white", alpha=.55, linewidth=.8)
    ax.tick_params(which="major", direction="out", length=4, pad=5)
    ax.tick_params(which="minor", direction="out", length=2.5)
    ax.set_title("(a) Ordering of critical couplings", loc="left", fontsize=13, pad=11)

    for label, t, m, order in EXAMPLES:
        row, col = abs(axis - m).argmin(), abs(axis - t).argmin()
        assert not ties[row, col] and PERMUTATIONS[codes[row, col]] == order
        ax.scatter(t, m, s=16, color="#202B34", edgecolors="white", linewidths=.65, zorder=6)
        ax.annotate(label, (t, m), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom",
                    color="#202B34", fontsize=10, fontweight="semibold", zorder=7,
                    bbox={"boxstyle": "round,pad=.14", "facecolor": "white",
                          "edgecolor": "none", "alpha": .82})


def draw_fixed_delay_section(ax, overview):
    """Evaluate the coupling thresholds at fixed self-delay."""
    lower, upper = overview.get_xlim()
    example_delays = [t for _, t, _, _ in EXAMPLES]
    tau = np.unique(np.r_[np.geomspace(lower, upper, 1201), example_delays])
    overview.axhline(FIXED_MU, color=CURVE_COLOR, ls="--", lw=1.3, zorder=3)
    overview.annotate(rf"$\mu={FIXED_MU:g}$", (.018, FIXED_MU),
                      xytext=(3, 5), textcoords="offset points",
                      fontsize=9, color=CURVE_COLOR, zorder=6,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": .83,
                            "boxstyle": "round,pad=.17"})

    capacities = np.column_stack([critical_coupling(FIXED_MU, tau, rho)[0] for rho in RHOS])
    for i, (color, line_style) in enumerate(zip(SPECTRAL_COLORS, LINE_STYLES)):
        ax.plot(tau, capacities[:, i], color=color, ls=line_style, lw=1.65)
    for j in (0, len(tau) // 2, len(tau) - 1):
        checked = [direct_frequency_check(FIXED_MU, tau[j], rho) for rho in RHOS]
        np.testing.assert_allclose(checked, capacities[j], rtol=1e-7)

    ax.set(xscale="log", yscale="log", xlim=(lower, upper), ylim=(.19, 10),
           xlabel=r"Interaction delay $\tau$", ylabel=r"Critical coupling $r_{B,c}$")
    x_ticks = overview.get_xticks()
    y_ticks = [.2, .5, 1, 2, 5, 10]
    ax.set_xticks(x_ticks, labels=[f"{t:g}" for t in x_ticks])
    ax.set_yticks(y_ticks, labels=[f"{r:g}" for r in y_ticks])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", labelsize=10, length=3.5)
    ax.tick_params(which="minor", length=2)
    ax.set_title(rf"(b) Fixed self-delay $\mu={FIXED_MU:g}$",
                 loc="left", fontsize=13, pad=11)
    ax.grid(which="major", color="#E3E7EB", linewidth=.65)
    ax.set_axisbelow(True)

    for point_label, t, _, order in EXAMPLES:
        j = np.searchsorted(tau, t)
        assert tau[j] == t and tuple(np.argsort(-capacities[j]) + 1) == order
        ax.axvline(t, ymax=.88, color="#79858F", alpha=.55, lw=.7,
                   ls=(0, (2, 3)), zorder=1)
        for i, color in enumerate(SPECTRAL_COLORS):
            ax.scatter(t, capacities[j, i], s=13, facecolors="white",
                       edgecolors=color, linewidths=.9, zorder=4)
        ax.text(t, .94, point_label, transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=9, fontweight="semibold",
                bbox={"facecolor": COLORS[order], "edgecolor": "none",
                      "boxstyle": "round,pad=.2"})


def first_contacts(mu, tau):
    values = np.array([critical_coupling(mu, tau, rho) for rho in RHOS])
    capacity, frequency = values.T
    touch = gamma(frequency, mu, tau)
    for rho, r, w, b in zip(RHOS, capacity, frequency, touch):
        np.testing.assert_allclose(r, direct_frequency_check(mu, tau, rho), rtol=1e-7)
        np.testing.assert_allclose(objective(w, rho, mu, tau), r**2, rtol=1e-11)
        # Check neutrality by substituting the contact into the characteristic equation.
        residual = 1j*w + D_A - D/(1 + 1j*mu*w) - b/(1 + 1j*tau*w)
        assert abs(residual) < 1e-12
    return capacity, frequency, touch


def draw_contact_panel(ax, panel_letter, example, capacity, frequency, touch):
    label, tau, mu, order = example
    extent = 1.14 * max(r * (1 + abs(rho)) for r, rho in zip(capacity, RHOS))
    # For larger frequencies, |gamma| >= omega - (d_A + |D|),
    # so the curve cannot re-enter this displayed square.
    max_frequency = np.sqrt(2) * extent + D_A + abs(D) + 1
    positive = np.unique(np.r_[np.linspace(0, max_frequency, 5000), frequency])
    omega = np.r_[-positive[:0:-1], positive]
    curve = gamma(omega, mu, tau)
    ax.plot(curve.real, curve.imag, color=CURVE_COLOR, linewidth=1.15, zorder=2)

    theta = np.linspace(0, 2*np.pi, 1400)
    for i, (r, rho, color, style) in enumerate(zip(capacity, RHOS, SPECTRAL_COLORS, LINE_STYLES)):
        ax.plot(r*(1 + rho)*np.cos(theta), r*(1 - rho)*np.sin(theta),
                color=color, ls=style, lw=1.55, zorder=3)
        # Nested open markers retain both colors when two contacts coincide.
        contacts = [touch[i]] if frequency[i] == 0 else [touch[i], touch[i].conjugate()]
        ax.scatter([b.real for b in contacts], [b.imag for b in contacts],
                   s=(32, 42, 15)[i], facecolors="none", edgecolors=color,
                   linewidths=1.25, zorder=5+i)

    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    ax.tick_params(labelsize=9, length=3)
    ax.grid(color="#E3E7EB", linewidth=.55)
    ax.set_axisbelow(True)
    ax.set_title(f"({panel_letter}) {label}   {''.join(map(str, order))}",
                 loc="left", fontsize=12, pad=9,
                 bbox={"facecolor": COLORS[order], "edgecolor": "none", "pad": 3})
    ax.set_title(rf"$(\tau,\mu)=({tau:g},{mu:g})$", loc="right", fontsize=10, pad=9)
    ax.set_ylabel(r"$\operatorname{Im} b$", labelpad=4)
    values = ",\ ".join(f"{r:.3f}" for r in capacity)
    ax.set_xlabel(r"$\operatorname{Re} b$" + "\n" + rf"$(R_1,R_2,R_3)=({values})$",
                  fontsize=9.5, labelpad=3)


def main(output_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.7, 7.4), facecolor="white")

    overview = fig.add_axes((.065, .585, .413, .335))
    section = fig.add_axes((.542, .585, .413, .335))
    draw_log_map(overview)
    draw_fixed_delay_section(section, overview)

    for index, example in enumerate(EXAMPLES):
        label, tau, mu, order = example
        capacity, frequency, touch = first_contacts(mu, tau)
        assert tuple(np.argsort(-capacity) + 1) == order
        left = (.069, .302, .535, .768)[index]
        ax = fig.add_axes((left, .135, .177, .328))
        draw_contact_panel(ax, chr(ord("c") + index), example, capacity, frequency, touch)
        print(f"{label}  (tau, mu)=({tau:g}, {mu:g})  R={np.round(capacity, 6)}")

    ranking_handles = [
        Patch(facecolor=COLORS[order], edgecolor="#888888", lw=.4,
              label="".join(map(str, order)))
        for _, _, _, order in EXAMPLES
    ]
    fig.legend(handles=ranking_handles, loc="lower center", bbox_to_anchor=(.245, .012),
               frameon=False, ncol=4, columnspacing=1.45, handlelength=1.4, fontsize=10)

    spectral_handles = [
        Line2D([0], [0], color=CURVE_COLOR, lw=1.2, label=r"Critical curve $\gamma$")
    ]
    spectral_handles += [
        Line2D([0], [0], color=color, ls=style, lw=1.6, label=rf"{i+1}   $\rho={rho:g}$")
        for i, (rho, color, style) in enumerate(zip(RHOS, SPECTRAL_COLORS, LINE_STYLES))
    ]
    fig.legend(handles=spectral_handles, loc="lower center", bbox_to_anchor=(.69, .012),
               ncol=4, frameon=False, fontsize=9.5, handlelength=1.7, columnspacing=1.05)

    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = output_dir / f"elliptic_ordering_antagonism_sections.{extension}"
        fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=.14, facecolor="white")
        print(f"Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().output_dir)
