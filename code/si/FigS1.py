from pathlib import Path
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import minimize_scalar

D_A = 0.2
D = -2.0
R_B = 1.0
OUTPUT_STEM = "repair_threshold_phase_diagram_ratio"

GLOBAL_COLOR = "#892b27"
LIMIT_COLOR = "#d17e31"
CURVE_COLOR = "#302a28"
PHASE_COLORS = {
    "S": "#d0e2ef",
    "R": "#eed1b6",
    "U1": "#e3d4d0",
    "U2": "#cba2a0",
}


def original_critical_fractions():
    may = D_A - D
    spectral = D * D - 2 * D_A * D
    if -D <= 2 * D_A:
        ratio = np.sqrt(-2 * D / may)
    else:
        ratio = (2 * D_A - D) / (2 * np.sqrt(D_A * may))
    return 1 / (1 + ratio), may / (may + np.sqrt(spectral))


def global_threshold(k):
    """Evaluate R_*(k) at z=0 and all positive stationary points."""
    if k <= 0:
        return D_A - D
    if k >= 1:
        return D_A
    ratio_squared = ((1 - k) / k) ** 2
    roots = np.roots(
        [D_A, 2 * D_A + D, D_A - D + 2 * D / ratio_squared]
    )
    candidates = [0.0]
    candidates.extend(
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-9 and root.real > 0
    )
    values = [
        (1 + ratio_squared * z) * (D_A - D / (1 + z)) ** 2
        for z in candidates
    ]
    return float(np.sqrt(min(values)))


def limiting_threshold(k):
    """Evaluate the analytical large-total-delay threshold R_infinity(k)."""
    k = np.asarray(k, dtype=float)
    _, original_kc = original_critical_fractions()
    result = np.full_like(k, D_A - D)
    active = k > original_kc
    result[active] = (
        D_A * np.sqrt(2 * k[active] - 1)
        + (1 - k[active]) * np.sqrt(D * D - 2 * D_A * D)
    ) / k[active]
    return result


def selected_intersections():
    """Compute k_s(r_B), k_c(r_B), and the finite contact analytically."""
    may = D_A - D
    coefficients = [
        D_A * (R_B**2 - D_A**2),
        (3 * D_A + D) * R_B**2 - 3 * D_A**2 * may,
        3 * D_A * (R_B**2 - may**2),
        may * (R_B**2 - may**2),
    ]
    roots = np.roots(coefficients)
    positive_roots = [
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-8 and root.real > 0
    ]
    if len(positive_roots) != 1:
        raise RuntimeError("The contact cubic must have one positive root.")
    z = positive_roots[0]
    upper_ratio = np.sqrt(
        -2 * D / (D_A * (1 + z) ** 2 + D * (z - 1))
    )
    ks = 1 / (1 + upper_ratio)
    kc = (
        may**2
        + R_B * np.sqrt(D * D - 2 * D_A * D)
        + D_A * np.sqrt(may**2 - R_B**2)
    ) / (R_B + np.sqrt(D * D - 2 * D_A * D)) ** 2
    limiting_ratio = (1 - kc) / kc
    contact_mu = (1 + z) / (-D)
    contact_tau = upper_ratio * contact_mu
    return {
        "k_s_rB": float(ks),
        "k_c_rB": float(kc),
        "upper_ratio": float(upper_ratio),
        "limiting_ratio": float(limiting_ratio),
        "contact_z": float(z),
        "contact_mu": float(contact_mu),
        "contact_tau": float(contact_tau),
    }


def self_instability_delay():
    gap = (D_A - D) ** 2 - R_B**2
    excess = R_B**2 - D_A**2
    shift = -D - np.sqrt(gap)
    if shift >= 0:
        return 1 / (np.sqrt(shift**2 + excess) + shift)
    return (np.sqrt(shift**2 + excess) - shift) / excess


def repair_threshold(mu):
    """Maximize the exact repair requirement over z=mu^2*omega^2."""
    onset = self_instability_delay()
    if mu <= onset:
        return 0.0, np.nan

    inverse_mu = 1 / mu
    gap = (D_A - D) ** 2 - R_B**2
    excess = R_B**2 - D_A**2
    value = excess - 2 * D * inverse_mu - inverse_mu**2
    discriminant = value**2 - 4 * inverse_mu**2 * gap
    root = np.sqrt(max(0.0, discriminant))
    lower_z = 2 * gap / (value + root)
    upper_z = (value + root) / (2 * inverse_mu**2)

    def negative_squared_ratio(log_z):
        z = np.exp(log_z)
        distance_squared = (
            (D_A - D / (1 + z)) ** 2
            + z * (inverse_mu + D / (1 + z)) ** 2
        )
        return -(R_B**2 / distance_squared - 1) / z

    result = minimize_scalar(
        negative_squared_ratio,
        bounds=(np.log(lower_z), np.log(upper_z)),
        method="bounded",
        options={"xatol": 1e-12, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"Repair-threshold optimization failed at mu={mu}.")
    tau = mu * np.sqrt(max(0.0, -result.fun))
    omega = np.sqrt(np.exp(result.x)) / mu
    return float(tau), float(omega)


def independently_minimized_radius(mu, tau):
    """Independently minimize the squared distance over z using all positive stationary points."""
    inverse_mu = 1 / mu
    numerator_a = Polynomial(
        [
            (D_A - D) ** 2,
            D_A**2 + 2 * D * inverse_mu + inverse_mu**2,
            inverse_mu**2,
        ]
    )
    numerator_f = numerator_a * Polynomial([1, (tau / mu) ** 2])
    denominator = Polynomial([1, 1])
    stationary = numerator_f.deriv() * denominator - numerator_f
    roots = stationary.roots()
    candidates = [0.0]
    candidates.extend(
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-8 * max(1.0, abs(root.real)) and root.real > 0
    )
    values = [numerator_f(z) / (1 + z) for z in candidates]
    return float(np.sqrt(min(values)))


def verify_results(selected, mu, tau):
    errors = []
    for value in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 1000.0):
        threshold, _ = repair_threshold(value)
        radius = independently_minimized_radius(value, threshold)
        errors.append(abs(radius - R_B))
        if threshold > 0:
            below = independently_minimized_radius(value, 0.995 * threshold)
            above = independently_minimized_radius(value, 1.005 * threshold)
            if not below < R_B < above:
                raise AssertionError("The original stability test did not cross r_B.")
    if max(errors) > 2e-8:
        raise AssertionError("The independently minimized radius missed r_B.")
    if abs(global_threshold(selected["k_s_rB"]) - R_B) > 1e-9:
        raise AssertionError("Incorrect intersection with R_*(k).")
    if abs(float(limiting_threshold(selected["k_c_rB"])) - R_B) > 1e-9:
        raise AssertionError("Incorrect intersection with R_infinity(k).")
    contact_tau, _ = repair_threshold(selected["contact_mu"])
    if abs(contact_tau - selected["contact_tau"]) > 1e-8:
        raise AssertionError("The finite tangent point was not recovered.")
    if np.min(np.diff(tau)) < -1e-8:
        raise AssertionError("The critical repair delay was not monotone.")
    if np.max(tau - selected["upper_ratio"] * mu) > 1e-8:
        raise AssertionError("The critical delay exceeded its exact upper line.")
    return {"maximum_independent_radius_error": float(max(errors))}


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)


def make_figure(output_dir, mu_max=1000.0, dpi=300):
    if not D_A < R_B < D_A - D:
        raise ValueError("Require d_A < r_B < d_A-D and D < 0.")
    onset = self_instability_delay()
    if mu_max <= max(12.0, onset):
        raise ValueError("Use --mu-max larger than both 12 and the self-delay onset.")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = selected_intersections()
    original_ks, original_kc = original_critical_fractions()
    may = D_A - D

    k = np.unique(
        np.r_[
            np.linspace(0, 1, 2201),
            original_ks,
            original_kc,
            selected["k_s_rB"],
            selected["k_c_rB"],
        ]
    )
    r_star = np.array([global_threshold(value) for value in k])
    r_infinity = limiting_threshold(k)
    if np.min(r_infinity - r_star) < -1e-9:
        raise AssertionError("The phase boundaries have the wrong ordering.")

    mu = np.unique(
        np.r_[
            onset,
            onset + np.geomspace(1e-7, 12 - onset, 290),
            np.geomspace(12, mu_max, 650),
            selected["contact_mu"],
        ]
    )
    threshold_results = np.array([repair_threshold(value) for value in mu])
    tau, omega = threshold_results[:, 0], threshold_results[:, 1]
    delay_ratio = tau / mu
    verification = verify_results(selected, mu, tau)
    peak_index = int(np.argmax(delay_ratio))
    if abs(delay_ratio[peak_index] - selected["upper_ratio"]) > 1e-8:
        raise AssertionError("The ratio curve did not attain its analytical maximum.")
    if np.any(np.diff(delay_ratio[:peak_index + 1]) < -1e-8):
        raise AssertionError("The ratio curve decreased before its maximum.")
    if np.any(np.diff(delay_ratio[peak_index:]) > 1e-8):
        raise AssertionError("The ratio curve increased after its maximum.")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 11.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(19.4, 5.1),
        gridspec_kw={"width_ratios": [1, 1.12, 1.05]}
    )
    fig.subplots_adjust(left=0.045, right=0.99, bottom=0.145, top=0.90, wspace=0.32)

    ax = axes[0]
    phase_top = may + 0.34
    ax.fill_between(k, 0, r_star, color=PHASE_COLORS["S"], zorder=0)
    ax.fill_between(k, r_star, r_infinity, color=PHASE_COLORS["R"], zorder=0)
    ax.fill_between(k, r_infinity, may, color=PHASE_COLORS["U1"], zorder=0)
    ax.fill_between(k, may, phase_top, color=PHASE_COLORS["U2"], zorder=0)
    ax.plot(k, r_star, color=GLOBAL_COLOR, lw=2.0, label=r"$R_*(k)$", zorder=3)
    ax.plot(k, r_infinity, color=LIMIT_COLOR, lw=1.85, ls=(0, (6, 2.5)),
            label=r"$R_\infty(k)$", zorder=3)
    ax.axhline(may, color="#65707a", lw=0.9, zorder=2)
    ax.axhline(R_B, color="#000000", ls=(0, (5, 3)), lw=1.3, zorder=2)
    ax.text(0.035, R_B + 0.045, rf"$r_B={R_B:g}$", fontsize=10, va="bottom")
    ax.text(0.025, may + 0.035, r"$d_A-D$", color="#4b5561", fontsize=9.5)

    for key, color in (("k_s_rB", GLOBAL_COLOR), ("k_c_rB", LIMIT_COLOR)):
        value = selected[key]
        ax.vlines(value, 0, R_B, color=color, lw=1.0, ls=(0, (2, 3)), alpha=0.8)
        ax.scatter(value, R_B, s=51, facecolor="white", edgecolor=color, lw=1.7, zorder=5)
    ax.text(
        selected["k_s_rB"] - 0.014,
        R_B - 0.075,
        rf"$k_s(1)={selected['k_s_rB']:.5f}$",
        color=GLOBAL_COLOR,
        ha="right",
        va="top",
        fontsize=9,
    )
    ax.text(
        selected["k_c_rB"] + 0.014,
        R_B + 0.065,
        rf"$k_c(1)={selected['k_c_rB']:.5f}$",
        color=LIMIT_COLOR,
        ha="left",
        va="bottom",
        fontsize=9,
    )
    label_k = 0.55
    label_r = (global_threshold(label_k) + float(limiting_threshold(label_k))) / 2
    for text, x, y in (
        (r"$\mathrm{S}$", 0.22, 1.48),
        (r"$\mathrm{R}$", label_k, label_r),
        (r"$\mathrm{U}_1$", 0.89, 1.63),
        (r"$\mathrm{U}_2$", 0.70, may + 0.17),
    ):
        ax.text(x, y, text, ha="center", va="center", fontsize=14, color="#302a28")
    ax.set(xlim=(0, 1), ylim=(0, phase_top), xlabel=r"$k$", ylabel=r"$r_B$")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.arange(0, 2.6, 0.5))
    ax.set_title("Phase diagram", pad=12)
    ax.legend(loc="lower left", frameon=False, fontsize=9.5, handlelength=2.5)
    style_axes(ax)

    ax = axes[1]
    reference_mu = np.geomspace(0.01, mu_max, 900)
    positive = tau > 0
    # Clip the stable region at the lower limit of the logarithmic axis.
    before_onset = np.geomspace(0.01, onset, 180, endpoint=False)
    shade_mu = np.r_[before_onset, mu]
    shade_lower = np.r_[
        np.full(before_onset.size, 0.01),
        np.maximum(tau, 0.01),
    ]
    ax.fill_between(shade_mu, shade_lower, 1000.0,
                    color="#d0e2ef", linewidth=0, zorder=0)
    ax.plot(mu[positive], tau[positive], color=CURVE_COLOR, lw=2.2, zorder=4)
    ax.plot(
        reference_mu,
        selected["upper_ratio"] * reference_mu,
        color=GLOBAL_COLOR,
        lw=1.65,
        ls=(0, (5, 3)),
        zorder=2,
    )
    ax.plot(
        reference_mu,
        selected["limiting_ratio"] * reference_mu,
        color=LIMIT_COLOR,
        lw=1.65,
        ls=(0, (7, 2, 1.5, 2)),
        zorder=2,
    )
    handles = [
        Line2D([], [], color=CURVE_COLOR, lw=2.2, label=r"$\tau^*(\mu)$"),
        Line2D(
            [], [], color=GLOBAL_COLOR, lw=1.65, ls=(0, (5, 3)),
            label=rf"$\frac{{1-k_s(1)}}{{k_s(1)}}\,\mu={selected['upper_ratio']:.5f}\,\mu$",
        ),
        Line2D(
            [], [], color=LIMIT_COLOR, lw=1.65, ls=(0, (7, 2, 1.5, 2)),
            label=rf"$\frac{{1-k_c(1)}}{{k_c(1)}}\,\mu={selected['limiting_ratio']:.5f}\,\mu$",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=9, labelspacing=1.0)
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(0.01, mu_max),
        ylim=(0.01, 1000.0),
        xlabel=r"$\mu$",
        ylabel=r"$\tau^*(\mu)$",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=6))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=60))
        axis.set_minor_formatter(NullFormatter())
    ax.set_title("Critical interaction delay", pad=12)
    ax.text(0.36, 0.76, "Stable", transform=ax.transAxes,
            ha="center", va="center", fontsize=13, color="#302a28")
    ax.text(0.72, 0.38, "Unstable", transform=ax.transAxes,
            ha="center", va="center", fontsize=13, color="#302a28")
    style_axes(ax)

    ax = axes[2]
    ax.plot(mu, delay_ratio, color=CURVE_COLOR, lw=2.2, zorder=4)
    ax.axhline(selected["upper_ratio"], color=GLOBAL_COLOR,
               lw=1.65, ls=(0, (5, 3)), zorder=2)
    ax.axhline(selected["limiting_ratio"], color=LIMIT_COLOR,
               lw=1.65, ls=(0, (7, 2, 1.5, 2)), zorder=2)
    ax.scatter(selected["contact_mu"], selected["upper_ratio"],
               s=37, facecolor="white", edgecolor=GLOBAL_COLOR,
               linewidth=1.5, zorder=6)
    ax.annotate(
        rf"$\mu\approx {selected['contact_mu']:.2f}$",
        xy=(selected["contact_mu"], selected["upper_ratio"]),
        xytext=(8, 12), textcoords="offset points",
        fontsize=9, ha="left", va="bottom", color=CURVE_COLOR,
    )
    ratio_handles = [
        Line2D([], [], color=CURVE_COLOR, lw=2.2,
               label=r"$\tau^*(\mu)/\mu$"),
        Line2D(
            [], [], color=GLOBAL_COLOR, lw=1.65, ls=(0, (5, 3)),
            label=rf"$\frac{{1-k_s(1)}}{{k_s(1)}}={selected['upper_ratio']:.5f}$",
        ),
        Line2D(
            [], [], color=LIMIT_COLOR, lw=1.65, ls=(0, (7, 2, 1.5, 2)),
            label=rf"$\frac{{1-k_c(1)}}{{k_c(1)}}={selected['limiting_ratio']:.5f}$",
        ),
    ]
    ax.legend(handles=ratio_handles, loc="lower left", frameon=False,
              fontsize=9, labelspacing=1.0, handlelength=2.7)
    ax.set(
        xscale="log", yscale="linear", xlim=(0.01, mu_max),
        ylim=(0, 0.90), xlabel=r"$\mu$", ylabel=r"$\tau^*(\mu)/\mu$",
    )
    ax.set_yticks(np.arange(0, 0.9, 0.2))
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(
        LogLocator(base=10, subs=np.arange(2, 10), numticks=60)
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title("Critical delay ratio", pad=12)
    style_axes(ax)

    for label, ax in zip("abc", axes):
        ax.text(-0.12, 1.035, f"({label})", transform=ax.transAxes,
                fontsize=12.5, fontweight="bold", va="bottom")

    for extension in ("png", "pdf", "svg"):
        path = output_dir / f"{OUTPUT_STEM}.{extension}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
        print(f"Saved: {path}")
    plt.close(fig)

    np.savez(
        output_dir / f"{OUTPUT_STEM}_data.npz",
        k=k, r_star=r_star, r_infinity=r_infinity,
        mu=mu, tau_star=tau, omega_star=omega, delay_ratio=delay_ratio,
    )
    summary = {
        "parameters": {"d_A": D_A, "D": D, "r_B": R_B},
        "original_k_s": float(original_ks),
        "original_k_c": float(original_kc),
        "self_delay_onset": float(onset),
        "middle_panel_axes": {
            "scale": "loglog", "mu_limits": [0.01, mu_max],
            "tau_limits": [0.01, 1000.0],
        },
        "right_panel_axes": {
            "xscale": "log", "yscale": "linear",
            "mu_limits": [0.01, mu_max], "ratio_limits": [0.0, 0.9],
        },
        "ratio_curve": {
            "maximum": float(delay_ratio[peak_index]),
            "maximum_mu": float(mu[peak_index]),
            "last_mu": float(mu[-1]),
            "last_ratio": float(delay_ratio[-1]),
        },
        **selected,
        "verification": verification,
        "note": (
            "The k_c(r_B) ray gives the limiting delay ratio. "
            "It is not the affine asymptote of tau_star; the vertical "
            "offset from that ray tends to a nonzero constant."
        ),
    }
    (output_dir / f"{OUTPUT_STEM}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--mu-max", type=float, default=1000.0)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    make_figure(args.output_dir, args.mu_max, args.dpi)
