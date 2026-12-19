import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import itertools
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.optimize import brentq

D_A = 1.0
D = -0.8
FIXED_MU = 1.326
RHOS = (-0.75, 0.0, 0.75)
# Entries use (label, tau, mu, ranking).
EXAMPLES = (
    ("A", .02, FIXED_MU, (1, 2, 3)),
    ("B", .4, FIXED_MU, (3, 2, 1)),
    ("C", 2.0, FIXED_MU, (2, 1, 3)),
    ("D", 3.0, FIXED_MU, (2, 3, 1)),
)
PERMUTATIONS = list(itertools.permutations((1, 2, 3)))
COLORS = {
    (1, 2, 3): "#C9DFEE", (1, 3, 2): "#D5D0EC",
    (2, 1, 3): "#F3DEAC", (2, 3, 1): "#D7CCE6",
    (3, 1, 2): "#BCDAD2", (3, 2, 1): "#E8BDB0",
}
SPECTRAL_COLORS = ("#157F76", "#355F9C", "#AB5039")
LINE_STYLES = ("solid", (0, (5, 3)), (0, (1.2, 2)))
CURVE_COLOR = "#29313A"
LOWER, UPPER = 0.0, 20.0
MU_UPPER = 5.0


def gamma(omega, mu, tau):
    return np.exp(1j * tau * omega) * (
        1j * omega + D_A - D * np.exp(-1j * mu * omega)
    )


def objective(omega, rho, mu, tau):
    b = gamma(omega, mu, tau)
    return (b.real / (1 + rho)) ** 2 + (b.imag / (1 - rho)) ** 2


def gauge_and_derivative(omega, mu, tau, rho):
    """Squared ellipse gauge and its derivative with respect to frequency."""
    h = -D
    x = D_A + h * np.cos(mu * omega)
    y = omega - h * np.sin(mu * omega)
    dx = -h * mu * np.sin(mu * omega)
    dy = 1 - h * mu * np.cos(mu * omega)
    cosine, sine = np.cos(tau * omega), np.sin(tau * omega)
    real = x * cosine - y * sine
    imag = x * sine + y * cosine
    dreal = dx * cosine - dy * sine - tau * imag
    dimag = dx * sine + dy * cosine + tau * real
    value = (real / (1 + rho)) ** 2 + (imag / (1 - rho)) ** 2
    derivative = 2 * (
        real * dreal / (1 + rho) ** 2
        + imag * dimag / (1 - rho) ** 2
    )
    return value, derivative


def circle_minimum(mu):
    """Exact stationary equation for the radial minimum, including mu=0."""
    h = -D
    if h > D_A:
        mu_hopf = np.arccos(-D_A / h) / np.sqrt(h*h - D_A*D_A)
        if mu >= mu_hopf:
            raise ValueError("The zero-coupling system is not strictly stable.")
    if mu == 0 or h * mu * (2 + D_A * mu) <= 1:
        return D_A + h, 0.0
    anti_phase = brentq(
        lambda w: mu * w + np.arctan2(w, D_A) - np.pi,
        0, np.pi / mu, xtol=1e-14,
    )

    def stationarity(w):
        return (1 - h * (1 + D_A * mu) * mu * np.sinc(mu*w/np.pi)
                - h * mu * np.cos(mu*w))

    frequency = brentq(stationarity, 0, anti_phase, xtol=1e-14)
    return float(abs(gamma(frequency, mu, 0))), float(frequency)


def minimum_batch(mu, taus, rho, seed, phase_samples=64, return_frequency=False):
    """Refine all local minima found on a phase-resolving frequency mesh.

    The reverse triangle inequality gives a finite search interval.
    Separate dense scalar searches check the numerical frequency resolution.
    """
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    h = -D
    zero_value = ((D_A + h) / (1 + rho)) ** 2
    initial_cap = np.sqrt(
        (h + (1 + abs(rho)) * np.sqrt(zero_value)) ** 2 - D_A**2
    )
    phase_step = np.divide(
        np.pi, 2 * taus, out=np.zeros_like(taus), where=taus > 0,
    )
    trials = seed + phase_step[:, None] * np.arange(-4, 5)
    trials = np.column_stack((
        np.zeros(len(taus)), trials, phase_step, 2 * phase_step,
        np.full(len(taus), np.pi / mu if mu > 0 else 0),
    ))
    trials = np.clip(trials, 0, initial_cap)
    trial_values, _ = gauge_and_derivative(trials, mu, taus[:, None], rho)
    best_index = trial_values.argmin(axis=1)
    best = trial_values[np.arange(len(taus)), best_index]
    best_frequency = trials[np.arange(len(taus)), best_index]
    caps = np.sqrt(np.maximum(
        (h + (1 + abs(rho)) * np.sqrt(best)) ** 2 - D_A**2, 0,
    )) * (1 + 1e-10)
    phase_rate = np.maximum(mu, np.maximum(2 * taus, 2 * abs(taus - mu)))
    intervals = max(
        160, int(np.ceil(np.max(caps * phase_rate) * phase_samples / (2 * np.pi))),
    )
    fraction = np.unique(np.r_[
        0, np.geomspace(1e-10, 1 / intervals, 24),
        np.linspace(0, 1, intervals + 1),
    ])
    omega = caps[:, None] * fraction[None, :]
    values, derivatives = gauge_and_derivative(omega, mu, taus[:, None], rho)
    mesh_index = values.argmin(axis=1)
    mesh_best = values[np.arange(len(taus)), mesh_index]
    improved = mesh_best < best
    best[improved] = mesh_best[improved]
    best_frequency[improved] = omega[np.arange(len(taus)), mesh_index][improved]

    rows, columns = np.nonzero(
        (derivatives[:, :-1] < 0) & (derivatives[:, 1:] >= 0)
    )
    left, right = omega[rows, columns], omega[rows, columns + 1]
    selected_tau = taus[rows]
    for _ in range(42):
        middle = (left + right) / 2
        _, derivative = gauge_and_derivative(middle, mu, selected_tau, rho)
        descending = derivative < 0
        left = np.where(descending, middle, left)
        right = np.where(descending, right, middle)
    roots = (left + right) / 2
    root_values, _ = gauge_and_derivative(roots, mu, selected_tau, rho)
    if return_frequency:
        for row in range(len(taus)):
            selected = np.flatnonzero(rows == row)
            if not len(selected):
                continue
            index = selected[root_values[selected].argmin()]
            if root_values[index] < best[row]:
                best[row] = root_values[index]
                best_frequency[row] = roots[index]
        return np.sqrt(np.maximum(best, 0)), best_frequency
    np.minimum.at(best, rows, root_values)
    return np.sqrt(np.maximum(best, 0))


def critical_coupling(mu, taus, phase_samples=64):
    taus = np.atleast_1d(np.asarray(taus, float))
    radius, seed = circle_minimum(mu)
    result = np.full((len(taus), 3), radius)
    for column in (0, 2):
        for first in range(0, len(taus), 32):
            last = min(first + 32, len(taus))
            result[first:last, column] = minimum_batch(
                mu, taus[first:last], RHOS[column], seed, phase_samples,
            )
    return result


def direct_frequency_check(mu, tau, rho):
    """Independent complex-arithmetic search with dense sampling and Brent roots."""
    h = -D
    zero = (D_A + h) / (1 + rho)
    cap = np.sqrt((h + (1 + abs(rho)) * zero) ** 2 - D_A**2)
    circle, seed = circle_minimum(mu)
    del circle
    ws = np.unique(np.r_[np.linspace(0, cap, 4097), seed])

    def derivative(w):
        q = 1j*w + D_A - D*np.exp(-1j*mu*w)
        dq = 1j + 1j*mu*D*np.exp(-1j*mu*w)
        b = np.exp(1j*tau*w)*q
        db = np.exp(1j*tau*w)*(dq + 1j*tau*q)
        return 2 * (b.real*db.real/(1+rho)**2 + b.imag*db.imag/(1-rho)**2)

    values = objective(ws, rho, mu, tau)
    best = float(values.min())
    deriv = derivative(ws)
    minima = np.flatnonzero((deriv[:-1] < 0) & (deriv[1:] >= 0))
    for index in minima:
        left, right = ws[index], ws[index+1]
        f_left, f_right = float(derivative(left)), float(derivative(right))
        if f_left == 0:
            root = left
        elif f_right == 0:
            root = right
        elif np.signbit(f_left) != np.signbit(f_right):
            root = brentq(derivative, left, right, xtol=1e-14)
        else:
            # Scalar and vector evaluation can round differently at an exact root.
            # Both endpoints are already represented in the dense mesh minimum.
            continue
        best = min(best, float(objective(root, rho, mu, tau)))
    return float(np.sqrt(best))


def compute_row(task):
    index, mu, tau_axis, phase_samples = task
    return index, critical_coupling(mu, tau_axis, phase_samples)


def compute_map(tau_axis, mu_axis, phase_samples, workers):
    radii = np.empty((len(mu_axis), len(tau_axis), 3))
    tasks = [(i, float(mu), tau_axis, phase_samples) for i, mu in enumerate(mu_axis)]
    start = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for done, (index, row) in enumerate(executor.map(compute_row, tasks, chunksize=4), 1):
                radii[index] = row
                if done % max(1, len(mu_axis)//20) == 0 or done == len(mu_axis):
                    print(f"Rows {done}/{len(mu_axis)}; elapsed {time.perf_counter()-start:.1f}s", flush=True)
    else:
        for done, task in enumerate(tasks, 1):
            index, row = compute_row(task)
            radii[index] = row
            if done % max(1, len(mu_axis)//20) == 0 or done == len(mu_axis):
                print(f"Rows {done}/{len(mu_axis)}; elapsed {time.perf_counter()-start:.1f}s", flush=True)
    return radii


def ordering_codes(radii):
    order = np.argsort(-radii, axis=-1) + 1
    code = np.empty(radii.shape[:-1], dtype=np.int8)
    for index, permutation in enumerate(PERMUTATIONS):
        code[np.all(order == permutation, axis=-1)] = index
    gaps = np.diff(np.sort(radii, axis=-1), axis=-1).min(axis=-1)
    ties = gaps < 1e-8 * np.maximum(1., radii.max(axis=-1))
    return code, ties


def draw_map(ax, tau_axis, mu_axis, radii):
    codes, ties = ordering_codes(radii)
    cmap = ListedColormap([COLORS[order] for order in PERMUTATIONS])
    cmap.set_bad("white")
    ax.pcolormesh(tau_axis, mu_axis, np.ma.array(codes, mask=ties),
                  shading="nearest", cmap=cmap,
                  norm=BoundaryNorm(np.arange(-.5, 6.5), 6), rasterized=True)
    ax.set(xlim=(LOWER, UPPER), ylim=(LOWER, MU_UPPER),
           xlabel=r"Interaction delay $\tau$", ylabel=r"Self-delay $\mu$")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.grid(color="white", alpha=.55, linewidth=.8)
    ax.tick_params(direction="out", length=4, pad=5)
    ax.set_title("(a) Ordering of critical couplings", loc="left", fontsize=13, pad=11)
    ax.axhline(FIXED_MU, color=CURVE_COLOR, ls="--", lw=1.3, zorder=3)
    ax.text(19.7, FIXED_MU + .27, rf"$\mu={FIXED_MU:g}$", ha="right", va="bottom",
            fontsize=9, color=CURVE_COLOR, zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .83, "pad": 1.5})
    for label, tau, mu, order in EXAMPLES:
        ax.scatter(tau, mu, s=16, color="#202B34", edgecolors="white",
                   linewidths=.65, zorder=6, clip_on=False)
        offset = (2, 20) if label == "A" else (0, 6)
        ax.annotate(label, (tau, mu), xytext=offset, textcoords="offset points",
                    ha="left" if label == "A" else "center",
                    va="bottom", color="#202B34",
                    fontsize=10, fontweight="semibold", zorder=7,
                    bbox={"boxstyle": "round,pad=.14", "facecolor": "white",
                          "edgecolor": "none", "alpha": .82})
    counts = {"".join(map(str, p)): int(np.count_nonzero((codes == i) & ~ties))
              for i, p in enumerate(PERMUTATIONS)}
    return counts, int(ties.sum())


def draw_section(ax, tau, radii):
    for column, (color, style) in enumerate(zip(SPECTRAL_COLORS, LINE_STYLES)):
        ax.plot(tau, radii[:, column], color=color, ls=style, lw=1.65)
    lower = float(radii.min()) - .04
    upper = float(radii.max()) + .09
    ax.set(xlim=(LOWER, UPPER), ylim=(lower, upper),
           xlabel=r"Interaction delay $\tau$", ylabel=r"Critical coupling $r_{B,c}$")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(labelsize=10, length=3.5)
    ax.set_title(rf"(b) Fixed self-delay $\mu={FIXED_MU:g}$", loc="left", fontsize=13, pad=11)
    ax.grid(color="#E3E7EB", linewidth=.65)
    ax.set_axisbelow(True)
    for label, point_tau, _, order in EXAMPLES:
        j = int(np.searchsorted(tau, point_tau))
        np.testing.assert_equal(tau[j], point_tau)
        assert tuple(np.argsort(-radii[j]) + 1) == order
        ax.axvline(point_tau, ymax=.88, color="#79858F", alpha=.55, lw=.7,
                   ls=(0, (2, 3)), zorder=1)
        for i, color in enumerate(SPECTRAL_COLORS):
            ax.scatter(point_tau, radii[j, i], s=13, facecolors="white",
                       edgecolors=color, linewidths=.9, zorder=4)
        ax.text(point_tau, .82 if label == "A" else .94, label,
                transform=ax.get_xaxis_transform(),
                ha="left" if label == "A" else "center", va="center",
                fontsize=9, fontweight="semibold",
                bbox={"facecolor": COLORS[order], "edgecolor": "none",
                      "boxstyle": "round,pad=.2"})


def first_contacts(mu, tau):
    circle, seed = circle_minimum(mu)
    capacity = np.full(3, circle)
    frequency = np.full(3, seed)
    for index in (0, 2):
        value, freq = minimum_batch(mu, [tau], RHOS[index], seed, 128, True)
        capacity[index], frequency[index] = value[0], freq[0]
    touch = gamma(frequency, mu, tau)
    for rho, radius, w, b in zip(RHOS, capacity, frequency, touch):
        np.testing.assert_allclose(radius, direct_frequency_check(mu, tau, rho), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(objective(w, rho, mu, tau), radius**2, rtol=1e-11)
        residual = 1j*w + D_A - D*np.exp(-1j*mu*w) - b*np.exp(-1j*tau*w)
        if abs(residual) > 1e-12:
            raise RuntimeError("A contact failed the characteristic-equation check.")
    return capacity, frequency, touch


def draw_contact_panel(ax, panel_letter, example, capacity, frequency, touch):
    label, tau, mu, order = example
    extent = 1.14 * max(radius*(1+abs(rho)) for radius, rho in zip(capacity, RHOS))
    # Outside this frequency bound, the critical curve cannot re-enter the square.
    cutoff = np.sqrt(max((-D + np.sqrt(2)*extent)**2 - D_A**2, 0))
    positive = np.unique(np.r_[np.linspace(0, cutoff*(1+1e-8), 5000), frequency])
    omega = np.r_[-positive[:0:-1], positive]
    curve = gamma(omega, mu, tau)
    ax.plot(curve.real, curve.imag, color=CURVE_COLOR, linewidth=1.15, zorder=2)
    theta = np.linspace(0, 2*np.pi, 1400)
    for i, (radius, rho, color, style) in enumerate(zip(capacity, RHOS, SPECTRAL_COLORS, LINE_STYLES)):
        ax.plot(radius*(1+rho)*np.cos(theta), radius*(1-rho)*np.sin(theta),
                color=color, ls=style, lw=1.55, zorder=3)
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
    values = ",\\ ".join(f"{radius:.3f}" for radius in capacity)
    ax.set_xlabel(r"$\operatorname{Re} b$" + "\n" + rf"$(R_1,R_2,R_3)=({values})$",
                  fontsize=9.5, labelpad=3)


def draw_figure(tau_axis, mu_axis, map_radii, section_tau, section_radii, contacts, output_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.7, 7.4), facecolor="white")
    overview = fig.add_axes((.065, .585, .413, .335))
    section = fig.add_axes((.542, .585, .413, .335))
    counts, tie_count = draw_map(overview, tau_axis, mu_axis, map_radii)
    draw_section(section, section_tau, section_radii)
    for index, (example, contact) in enumerate(zip(EXAMPLES, contacts)):
        left = (.069, .302, .535, .768)[index]
        ax = fig.add_axes((left, .135, .177, .328))
        draw_contact_panel(ax, chr(ord("c")+index), example, *contact)
    ranking_handles = [
        Patch(facecolor=COLORS[order], edgecolor="#888888", lw=.4,
              label="".join(map(str, order)))
        for order in PERMUTATIONS if counts["".join(map(str, order))] > 0
    ]
    fig.legend(handles=ranking_handles, loc="lower center", bbox_to_anchor=(.245, .012),
               frameon=False, ncol=len(ranking_handles), columnspacing=1.45,
               handlelength=1.4, fontsize=10)
    spectral_handles = [Line2D([0], [0], color=CURVE_COLOR, lw=1.2,
                               label=r"Critical curve $\gamma$")]
    spectral_handles += [
        Line2D([0], [0], color=color, ls=style, lw=1.6,
               label=rf"{i+1}   $\rho={rho:g}$")
        for i, (rho, color, style) in enumerate(zip(RHOS, SPECTRAL_COLORS, LINE_STYLES))
    ]
    fig.legend(handles=spectral_handles, loc="lower center", bbox_to_anchor=(.69, .012),
               ncol=4, frameon=False, fontsize=9.5, handlelength=1.7, columnspacing=1.05)
    for extension in ("png", "pdf", "svg"):
        path = output_dir / f"dirac_ordering_sixpanel.{extension}"
        fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=.14, facecolor="white")
        print(f"Saved {path}", flush=True)
    plt.close(fig)
    return counts, tie_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--grid-size", type=int, default=801)
    parser.add_argument("--phase-samples", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if args.grid_size < 3 or args.workers < 1:
        parser.error("Use at least three grid points and one worker.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tau_axis = np.unique(np.r_[np.linspace(LOWER, UPPER, args.grid_size),
                               [t for _, t, _, _ in EXAMPLES]])
    mu_axis = np.unique(np.r_[np.linspace(LOWER, MU_UPPER, args.grid_size), FIXED_MU])
    cache = args.output_dir / "ordering_map.npz"
    if args.reuse and cache.exists():
        saved = np.load(cache)
        np.testing.assert_array_equal(saved["tau"], tau_axis)
        np.testing.assert_array_equal(saved["mu"], mu_axis)
        if float(saved["d_A"]) != D_A or float(saved["D"]) != D:
            raise ValueError("Cached parameters do not match this script.")
        if int(saved["phase_samples"]) < args.phase_samples:
            raise ValueError("The cached frequency resolution is too low.")
        map_radii = saved["R"]
    else:
        map_radii = compute_map(tau_axis, mu_axis, args.phase_samples, args.workers)
        np.savez_compressed(cache, tau=tau_axis, mu=mu_axis, R=map_radii,
                            d_A=D_A, D=D, rhos=RHOS, phase_samples=args.phase_samples)

    rng = np.random.default_rng(20261114)
    checks = [(0, 0), (0, len(tau_axis)-1), (len(mu_axis)-1, 0),
              (len(mu_axis)-1, len(tau_axis)-1)]
    checks += list(zip(rng.integers(0, len(mu_axis), 24),
                       rng.integers(0, len(tau_axis), 24)))
    max_check_error = 0.0
    for row, column in checks:
        reference = np.array([direct_frequency_check(mu_axis[row], tau_axis[column], rho)
                              for rho in RHOS])
        max_check_error = max(max_check_error, float(np.max(abs(reference-map_radii[row, column]))))
        np.testing.assert_allclose(map_radii[row, column], reference, rtol=1e-7, atol=1e-9)
    section_tau = np.unique(np.r_[np.linspace(LOWER, UPPER, 4001),
                                  [t for _, t, _, _ in EXAMPLES]])
    section_radii = critical_coupling(FIXED_MU, section_tau, args.phase_samples)
    contacts = [first_contacts(mu, tau) for _, tau, mu, _ in EXAMPLES]
    rows = []
    for example, contact in zip(EXAMPLES, contacts):
        label, tau, mu, order = example
        radius, frequency, touch = contact
        assert tuple(np.argsort(-radius)+1) == order
        rows.append({"label": label, "tau": tau, "mu": mu, "order": order,
                     "R": radius.tolist(), "frequency": frequency.tolist(),
                     "contact_real": touch.real.tolist(), "contact_imag": touch.imag.tolist()})
        print(f"{label}: tau={tau:g}, mu={mu:g}, R={radius}, order={order}", flush=True)
    counts, ties = draw_figure(tau_axis, mu_axis, map_radii, section_tau,
                               section_radii, contacts, args.output_dir)
    circle, frequency = circle_minimum(FIXED_MU)
    summary = {"d_A": D_A, "D": D, "fixed_mu": FIXED_MU, "rhos": RHOS,
               "grid_shape": list(map_radii.shape), "phase_samples": args.phase_samples,
               "map_order_counts": counts, "near_tie_cells": ties,
               "circle_threshold": circle, "circle_frequency": frequency,
               "common_ellipse_limit": circle/1.75,
               "max_independent_check_absolute_error": max_check_error,
               "examples": rows}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "fixed_mu_thresholds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tau", "R1", "R2", "R3"])
        writer.writerows(np.column_stack((section_tau, section_radii)))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
