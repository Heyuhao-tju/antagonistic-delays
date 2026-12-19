"""Reproduce the four food-web spectra, two CSV tables and the PDF figure."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.linalg import eigvals

ROOT = Path(__file__).resolve().parents[1]
D_OVER_DA = -3.0
BASELINE_FACTOR = 2.0  # (d_A - D) / max Re eig(B)
MU_SCALED = 3.0       # d_A * mu in the second and third rows
ZERO_MODE_TOL = 1e-10
STAGE_NAMES = ("no_delay", "self_delay_only", "both_delays")

INK, GRAY = "#172E42", "#4D5E6C"
RED, BLUE = "#A83124", "#0B5285"


@dataclass(frozen=True)
class FoodWeb:
    name: str
    habitat: str
    jacobian_file: str
    fixed_detritus: tuple[str, ...]
    tau_scaled: float   # d_A * tau in the third row
    volume_factor: float = 1.0


@dataclass(frozen=True)
class WebResult:
    web: FoodWeb
    coupling_values: np.ndarray
    d_a: float
    stages: tuple[np.ndarray, ...]

    def stage_rows(self):
        delays = ((0, 0), (MU_SCALED, 0), (MU_SCALED, self.web.tau_scaled))
        for name, (mu, tau), roots in zip(STAGE_NAMES, delays, self.stages):
            yield name, mu, tau, roots

FOOD_WEBS = (
    FoodWeb("Afon Bidno", "Stream", "J_afon_bidno.csv", ("CPOM", "FPOM"), 13),
    FoodWeb("Bridge Brook Lake", "Lake", "J_bridge_brook_lake.csv",
            ("benthic detritus",), 180, volume_factor=1e6),
    FoodWeb("SEW09", "Forest soil", "J_sew09.csv",
            ("bacteria", "dead.organic.matter", "saphrophytes", "leaf.litter", "mykorrhiza"),
            280),
    FoodWeb("F1P3", "Intertidal rock pool", "J_f1p3.csv", (), 360),
)


def read_jacobian(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header, *rows = csv.reader(stream)
    if not header or any(len(row) != len(header) for row in rows):
        raise ValueError(f"Invalid Jacobian layout: {path.name}")
    taxa = header[1:]
    if not taxa or len(set(taxa)) != len(taxa) or [row[0] for row in rows] != taxa:
        raise ValueError(f"Row and column labels must be unique and in the same order: {path.name}")
    matrix = np.array([row[1:] for row in rows], dtype=float)
    if matrix.shape != (len(taxa), len(taxa)) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected a finite square Jacobian: {path.name}")
    return taxa, matrix


def scaled_spectra(beta_values, tau):
    """All valid roots of z + 1 - q/(1 + mu*z) - beta/(1 + tau*z) = 0.

    z = lambda/d_A, q = D/d_A. Delays in this function are dimensionless.
    """
    mu, q = MU_SCALED, D_OVER_DA
    no_delay, self_only, both = [], [], []
    for beta in beta_values:
        if abs(beta) < ZERO_MODE_TOL:
            beta = 0j
        no_delay.append(beta + q - 1.0)
        self_roots = np.roots([mu, 1.0 + mu * (1.0 - beta), 1.0 - q - beta])
        self_only.extend(self_roots)
        if beta == 0 or tau == 0:
            # No interaction pole when the coupling mode is zero.
            both.extend(self_roots)
        elif mu == tau:
            # A shared denominator contributes at most one pole.
            if abs(q + beta) < ZERO_MODE_TOL:
                both.append(-1.0)
            else:
                both.extend(np.roots([mu, 1.0 + mu, 1.0 - q - beta]))
        else:
            both.extend(np.roots([
                mu * tau,
                mu + tau + mu * tau,
                1.0 + mu + tau - q * tau - beta * mu,
                1.0 - q - beta,
            ]))
    return tuple(np.asarray(values, dtype=complex) for values in (no_delay, self_only, both))


def calculate_spectra(web, input_dir):
    taxa, jacobian = read_jacobian(input_dir / web.jacobian_file)
    if not set(web.fixed_detritus).issubset(taxa):
        raise ValueError(f"Missing fixed resource in {web.name}")
    dynamic = [taxon not in web.fixed_detritus for taxon in taxa]
    coupling = jacobian[np.ix_(dynamic, dynamic)]
    np.fill_diagonal(coupling, 0.0)
    # Lake fluxes are per m³ and the input biomass is per mL. This common
    # factor cancels out of B/d_A.
    coupling /= web.volume_factor
    coupling_values = eigvals(coupling)
    alpha_b = coupling_values.real.max()
    if not np.isfinite(alpha_b) or alpha_b <= 0:
        raise ValueError(f"Expected a positive coupling spectral abscissa in {web.name}")
    d_a = BASELINE_FACTOR * alpha_b / (1.0 - D_OVER_DA)
    # Reuse the same ordering of b for the root groups and the coupling CSV.
    beta = coupling_values / d_a
    stages = scaled_spectra(beta, web.tau_scaled)
    if not all(np.isfinite(roots).all() for roots in stages):
        raise ValueError(f"Nonfinite characteristic root in {web.name}")
    result = WebResult(web, coupling_values, d_a, stages)
    print(f"{web.name}: {len(jacobian)} -> {len(beta)} nodes, "
          f"alpha_B={alpha_b:.10f}, d_A={d_a:.10f}, D={D_OVER_DA * d_a:.10f}")
    for _, mu, tau, roots in result.stage_rows():
        print(f"  ({mu:g}, {tau:g})  {len(roots):3d} roots   "
              f"max Re(lambda/d_A) = {roots.real.max():+.10f}")
    return result


def save_tables(results, directory):
    """Write the data plotted in the figure and aggregate over all modal roots."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "eigenvalues.csv").open("w", encoding="utf-8", newline="") as detail, \
            (directory / "stability_summary.csv").open("w", encoding="utf-8", newline="") as summary:
        points = csv.writer(detail, lineterminator="\n")
        stats = csv.writer(summary, lineterminator="\n")
        points.writerow(("food_web", "spectrum", "scale", "index", "real", "imaginary"))
        stats.writerow(("food_web", "spectrum", "N", "D_over_d_A", "d_A_mu", "d_A_tau",
                        "s", "stability", "n_roots", "n_unstable", "alpha_B", "d_A"))
        for result in results:
            web, b = result.web.name, result.coupling_values
            for i, value in enumerate(b, start=1):
                points.writerow((web, "coupling_B", "original", i, value.real, value.imag))
            for name, mu, tau, roots in result.stage_rows():
                for i, z in enumerate(roots, start=1):
                    points.writerow((web, name, "lambda_over_d_A", i, z.real, z.imag))
                s = roots.real.max()
                status = "Stable" if s < 0 else "Unstable" if s > 0 else "Boundary"
                stats.writerow((web, name, len(b), f"{D_OVER_DA:g}", f"{mu:g}", f"{tau:g}",
                                s, status, len(roots), np.count_nonzero(roots.real > 0),
                                b.real.max(), result.d_a))


def draw_spectrum(ax, roots, *, emphasize_rightmost):
    xmin = min(float(roots.real.min()), 0.0)
    xmax = max(float(roots.real.max()), 0.0)
    width = xmax - xmin
    xmax += 0.090 * width
    ax.set_xlim(xmin - 0.10 * width, xmax)
    half_height = 1.13 * float(abs(roots.imag).max())
    ax.set_ylim(-half_height, half_height)

    ax.axvspan(0.0, xmax, color=RED, alpha=0.080, lw=0)
    ax.axhline(0.0, color="#B9C5CF", linewidth=0.65, zorder=1)
    ax.axvline(0.0, color=GRAY, linewidth=0.95, zorder=2)
    colors = np.where(roots.real > 0.0, RED, BLUE)
    ax.scatter(roots.real, roots.imag, c=colors, s=17, alpha=0.98,
               edgecolors="white", linewidths=0.20, zorder=3)
    if emphasize_rightmost:
        rightmost = abs(roots.real - roots.real.max()) < 1e-10
        ax.scatter(roots[rightmost].real, roots[rightmost].imag, s=44,
                   facecolors="none", edgecolors=colors[rightmost], linewidths=1.05, zorder=4)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    ax.tick_params(labelsize=7.9, length=2.9, pad=2.7)
    ax.spines[["top", "right"]].set_visible(False)


def plot(results, output_dir):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": "#99A8B3",
        "axes.labelcolor": INK, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.05))
    fig.subplots_adjust(left=.143, right=.980, bottom=.137, top=.870,
                        wspace=.35, hspace=.49)

    for col, result in enumerate(results):
        web, size, stages = result.web, len(result.coupling_values), result.stages
        pos = axes[0, col].get_position()
        center = pos.x0 + pos.width / 2
        fig.text(center, .955, web.name, ha="center", va="center",
                 fontsize=12.0, fontweight="semibold")
        fig.text(center, .924, f"{web.habitat}  ·  {size} nodes",
                 ha="center", va="center", fontsize=8.6, color=GRAY)
        for row, roots in enumerate(stages):
            ax = axes[row, col]
            draw_spectrum(ax, roots, emphasize_rightmost=(row != 0))
            if row == 2:
                ax.text(.50, 1.040, rf"$d_A\tau={web.tau_scaled:g}$",
                        transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=9.1, color=INK)

    row_labels = [
        ("No delays", r"$\mu=\tau=0$"),
        ("Self-delay\nonly", rf"$d_A\mu={MU_SCALED:g}$"),
        ("Both delays", rf"$d_A\mu={MU_SCALED:g}$"),
    ]
    for ax, (title, delay) in zip(axes[:, 0], row_labels):
        pos = ax.get_position()
        center = pos.y0 + pos.height / 2
        fig.text(.069, center + .012, title, fontsize=9.1, fontweight="semibold",
                 ha="center", va="bottom", linespacing=1.05)
        fig.text(.069, center - .005, delay, fontsize=7.4, ha="center", va="top", color=GRAY)

    center = (axes[0, 0].get_position().x0 + axes[0, -1].get_position().x1) / 2
    fig.supylabel(r"$\operatorname{Im}(\lambda/d_A)$", x=.015, fontsize=11)
    fig.supxlabel(r"$\operatorname{Re}(\lambda/d_A)$", x=center, y=.075, fontsize=11)
    handles = [
        Line2D([0], [0], color=BLUE, marker="o", ms=4.5, lw=0),
        Line2D([0], [0], color=RED, marker="o", ms=4.5, lw=0),
        Line2D([0], [0], markeredgecolor=INK, markerfacecolor="none", marker="o", ms=5.5, lw=0),
    ]
    fig.legend(handles,
               [r"$\operatorname{Re}\lambda<0$", r"$\operatorname{Re}\lambda>0$",
                "Rightmost roots"],
               loc="lower center", bbox_to_anchor=(center, .014), fontsize=9,
               frameon=False, handletextpad=.4, columnspacing=1.45, ncol=3)
    fig.text(.069, .038, rf"$D={D_OVER_DA:g}d_A$", ha="center", va="center",
             fontsize=9.4, color=GRAY)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "four_food_webs.pdf", facecolor="white",
                metadata={"Title": "Characteristic roots of four food webs",
                          "CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data",
                        help="Folder containing the four full J_*.csv files.")
    parser.add_argument("--output-dir", type=Path, default=ROOT,
                        help="Parent folder for results/ and figures/ (default: project root).")
    args = parser.parse_args()
    results = [calculate_spectra(web, args.input_dir) for web in FOOD_WEBS]
    save_tables(results, args.output_dir / "results")
    plot(results, args.output_dir / "figures")


if __name__ == "__main__":
    main()
