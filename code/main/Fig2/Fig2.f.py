"""Critical interaction delay at r_B = 1."""

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np
from scipy.optimize import minimize_scalar

D_A, D, R_B = 0.2, -2.0, 1.0
R_MAY = D_A - D
GAP = R_MAY**2 - R_B**2
EXCESS = R_B**2 - D_A**2
MU_LIMITS = TAU_LIMITS = (0.01, 1000.0)
INK = "#302A28"
GLOBAL_COLOR = "#892B27"
LIMIT_COLOR = "#D17E31"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.7,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.facecolor": "white",
    "svg.fonttype": "path",
}


def reference_slopes():
    """Calculate the maximum and large-mu limit of the critical delay ratio."""
    coefficients = [
        D_A * EXCESS,
        (3 * D_A + D) * R_B**2 - 3 * D_A**2 * R_MAY,
        -3 * D_A * GAP,
        -R_MAY * GAP,
    ]
    z, = [root.real for root in np.roots(coefficients) if abs(root.imag) < 1e-8 and root.real > 0]
    upper_ratio = np.sqrt(-2 * D / (D_A * (1 + z)**2 + D * (z - 1)))
    spectral = np.sqrt(D**2 - 2 * D_A * D)
    k_limit = (R_MAY**2 + R_B * spectral + D_A * np.sqrt(GAP)) / (R_B + spectral)**2
    contact_mu = (1 + z) / (-D)
    return upper_ratio, (1 - k_limit) / k_limit, contact_mu


def self_instability_delay():
    shift = -D - np.sqrt(GAP)
    root = np.sqrt(shift**2 + EXCESS)
    return 1 / (root + shift) if shift >= 0 else (root - shift) / EXCESS


def repair_threshold(mu, onset):
    """Maximize the repair requirement over z = mu² · omega²."""
    if mu <= onset:
        return 0.0
    inverse_mu = 1 / mu
    value = EXCESS - 2 * D * inverse_mu - inverse_mu**2
    root = np.sqrt(max(0.0, value**2 - 4 * inverse_mu**2 * GAP))
    lower_z = 2 * GAP / (value + root)
    upper_z = (value + root) / (2 * inverse_mu**2)

    def negative_squared_ratio(log_z):
        z = np.exp(log_z)
        distance_squared = (
            (D_A - D / (1 + z))**2 + z * (inverse_mu + D / (1 + z))**2
        )
        return -(R_B**2 / distance_squared - 1) / z

    fit = minimize_scalar(
        negative_squared_ratio, bounds=(np.log(lower_z), np.log(upper_z)),
        method="bounded", options={"xatol": 1e-12, "maxiter": 300},
    )
    if not fit.success:
        raise RuntimeError(f"Repair-threshold optimization failed at mu={mu}.")
    return mu * np.sqrt(max(0.0, -fit.fun))


def compute_repair():
    onset = self_instability_delay()
    upper_ratio, limiting_ratio, contact_mu = reference_slopes()
    mu = np.unique(np.r_[
        onset,
        onset + np.geomspace(1e-7, 12 - onset, 290),
        np.geomspace(12, MU_LIMITS[1], 650),
        contact_mu,
    ])
    tau = np.array([repair_threshold(value, onset) for value in mu])
    return mu, tau, upper_ratio, limiting_ratio


def draw():
    mu, tau, upper_ratio, limiting_ratio = compute_repair()
    mu_reference = np.geomspace(*MU_LIMITS, 900)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(322 / 72, 188 / 72))
        ax = fig.add_axes([41 / 322, 36 / 188, 232 / 322, 132 / 188])
        shade_x = np.r_[MU_LIMITS[0], mu]
        shade_y = np.r_[TAU_LIMITS[0], np.maximum(tau, TAU_LIMITS[0])]
        ax.fill_between(shade_x, shade_y, TAU_LIMITS[1], color="#d0e2ef", linewidth=0, zorder=0)
        positive = tau > 0
        ax.plot(mu[positive], tau[positive], color=INK, lw=1.15, zorder=4, label=r"$\tau^*(\mu)$")
        ax.plot(mu_reference, upper_ratio * mu_reference, color=GLOBAL_COLOR, lw=0.87,
                ls=(0, (5, 3)), label=r"$\frac{1-k_s(1)}{k_s(1)}\,\mu$", zorder=3)
        ax.plot(mu_reference, limiting_ratio * mu_reference, color=LIMIT_COLOR, lw=0.87,
                ls=(0, (7, 2, 1.4, 2)), label=r"$\frac{1-k_c(1)}{k_c(1)}\,\mu$", zorder=3)
        ax.set(xscale="log", yscale="log", xlim=MU_LIMITS, ylim=TAU_LIMITS)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, numticks=6))
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=60))
            axis.set_minor_formatter(NullFormatter())
        ax.legend(loc="lower right", bbox_to_anchor=(0.985, 0.025), frameon=False, fontsize=8.0,
                  borderaxespad=0.25, handlelength=2.2, labelspacing=0.48)
        ax.text(0.27, 0.72, "Stable", transform=ax.transAxes, fontsize=8.0, color=INK)
        ax.text(0.83, 0.54, "Unstable", transform=ax.transAxes, fontsize=8.0, color=INK,
                ha="center", va="center")
        ax.set_title(r"Critical interaction delay ($r_B=1$)", pad=4)
        ax.set_xlabel(r"Self-delay $\mu$", labelpad=3.2)
        ax.set_ylabel(r"$\tau^*(\mu)$", labelpad=3.2)
        ax.tick_params(which="major", direction="out", length=2, width=0.44, pad=2.6)
        ax.tick_params(axis="x", which="major", pad=5)
        ax.tick_params(which="minor", direction="out", length=1, width=0.34)
        for spine in ax.spines.values():
            spine.set_linewidth(0.44)

    return fig

fig = draw()
plt.savefig('critical_interaction_delay.svg', format='svg',
            bbox_inches='tight', pad_inches=0.05)
plt.show()
