import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from pathlib import Path
from math import cos, exp, hypot, pi, sin
from scipy.optimize import brentq
from scipy.special import lambertw

SHOW_INSET = True

d_A = 1.0
D = -0.8
r_B = 1.0

alpha_min, alpha_max = 0.1, 100
num_alpha = 1000
k_vals = np.arange(0, 1.01, 0.1)
tol = 1e-12


def minimum_distance(real, mu):
    """Minimize |lambda + d_A - D exp(-mu*lambda)| at fixed Re(lambda).

    Only real parts at or to the right of the uncoupled spectrum are
    needed. In that region 1 + mu*(real + d_A) >= 0. With y = mu*omega,
    the normalized derivative is increasing on [0, pi]. Later oscillations
    cannot beat the first minimum (reverse triangle inequality).
    """
    a = real + d_A
    h = -D * exp(-mu * real)
    if mu == 0 or h * mu * (2 + a * mu) <= 1:
        return abs(a + h)

    def derivative(y):
        sinc = sin(y) / y if y != 0 else 1.0
        return 1 - h * mu * ((1 + a * mu) * sinc + cos(y))

    y = brentq(derivative, 0.0, pi, xtol=1e-14)
    return hypot(a + h * cos(y), y / mu - h * sin(y))


def rightmost_real(mu, tau):
    """Rightmost contact over the continuous coupling circle |b| = r_B."""
    # The rightmost uncoupled root bounds the contact from the left.
    if mu == 0:
        lower = D - d_A
    else:
        arg = D * mu * exp(d_A * mu)
        w = -1.0 if abs(arg + 1 / np.e) < 1e-14 else lambertw(arg).real
        lower = w / mu - d_A

    # For fixed real part x, the interaction phase is absorbed by arg(b).
    # To the right of the uncoupled roots the minimum modulus increases,
    # while r_B exp(-tau*x) is nonincreasing. Their crossing is unique.
    def gap(x):
        return minimum_distance(x, mu) - r_B * exp(-tau * x)

    upper = max(0.0, r_B + abs(D) - d_A) + 1.0
    left, right = (0.0, upper) if gap(0.0) < 0 else (lower, 0.0)
    result = brentq(gap, left, right, xtol=tol)
    if not np.isfinite(result) or abs(gap(result)) > 1e-9:
        raise ArithmeticError(f"Contact check failed at mu={mu}, tau={tau}")
    return result

alpha_vals = np.logspace(np.log10(alpha_min), np.log10(alpha_max), num_alpha)

all_curves = []
critical_mu = {}

for k in k_vals:
    print(f"k = {k:.1f}")
    max_real_vals = np.array([
        rightmost_real(k * alpha, (1 - k) * alpha) for alpha in alpha_vals
    ])
    all_curves.append((k, max_real_vals))

    # At Re(lambda) = 0 the interaction factor has unit modulus.
    crossings = np.flatnonzero((max_real_vals[:-1] < 0) & (max_real_vals[1:] >= 0))
    if crossings.size:
        j = crossings[0]
        mu_star = brentq(lambda mu: minimum_distance(0.0, mu) - r_B,
                         k * alpha_vals[j], k * alpha_vals[j + 1], xtol=tol)
        critical_mu[k] = mu_star
        print(f"  critical mu* = {mu_star:.6f} (alpha* = {mu_star/k:.6f})")
    else:
        critical_mu[k] = None
        print("  always stable" if np.all(max_real_vals < 0) else "  no upward crossing")

out_dir = Path(__file__).resolve().parent
stem = "ratio_k" if SHOW_INSET else "ratio_k_plain"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "svg.fonttype": "path",
    "axes.linewidth": 0.55, "axes.axisbelow": True,
    "xtick.direction": "out", "ytick.direction": "out",
    "lines.solid_capstyle": "round", "savefig.facecolor": "white",
    "path.simplify": False,
})

colors = [
    "#90C9E7", "#5BADCE", "#318FAE", "#157493", "#0C5271", "#002F49",
    "#E39A59", "#D65C3C", "#C11221", "#A11731", "#780001"
]

fig = plt.figure(figsize=(420 / 72, 252 / 72))
ax = fig.add_axes([44 / 420, 34 / 252, 337 / 420, 207 / 252])
ax.set_xscale("log")
ax.set_xlim(alpha_min, alpha_max)
ax.set_ylim(-2, 0.5)
ax.set_yticks(np.arange(-2, 0.51, 0.5))
ax.tick_params(which="major", labelsize=9, width=0.55, length=2.5, pad=3)
ax.tick_params(which="minor", width=0.4, length=1.7)
ax.set_xlabel(r"Total delay $\alpha=\mu+\tau$", fontsize=10.5, labelpad=3)
ax.set_ylabel(r"$\Lambda_{\max}$", fontsize=11, labelpad=4)
ax.grid(which="major", linewidth=0.45, color="#DEE2E5")
ax.axhline(0, color="#484848", ls=(0, (4, 3)), lw=0.72)

for (k, vals), color in zip(all_curves, colors):
    ax.plot(alpha_vals, vals, color=color, linewidth=1.2)
    if k > 0 and critical_mu[k] is not None:
        ax.plot(critical_mu[k] / k, 0, "o", ms=3.3, mfc="white",
                mec=color, mew=0.9, zorder=4)

ax.annotate(r"$k=0$ (always stable)",
            xy=(0.365, np.interp(0.365, alpha_vals, all_curves[0][1])),
            xytext=(0.133, -0.25), fontsize=8.9, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.63, color="#3D6980",
                            shrinkA=3.0, shrinkB=1.5), color="#22566D")

cmap = ListedColormap(colors)
norm = BoundaryNorm(np.arange(len(colors) + 1) - 0.5, cmap.N)
cax = fig.add_axes([388 / 420, 34 / 252, 8.3 / 420, 207 / 252])
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cbar = fig.colorbar(sm, cax=cax, ticks=np.arange(len(colors)))
cbar.ax.invert_yaxis()
cbar.ax.minorticks_off()
cbar.ax.set_yticklabels([f"{k:.1f}" for k in k_vals])
cbar.ax.set_title(r"$k$", fontsize=10.0, pad=3.5)
cbar.ax.tick_params(labelsize=8.7, width=0.5, length=2, pad=2.2)
cbar.outline.set_linewidth(0.5)

mu_points = [v for k, v in critical_mu.items() if k > 0 and v is not None]
mu_label = None
if mu_points and len({f"{value:.3f}" for value in mu_points}) == 1:
    mu_label = rf"$\mu^*\approx {mu_points[0]:.3f}$"

if SHOW_INSET:
    # For k=0 the self-delay is zero along the entire curve.
    sub = ax.inset_axes([0.55, 0.174, 0.41, 0.392])
    sub.set_xlim(1.0, 1.8)
    sub.set_ylim(-0.2, 0.15)
    sub.set_xticks(np.arange(1, 1.81, 0.2))
    sub.set_yticks([-0.2, -0.1, 0, 0.1])
    sub.set_xlabel(r"Self-delay $\mu=k\alpha$", fontsize=8.9, labelpad=1.8)
    sub.set_ylabel(r"$\Lambda_{\max}$", fontsize=9.3, labelpad=1.8)
    sub.tick_params(which="major", labelsize=7.5, width=0.45, length=1.8, pad=2.1)
    for label in [sub.xaxis.label, sub.yaxis.label, *sub.get_xticklabels(), *sub.get_yticklabels()]:
        label.set_bbox(dict(fc="white", ec="none", pad=0.5))
    sub.grid(lw=0.34, color="#E6E8EA")
    sub.axhline(0, lw=0.6, color="#484848", ls=(0, (4, 3)))
    for (k, vals), color in zip(all_curves, colors):
        if k > 0:
            sub.plot(k * alpha_vals, vals, color=color, lw=0.83)
    sub.plot(mu_points, np.zeros(len(mu_points)), "o", ms=3.65, mfc="white",
             mec="#282828", mew=0.75, zorder=5)
    if mu_label:
        sub.annotate(mu_label, xy=(mu_points[0], 0), xytext=(1.055, 0.094),
                     fontsize=8.65, ha="left", va="center",
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.65),
                     arrowprops=dict(arrowstyle="-", color="#3D3D3D", lw=0.6,
                                     shrinkA=1, shrinkB=3))
elif mu_label:
    ax.text(0.705, 0.32, mu_label + r"  $(k>0)$",
            transform=ax.transAxes, ha="center", fontsize=10.5)

for fmt in ("svg", "pdf", "png"):
    fig.savefig(out_dir / f"{stem}.{fmt}", bbox_inches="tight", pad_inches=0.055, dpi=360)
plt.show()
