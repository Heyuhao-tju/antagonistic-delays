import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, brentq
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib as mpl

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

d_A, D = 0.2, -2.0
r_B = 1.0
omega_max = 10.0
mu_vals = np.logspace(-1, 3, 1000)

def R_self(mu):
    if mu == 0:
        return d_A - D

    def dist(omega):
        if omega < 0 or omega > omega_max:
            return np.inf
        b = 1j * omega + d_A - D / (1 + 1j * omega * mu)
        return abs(b)

    # Resolve low frequencies on a logarithmic grid.
    coarse_w = np.logspace(-4, np.log10(omega_max), 1000)
    coarse_w = np.insert(coarse_w, 0, 0.0)
    coarse_v = [dist(w) for w in coarse_w]
    idx = np.argmin(coarse_v)
    w0 = coarse_w[idx]

    # Scale the refinement interval with the estimated minimum.
    if w0 == 0:
        search_width = 1e-3
    else:
        search_width = max(0.5, w0 * 0.5)
    low = max(0.0, w0 - search_width)
    high = min(omega_max, w0 + search_width)
    res = minimize_scalar(dist, bounds=(low, high), method='bounded')

    min_val = res.fun if res.success else coarse_v[idx]
    val0 = dist(0.0)
    return min(min_val, val0)

R_vals = np.array([R_self(mu) for mu in mu_vals])
mu_star = brentq(lambda mu: R_self(mu) - r_B, mu_vals[0], mu_vals[-1])
R_min = d_A
R_max = d_A - D

fig = plt.figure(figsize=(322 / 72, 180 / 72))
ax = fig.add_axes([41 / 322, 28 / 180, 232 / 322, 132 / 180])
for spine in ax.spines.values():
    spine.set_linewidth(0.43)
ax.tick_params(which='major', labelsize=7.7, width=0.43, length=1.9, pad=2.5)
ax.tick_params(which='minor', width=0.32, length=1.1)

ax.fill_between(mu_vals, 0, R_min, color='#d0e2ef', alpha=1.0)               # S
ax.fill_between(mu_vals, R_min, R_max, color='#e3d4d0', alpha=1)             # U1
ax.fill_between(mu_vals, R_max, 3.0, color='#cba2a0', alpha=1)           # U2

ax.plot(mu_vals, R_vals, 'black', linewidth=1.08)

ax.axhline(y=R_max, color='black', linestyle='--', linewidth=0.54)
ax.axhline(y=R_min, color='black', linestyle=':', linewidth=0.54)

ax.set_xscale('log')
ax.set_xlim(0.1, 1000)
ax.set_ylim(0, 3.0)
ax.set_xlabel(r'Self-delay $\mu$', fontsize=8.7, va='top')
ax.xaxis.set_label_coords(0.5, -16.3 / 132)
ax.set_ylabel(r'$R_{\mathrm{self}}(\mu)$', fontsize=8.7, labelpad=4.4)
ax.set_title(r'Stability under pure self-delay', fontsize=9.3, pad=4)
ax.set_xticks(10.0 ** np.arange(-1, 4))
ax.set_yticks(np.arange(0.0, 3.1, 0.5))
ax.grid(alpha=0.3, linewidth=0.43, which='major')

# Critical self-delay at R_self(mu*) = r_B.
ax.axhline(r_B, color='black', linestyle='--', linewidth=0.5)
ax.text(0.045, r_B + 0.10, rf'$r_B={r_B:g}$', transform=ax.get_yaxis_transform(),
        fontsize=8.0)
ax.vlines(mu_star, 0, r_B, color='#892B27', linestyle='--', linewidth=0.65)
ax.scatter(mu_star, r_B, s=8, facecolor='white', edgecolor='#892B27',
           linewidth=0.75, zorder=5)
ax.annotate(rf'$\mu^*\approx {mu_star:.3f}$', (mu_star, 0.55*r_B),
            xytext=(-4, 0), textcoords='offset points',
            ha='right', va='center', fontsize=8.0)

regime_cmap = ListedColormap(['#d0e2ef', '#e3d4d0', '#cba2a0'])
bounds = [-0.5, 0.5, 1.5, 2.5]
norm = BoundaryNorm(bounds, regime_cmap.N)

sm = mpl.cm.ScalarMappable(cmap=regime_cmap, norm=norm)
sm.set_array([])

color_ax = fig.add_axes([278.5 / 322, 28 / 180, 6.7 / 322, 132 / 180])
cbar = fig.colorbar(sm, cax=color_ax, ticks=[0, 1, 2])
cbar.outline.set_linewidth(0.43)
cbar.ax.tick_params(labelsize=7.8, width=0.43, length=1.9, pad=2.5)
cbar.ax.set_yticklabels(['S', 'U1', 'U2'], fontsize=7.8)

plt.savefig('R_self.svg', format='svg',
            bbox_inches='tight', pad_inches=0.05)
plt.show()
