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
mu_fixed = 10.0
omega_max = 10.0
tau_vals = np.logspace(-1, 3, 1000)

# Use x = omega*mu for pure self-delay.
def calc_R_self(mu):
    if mu == 0:
        return d_A - D

    def dist_x(x):
        omega = x / mu
        if omega < 0 or omega > omega_max:
            return np.inf
        b = 1j * omega + d_A - D / (1 + 1j * omega * mu)
        return abs(b)

    coarse_x = np.linspace(0, 20, 1000)
    coarse_v = [dist_x(x) for x in coarse_x]
    idx = np.argmin(coarse_v)
    x0 = coarse_x[idx]

    res = minimize_scalar(
        dist_x,
        bounds=(max(0, x0 - 1), min(50, x0 + 1)),
        method='bounded'
    )
    min_val = res.fun if res.success else coarse_v[idx]

    val0 = dist_x(0.0)
    return min(min_val, val0)

R_self_val = calc_R_self(mu_fixed)
R_may = d_A - D

# Use x = omega*tau at fixed self-delay.
def calc_R_inter(tau):
    def dist_x(x):
        omega = x / tau
        if omega < 0 or omega > omega_max:
            return np.inf
        b = (1 + 1j * omega * tau) * (1j * omega + d_A - D / (1 + 1j * omega * mu_fixed))
        return abs(b)

    coarse_x = np.linspace(0, 20, 1000)
    coarse_v = [dist_x(x) for x in coarse_x]
    idx = np.argmin(coarse_v)
    x0 = coarse_x[idx]

    res = minimize_scalar(
        dist_x,
        bounds=(max(0, x0 - 1), min(50, x0 + 1)),
        method='bounded'
    )
    min_val = res.fun if res.success else coarse_v[idx]

    val0 = dist_x(0.0)
    return min(min_val, val0)

R_inter_vals = np.array([calc_R_inter(tau) for tau in tau_vals])
tau_star = brentq(lambda tau: calc_R_inter(tau) - r_B, tau_vals[0], tau_vals[-1])

fig = plt.figure(figsize=(322 / 72, 180 / 72))
ax = fig.add_axes([41 / 322, 28 / 180, 232 / 322, 132 / 180])
for spine in ax.spines.values():
    spine.set_linewidth(0.43)
ax.tick_params(which='major', labelsize=7.7, width=0.43, length=1.9, pad=2.5)
ax.tick_params(which='minor', width=0.32, length=1.1)

ax.fill_between(tau_vals, 0, R_self_val, color='#d0e2ef', alpha=1.0)          # S
ax.fill_between(tau_vals, R_self_val, R_may, color='#eed1b6', alpha=1)        # R
ax.fill_between(tau_vals, R_may, 3.0, color='#cba2a0', alpha=1)            # U2

ax.plot(tau_vals, R_inter_vals, 'black', linewidth=1.08)

ax.axhline(y=R_may, color='black', linestyle='--', linewidth=0.54)
ax.axhline(y=R_self_val, color='black', linestyle=':', linewidth=0.54)

ax.set_xscale('log')
ax.set_xlim(tau_vals[0], tau_vals[-1])
ax.set_ylim(0, 3.0)
ax.set_xlabel(r'Interaction delay $\tau$', fontsize=8.7, va='top')
ax.xaxis.set_label_coords(0.5, -16.3 / 132)
ax.set_ylabel(r'$R_{\mathrm{inter}}(\tau)$', fontsize=8.7, labelpad=4.4)
ax.set_title(r'Stability recovery by interaction delay ($\mu=10$)', fontsize=9.3, pad=4)
ax.set_xticks(10.0 ** np.arange(-1, 4))
ax.set_yticks(np.arange(0.0, 3.1, 0.5))
ax.grid(alpha=0.3, linewidth=0.43, which='major')

# Critical interaction delay at R(mu_fixed, tau*) = r_B.
ax.axhline(r_B, color='black', linestyle='--', linewidth=0.5)
ax.text(0.045, r_B + 0.10, rf'$r_B={r_B:g}$', transform=ax.get_yaxis_transform(),
        fontsize=8.0)
ax.vlines(tau_star, 0, r_B, color='#892B27', linestyle='--', linewidth=0.65)
ax.scatter(tau_star, r_B, s=8, facecolor='white', edgecolor='#892B27',
           linewidth=0.75, zorder=5)
ax.annotate(rf'$\tau^*({mu_fixed:g})\approx {tau_star:.3f}$', (tau_star, 0.55*r_B),
            xytext=(4, 0), textcoords='offset points',
            ha='left', va='center', fontsize=8.0)

regime_cmap = ListedColormap(['#d0e2ef', '#eed1b6', '#cba2a0'])
bounds = [-0.5, 0.5, 1.5, 2.5]
norm = BoundaryNorm(bounds, regime_cmap.N)

sm = mpl.cm.ScalarMappable(cmap=regime_cmap, norm=norm)
sm.set_array([])

color_ax = fig.add_axes([278.5 / 322, 28 / 180, 6.7 / 322, 132 / 180])
cbar = fig.colorbar(sm, cax=color_ax, ticks=[0, 1, 2])
cbar.outline.set_linewidth(0.43)
cbar.ax.tick_params(labelsize=7.8, width=0.43, length=1.9, pad=2.5)
cbar.ax.set_yticklabels(['S', 'R', 'U2'], fontsize=7.8)

plt.savefig('R_inter.svg', format='svg', bbox_inches='tight', pad_inches=0.05)
plt.show()
