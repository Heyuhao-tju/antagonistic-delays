import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib as mpl

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

d_A = 0.2
D = -2.0
k = 0.7
omega_max = 10.0
alpha_vals = np.logspace(-1, 4, 2000)

# Use the scaled frequency x = omega*alpha.
def calc_R(alpha):
    mu = k * alpha
    tau = (1 - k) * alpha

    def dist_x(x):
        omega = x / alpha
        if omega < 0 or omega > omega_max:
            return np.inf
        b = (1 + 1j * omega * tau) * (1j * omega + d_A - D / (1 + 1j * omega * mu))
        return np.abs(b)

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

R_vals = np.array([calc_R(alpha) for alpha in alpha_vals])
R_star = np.min(R_vals)

C = (-D) * (2 * d_A + (-D))

def R_infty(k):
    def f(x):
        F = (1 + (1 - k)**2 * x**2) * (d_A**2 + C / (1 + k**2 * x**2))
        return np.sqrt(F)

    xs = np.linspace(0, 20, 2000)
    fs = f(xs)
    x0 = xs[np.argmin(fs)]
    res = minimize_scalar(f, bounds=(max(0, x0 - 2), x0 + 2), method='bounded')
    return res.fun if res.success else np.min(fs)

R_inf = R_infty(k)
R0 = d_A - D

fig = plt.figure(figsize=(322 / 72, 180 / 72))
ax = fig.add_axes([41 / 322, 28 / 180, 232 / 322, 132 / 180])
for spine in ax.spines.values():
    spine.set_linewidth(0.43)
ax.tick_params(which='major', labelsize=7.7, width=0.43, length=1.9, pad=2.5)
ax.tick_params(which='minor', width=0.32, length=1.1)
ax.fill_between(alpha_vals, 0, R_star, color='#d0e2ef', alpha=1.0)
ax.fill_between(alpha_vals, R_star, R_inf, color='#eed1b6', alpha=1.0)
ax.fill_between(alpha_vals, R_inf, R0, color='#e3d4d0', alpha=1.0)
ax.fill_between(alpha_vals, R0, 3.5, color='#cba2a0', alpha=1.0)

ax.plot(alpha_vals, R_vals, 'black', linewidth=1.08)

ax.axhline(y=R0, color='black', linestyle='--', linewidth=0.54)
ax.axhline(y=R_inf, color='grey', linestyle=':', linewidth=0.54)
ax.axhline(y=R_star, color='black', linestyle='-.', linewidth=0.54)
min_index = np.argmin(R_vals)
ax.annotate(r'$R_0$', xy=(alpha_vals[0], R_vals[0]),
            xytext=(9.7, 3.2), textcoords='offset points',
            ha='left', va='bottom', fontsize=8.0)
ax.annotate(r'$R_*$', xy=(alpha_vals[min_index], R_vals[min_index]),
            xytext=(0, -3.8), textcoords='offset points',
            ha='center', va='top', fontsize=8.0)
ax.annotate(r'$R_\infty$', xy=(alpha_vals[-1], R_vals[-1]),
            xytext=(-5.3, 3.2), textcoords='offset points',
            ha='right', va='bottom', fontsize=8.0)

ax.set_xscale('log')
ax.set_xlim(0.1, 10000)
ax.set_ylim(0, 2.5)
ax.set_xlabel(r'Total delay $\alpha$', fontsize=8.7, va='top')
ax.xaxis.set_label_coords(0.5, -16.3 / 132)
ax.set_ylabel(r'$R(\alpha)$', fontsize=8.7, labelpad=4.4)
ax.set_title(r'Stability regions for $k=0.7$', fontsize=9.3, pad=4)
ax.set_xticks(10.0 ** np.arange(-1, 5))
ax.set_yticks(np.arange(0.0, 2.6, 0.5))
ax.grid(alpha=0.3, linewidth=0.43, which='major')

regime_cmap = ListedColormap(['#d0e2ef', '#eed1b6', '#e3d4d0', '#cba2a0'])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm = BoundaryNorm(bounds, regime_cmap.N)

sm = mpl.cm.ScalarMappable(cmap=regime_cmap, norm=norm)
sm.set_array([])

color_ax = fig.add_axes([278.5 / 322, 28 / 180, 6.7 / 322, 132 / 180])
cbar = fig.colorbar(sm, cax=color_ax, ticks=[0, 1, 2, 3])
cbar.outline.set_linewidth(0.43)
cbar.ax.tick_params(labelsize=7.8, width=0.43, length=1.9, pad=2.5)
cbar.ax.set_yticklabels(['S', 'R', 'U1', 'U2'], fontsize=7.8)

plt.savefig('k07_regimes.svg', format='svg', bbox_inches='tight', pad_inches=0.05)
plt.show()
