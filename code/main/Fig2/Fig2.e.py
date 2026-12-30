import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt
import time

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

d_A = 0.2
D = -2.0
d_AD = d_A - D
C = D**2 - 2 * d_A * D
k_c = d_AD / (d_AD + np.sqrt(C))


def compute_R_star(k):
    """Global minimum over total delay and frequency."""
    if k == 0:
        return d_AD
    if k == 1:
        return d_A

    # At fixed z = (mu*omega)^2, choosing mu = -(1+z)/D
    # cancels the imaginary part of the self-delay term.
    q2 = ((1 - k) / k)**2
    roots = np.roots([d_A, 2*d_A + D, d_AD + 2*D/q2])
    candidates = [0.0]
    candidates.extend(z.real for z in roots if abs(z.imag) < 1e-9 and z.real > 0)
    return min(np.sqrt(1 + q2*z) * (d_A - D/(1 + z)) for z in candidates)


def compute_R_infty(k):
    """Analytical limit as total delay tends to infinity."""
    if k <= k_c:
        return d_AD
    return (d_A*np.sqrt(2*k - 1) + (1 - k)*np.sqrt(C)) / k

k_vals = np.linspace(0, 1, 1601)
rB_vals = np.linspace(0.01, 2.5, 3000)

print("Computing R* and R_infty ...")
t0 = time.time()
R_star_arr = np.array([compute_R_star(k) for k in k_vals])
R_infty_arr = np.array([compute_R_infty(k) for k in k_vals])
if not np.all((R_star_arr <= R_infty_arr + 1e-12) & (R_infty_arr <= d_AD + 1e-12)):
    raise ArithmeticError("Expected R_star <= R_infty <= R0 throughout the phase diagram.")
print(f"Elapsed time {time.time() - t0:.1f}s")

cat = np.empty((len(rB_vals), len(k_vals)), dtype=np.int8)
for j, rB in enumerate(rB_vals):
    cat[j, :] = np.where(rB < R_star_arr, 0,
                         np.where(rB < R_infty_arr, 1,
                                  np.where(rB < d_AD, 2, 3)))

from matplotlib.colors import ListedColormap
phase_cmap = ListedColormap(['#d0e2ef', '#eed1b6', '#e3d4d0', '#cba2a0'])

fig = plt.figure(figsize=(322 / 72, 180 / 72))
ax = fig.add_axes([41 / 322, 28 / 180, 232 / 322, 132 / 180])
im = ax.imshow(cat, aspect='auto', origin='lower',
               extent=[0, 1, rB_vals[0], rB_vals[-1]],
               cmap=phase_cmap, vmin=-0.5, vmax=3.5,
               interpolation='nearest')

cax = fig.add_axes([278.5 / 322, 28 / 180, 6.7 / 322, 132 / 180])
cbar = fig.colorbar(im, ticks=[0, 1, 2, 3], cax=cax)
cbar.ax.set_yticklabels(['S', 'R', 'U1', 'U2'], fontsize=7.8)
cbar.ax.tick_params(which='major', length=1.8, width=0.4, pad=2.6)
cbar.ax.tick_params(which='minor', length=0.9, width=0.3)
cbar.outline.set_linewidth(0.4)

for k_ref, label in zip([0.0, 1.0],
                        ['Jirsa-Ding', 'pure self-delay']):
    ax.axvline(x=k_ref, color='black', linestyle='--', linewidth=0.6)

r_B = 1.0
if -D <= 2 * d_A:
    ratio_s = np.sqrt(-2 * D / d_AD)
else:
    ratio_s = (2 * d_A - D) / (2 * np.sqrt(d_A * d_AD))
k_s = 1 / (1 + ratio_s)

gap = d_AD**2 - r_B**2
coefficients = [
    d_A * (r_B**2 - d_A**2),
    (3 * d_A + D) * r_B**2 - 3 * d_A**2 * d_AD,
    -3 * d_A * gap,
    -d_AD * gap,
]
z, = [root.real for root in np.roots(coefficients) if abs(root.imag) < 1e-8 and root.real > 0]
ratio_s_rB = np.sqrt(-2 * D / (d_A * (1 + z)**2 + D * (z - 1)))
k_s_rB = 1 / (1 + ratio_s_rB)
k_c_rB = (d_AD**2 + r_B * np.sqrt(C) + d_A * np.sqrt(gap)) / (r_B + np.sqrt(C))**2

color_s, color_c = '#892B27', '#D17E31'
for onset, radius, color, style in (
        (k_s, R_star_arr, color_s, (0, (5, 3))),
        (k_c, R_infty_arr, color_c, (0, (7, 2, 1.4, 2)))):
    active = k_vals >= onset
    ax.plot(np.r_[onset, k_vals[active]], np.r_[d_AD, radius[active]],
            color=color, linestyle=style, linewidth=0.75, zorder=3)

ax.axhline(r_B, color='black', linestyle='--', linewidth=0.5)
ax.axvline(0.5, color='black', linestyle='--', linewidth=0.5, zorder=1.5)
ax.text(0.045, r_B + 0.10, r'$r_B=1$', fontsize=8.0)
for a, radius, name, color, offset, ha, va in (
        (k_s, d_AD, r'$k_s$', color_s, (0, 2.5), 'center', 'bottom'),
        (k_c, d_AD, r'$k_c$', color_c, (2.5, 2.5), 'left', 'bottom'),
        (k_s_rB, r_B, r'$k_s(r_B)$', color_s, (-3.5, -4), 'right', 'top'),
        (k_c_rB, r_B, r'$k_c(r_B)$', color_c, (3.5, 4), 'left', 'bottom')):
    ax.scatter(a, radius, s=6, color='white', edgecolors=color, linewidth=0.6, zorder=5)
    box = dict(facecolor=phase_cmap(0), edgecolor='none', pad=1.0) if a == k_s_rB else None
    ax.annotate(name, (a, radius), xytext=offset, textcoords='offset points',
                ha=ha, va=va, fontsize=8.0, zorder=6, bbox=box)

ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
ax.set_xlabel('k', fontsize=8.7, labelpad=3.2)
ax.set_ylabel('$r_B$', fontsize=8.7, labelpad=3.2)
ax.set_title('Phase diagram', fontsize=9.3, pad=4)
ax.tick_params(which='major', labelsize=7.7, direction='out', length=2, width=0.4, pad=2.6)
for spine in ax.spines.values():
    spine.set_linewidth(0.4)

plt.savefig('phase_diagram.svg', format='svg',
            bbox_inches='tight', pad_inches=0.05)
plt.show()
