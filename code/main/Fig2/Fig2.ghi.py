import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import Polynomial as P

d_A = 0.2
D = -2.0
S = 1000
C = 0.1
r_B = 1.0
sigma = r_B / np.sqrt(S * C)

np.random.seed(42)
B_mat = np.zeros((S, S))
mask = np.random.rand(S, S) < C
np.fill_diagonal(mask, False)
B_mat[mask] = np.random.normal(0, sigma, np.sum(mask))
b_eig = np.linalg.eigvals(B_mat)

def compute_lambdas(mu, tau):
    lambdas = []
    for b in b_eig:
        a3 = mu * tau
        a2 = mu + tau + d_A * mu * tau
        a1 = 1 + d_A * (mu + tau) - D * tau - b * mu
        a0 = d_A - D - b
        coeffs = [a0, a1, a2, a3]
        roots = P(coeffs).roots()

        valid = [
            lam for lam in roots
            if abs(1 + lam * mu) > 1e-8 and abs(1 + lam * tau) > 1e-8
        ]
        if not valid:
            continue

        lam_dom = max(valid, key=lambda x: x.real)
        lambdas.append([lam_dom.real, lam_dom.imag])

    return np.array(lambdas)

plot_size_pt = 132
row_tops_pt = (17.0, 190.6474, 364.3559)
left_margin_pt, right_margin_pt, bottom_margin_pt = 29, 18, 27
figure_width_pt = left_margin_pt + plot_size_pt + right_margin_pt
figure_height_pt = row_tops_pt[-1] + plot_size_pt + bottom_margin_pt
fig = plt.figure(figsize=(figure_width_pt / 72, figure_height_pt / 72))
axes = [
    fig.add_axes([
        left_margin_pt / figure_width_pt,
        (figure_height_pt - top - plot_size_pt) / figure_height_pt,
        plot_size_pt / figure_width_pt, plot_size_pt / figure_height_pt,
    ])
    for top in row_tops_pt
]

# Scale marker sizes and line widths from a 303.8 pt frame.
plot_scale = plot_size_pt / 303.8

cases = [
    (0, 0, 'No delay: stable',                    (-3.3, 3.3), (-3.3, 3.3)),
    (10, 0, 'Self-delay only: unstable',          (-1.5, 1.5), (-1.5, 1.5)),
    (10, 10, 'With interaction delay: restored',  (-0.75, 0.75), (-0.75, 0.75))
]
ticks = (
    (-3, -2, -1, 0, 1, 2, 3),
    (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5),
    (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),
)

for i, (ax, (mu, tau, title, xlim, ylim)) in enumerate(zip(axes, cases)):
    pts = compute_lambdas(mu, tau)

    ax.scatter(pts[:, 0], pts[:, 1], s=2 * plot_scale**2, alpha=0.5,
               color='#0346a5', edgecolors='none')

    ax.axvline(x=0, color='black', linewidth=2 * plot_scale)

    ylim_abs = max(abs(ylim[0]), abs(ylim[1]))
    ax.fill_between([xlim[0], 0], ylim[0], ylim[1],
                    color='lightgrey', alpha=0.3)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    ax.set_aspect('equal')
    ax.grid(alpha=0.3, linewidth=0.8 * plot_scale)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8 * plot_scale)
    ax.set_title(title, fontsize=9.3, pad=4)

    ax.set_ylabel(r'Im($\lambda$)', fontsize=8.7, labelpad=4)
    ax.yaxis.set_label_position("right")

    ax.set_xticks(ticks[i])
    ax.set_yticks(ticks[i])
    ax.tick_params(labelbottom=True, labelsize=7.7, pad=3.1,
                   length=3.5 * plot_scale, width=0.8 * plot_scale)

    ax.text(
        0.945, 0.945, rf"$\mu={mu}$" "\n" rf"$\tau={tau}$",
        transform=ax.transAxes, ha='right', va='top', fontsize=7.7, zorder=5,
        bbox=dict(boxstyle='square,pad=0.27', edgecolor='#625A57',
                  facecolor='white', linewidth=7.7 / 12),
    )

    if i == len(axes) - 1:
        ax.set_xticks(ticks[i], ['', '−0.4', '', '0.0', '', '0.4', ''])
        ax.set_xlabel(r'Re($\lambda$)', fontsize=8.7, labelpad=3.2)

plt.savefig('lambda_cloud_vertical.svg', format='svg',
            bbox_inches='tight', pad_inches=0.05)
plt.show()
