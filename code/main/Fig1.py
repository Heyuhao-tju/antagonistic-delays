from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle, FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import numpy as np

D_A, D, R_B = 0.2, -2.0, 1.0
R_0 = D_A - D

MAX_DELAY = 120.0
MU_FIXED, TAU_FINAL = 50.0, 75.0

OUT = Path(__file__).resolve().parent

INK = "#172E42"
MUTED = "#5C7080"
GRID = "#D8E3E9"

SELF = "#D05A32"
INTER = "#167AA7"
JIRSA = "#009E73"
PIGANI = "#77519D"
STABLE = "#1C806D"

BG = "#FFFFFF"


def squared_self_distance(x, mu):
    """Squared distance at squared frequency x."""

    h = -D
    s = mu * mu

    b = 1 + D_A * D_A * s - 2 * h * mu

    return (
        s * x * x + b * x + R_0 * R_0
    ) / (1 + s * x)


def threshold(mu, tau, return_frequency=False):
    """Evaluate the global minimum over all stationary frequencies."""

    if mu == 0:
        return (R_0, 0.0) if return_frequency else R_0

    s, t = mu * mu, tau * tau

    b = 1 + D_A * D_A * s + 2 * D * mu
    c = R_0 * R_0

    coefficients = np.array([
        2 * t * s * s,
        s * s + s * t * (b + 3),
        2 * (s + t * b),
        b + t * c - s * c,
    ], dtype=float)

    coefficients = np.trim_zeros(coefficients, trim="f")

    roots = np.roots(
        coefficients / np.max(np.abs(coefficients))
    )

    candidates = [0.0]

    candidates += [
        z.real for z in roots
        if z.real > 0
        and abs(z.imag) <= 1e-8 * max(1, abs(z.real))
    ]

    values = [
        (1 + t * x) * squared_self_distance(x, mu)
        for x in candidates
    ]

    j = int(np.argmin(values))
    result = np.sqrt(max(values[j], 0.0))

    if return_frequency:
        return result, np.sqrt(candidates[j])

    return result


def validate():
    """Check the numerical thresholds against analytical results."""

    for mu in np.geomspace(0.005, MAX_DELAY, 80):

        # Pure self-delay
        h = -D

        q = (
            2 * h * mu
            + h * (2 * D_A + h) * mu * mu
        )

        x_self = max(
            0.0,
            (np.sqrt(q) - 1) / (mu * mu)
        )

        expected_self = np.sqrt(
            squared_self_distance(x_self, mu)
        )

        assert abs(
            threshold(mu, 0) - expected_self
        ) < 1e-8

        # Equal self-delay and interaction delay
        b = 1 + D_A * D_A * mu * mu + 2 * D * mu

        expected_equal = np.sqrt(
            R_0 * R_0
            - min(b, 0.0)**2 / (4 * mu * mu)
        )

        assert abs(
            threshold(mu, mu) - expected_equal
        ) < 1e-8

    # Monotonic recovery at fixed self-delay
    for mu in (0, 0.1, 1, 5, 50, 120):

        values = np.array([
            threshold(mu, tau)
            for tau in np.linspace(0, MAX_DELAY, 100)
        ])

        assert np.min(np.diff(values)) > -1e-8
        assert np.max(values) <= R_0 + 1e-8

    # Stability at A, B and C
    assert threshold(0, 0) > R_B
    assert threshold(MU_FIXED, 0) < R_B
    assert threshold(MU_FIXED, TAU_FINAL) > R_B


def panel_title(fig, x, y, letter, title):

    fig.text(
        x, y,
        letter,
        fontsize=15,
        fontweight="bold",
        color=INK,
        ha="left",
        va="baseline"
    )

    fig.text(
        x + 0.029, y,
        title,
        fontsize=14.5,
        fontweight="bold",
        color=INK,
        ha="left",
        va="baseline"
    )


def callout(
    ax, xyz, text, offset,
    color=INK,
    align="left",
    fontsize=11,
    figure_position=None,
    leader=True,
    background=True
):

    px, py, _ = proj3d.proj_transform(
        *xyz, ax.get_proj()
    )

    return ax.annotate(
        text,
        xy=(px, py),
        xytext=(
            offset
            if figure_position is None
            else figure_position
        ),
        textcoords=(
            "offset points"
            if figure_position is None
            else "figure fraction"
        ),
        ha=align,
        va="center",
        fontsize=fontsize,
        color=color,
        linespacing=1.35,
        bbox=(
            dict(
                boxstyle="round,pad=0.18",
                fc=BG,
                ec="none",
                alpha=0.95
            )
            if background else None
        ),
        arrowprops=(
            dict(
                arrowstyle="-",
                color=MUTED,
                lw=0.7,
                shrinkA=3,
                shrinkB=4
            )
            if leader else None
        ),
        annotation_clip=False,
        zorder=30
    )


def arrow3d(ax, start, end, color, lw=1.8):

    xs, ys = [], []

    for xyz in (start, end):

        xp, yp, _ = proj3d.proj_transform(
            *xyz, ax.get_proj()
        )

        xs.append(xp)
        ys.append(yp)

    return ax.annotate(
        "",
        xy=(xs[1], ys[1]),
        xytext=(xs[0], ys[0]),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=11,
            shrinkA=0,
            shrinkB=0
        ),
        annotation_clip=False,
        zorder=25
    )


# Panel (a) Feedback channels
def feedback_channels(fig):

    ax = fig.add_axes([
        0.041, 0.480, 0.395, 0.425
    ])

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panel_title(
        fig, 0.045, 0.937,
        "a", "Feedback channels"
    )

    x0 = 0.122
    y0 = 0.075

    cell_w = 0.131
    cell_h = 0.255

    labels = ["j", "k", "i"]

    matrix_w = 3 * cell_w
    matrix_h = 3 * cell_h

    x1 = x0 + matrix_w
    y1 = y0 + matrix_h

    for n, label in enumerate(labels):

        xc = x0 + (n + 0.5) * cell_w
        yc = y1 - (n + 0.5) * cell_h

        ax.text(
            xc, y1 + 0.100,
            rf"${label}$",
            ha="center",
            va="center",
            fontsize=15,
            color=INK
        )

        ax.text(
            x0 - 0.052, yc,
            rf"${label}$",
            ha="center",
            va="center",
            fontsize=15,
            color=INK
        )

    for row in range(3):
        for col in range(3):

            x = x0 + col * cell_w
            y = y1 - (row + 1) * cell_h

            xc = x + cell_w / 2
            yc = y + cell_h / 2

            if row == col:

                highlight = row == 2

                instant_fill = (
                    "#E7EBEE" if highlight
                    else "#F0F2F4"
                )

                delayed_fill = (
                    "#FBEAE2" if highlight
                    else "#FAF1ED"
                )

                instant_edge = (
                    "#536574" if highlight
                    else BG
                )

                delayed_edge = (
                    SELF if highlight
                    else BG
                )

                # Instantaneous self-regulation
                ax.add_patch(Rectangle(
                    (x, yc),
                    cell_w,
                    cell_h / 2,
                    facecolor=instant_fill,
                    edgecolor=instant_edge,
                    linewidth=1.05,
                    zorder=3
                ))

                ax.text(
                    xc, y + 0.75 * cell_h,
                    r"$-d_A$",
                    ha="center",
                    va="center",
                    fontsize=13.7,
                    color=INK,
                    zorder=5
                )

                # Delayed self-feedback
                ax.add_patch(Rectangle(
                    (x, y),
                    cell_w,
                    cell_h / 2,
                    facecolor=delayed_fill,
                    edgecolor=delayed_edge,
                    linewidth=1.05,
                    zorder=3
                ))

                ax.text(
                    xc, y + 0.25 * cell_h,
                    r"$D$",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=SELF if highlight else INK,
                    zorder=5
                )

            # Off-diagonal entries
            else:

                highlight = (row == 0 and col == 2)

                ax.add_patch(Rectangle(
                    (x, y),
                    cell_w,
                    cell_h,
                    facecolor=(
                        "#E0EFF6" if highlight
                        else "#F5F8FA"
                    ),
                    edgecolor=INTER if highlight else BG,
                    linewidth=1.05,
                    zorder=3 if highlight else 1
                ))

                entry = (
                    rf"$B_{{{labels[row]}{labels[col]}}}$"
                )

                ax.text(
                    xc, yc,
                    entry,
                    ha="center",
                    va="center",
                    fontsize=15.5,
                    color=INTER if highlight else INK,
                    zorder=5
                )

    gap = 0.014
    hook = 0.016

    left = x0 - gap
    right = x1 + gap

    bottom = y0 - 0.022
    top = y1 + 0.022

    for x, direction in [(left, 1), (right, -1)]:

        ax.plot(
            [
                x + direction * hook,
                x,
                x,
                x + direction * hook
            ],
            [top, top, bottom, bottom],
            color=INK,
            lw=1.2,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=6
        )

    def channel(y, source, target, text, color):

        ax.plot(
            [right + 0.010, 0.611],
            [y, y],
            color=color,
            lw=0.85,
            alpha=0.55,
            zorder=2
        )

        ax.text(
            0.632, y,
            rf"${source}$",
            fontsize=14,
            ha="center",
            va="center",
            color=INK
        )

        ax.add_patch(FancyArrowPatch(
            (0.660, y),
            (0.900, y),
            arrowstyle="-|>",
            mutation_scale=11,
            color=color,
            lw=1.35,
            shrinkA=0,
            shrinkB=0
        ))

        ax.text(
            0.930, y,
            rf"${target}$",
            fontsize=14,
            ha="center",
            va="center",
            color=INK
        )

        ax.text(
            0.780, y + 0.057,
            text,
            ha="center",
            va="center",
            fontsize=10.8,
            color=color
        )

    channel(
        y1 - 0.5 * cell_h,
        "i", "j",
        r"Interaction delay $\tau$",
        INTER
    )

    channel(
        y0 + 0.75 * cell_h,
        "i", "i",
        "Instantaneous",
        "#536574"
    )

    channel(
        y0 + 0.25 * cell_h,
        "i", "i",
        r"Self-delay $\mu$",
        SELF
    )


# Panel (b) Stability landscape
def stability_landscape(
    fig, mu_path, tau_path, self_r, repair_r
):

    panel_title(
        fig, 0.477, 0.937,
        "b", "Stability threshold across delays"
    )

    ax = fig.add_axes(
        [0.495875, 0.031, 0.42625, 0.935],
        projection="3d",
        computed_zorder=False
    )

    grid = MAX_DELAY * np.linspace(0, 1, 145)**2

    mu_grid, tau_grid = np.meshgrid(grid, grid)

    rr = np.empty_like(mu_grid)

    for i, tau in enumerate(grid):
        for j, mu in enumerate(grid):

            rr[i, j] = threshold(mu, tau) / R_0

    cmap = LinearSegmentedColormap.from_list(
        "stability_landscape",
        [
            "#D57B32",
            "#F4C474",
            "#F0EDC6",
            "#75B4C4",
            "#205277"
        ]
    )

    surface_norm = Normalize(0.0, 1.0)

    colors = cmap(surface_norm(rr))
    colors[..., 3] = 1.0

    surface = ax.plot_surface(
        mu_grid,
        tau_grid,
        rr,
        facecolors=colors,
        rstride=2,
        cstride=2,
        linewidth=0,
        antialiased=False,
        shade=True,
        rasterized=True,
        zorder=1
    )

    surface.set_edgecolor("none")

    ax.set(
        xlim=(0, MAX_DELAY),
        ylim=(0, MAX_DELAY),
        zlim=(0, 1.08)
    )

    ax.view_init(elev=28, azim=-110)
    ax.set_box_aspect((1.25, 1.25, 0.88))

    ax.set_xlabel(
        r"$\mu$",
        labelpad=6,
        fontsize=12,
        color=SELF
    )

    ax.set_ylabel(
        r"$\tau$",
        labelpad=7,
        fontsize=12,
        color=INTER
    )

    ax.set_zlabel(
        r"$R/R_0$",
        labelpad=5,
        fontsize=11
    )

    ax.set_xticks([0, 40, 80, 120])
    ax.set_yticks([0, 40, 80, 120])
    ax.set_zticks([0, 0.5, 1])

    ax.tick_params(
        axis="both",
        labelsize=9.5,
        pad=0
    )

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):

        axis.pane.fill = False
        axis.pane.set_edgecolor((1, 1, 1, 0))

        axis._axinfo["grid"].update(
            color=GRID,
            linewidth=0.55
        )

        axis.line.set_color(GRID)
        axis.line.set_linewidth(0.65)

    cax = fig.add_axes([
        0.953, 0.338, 0.011, 0.337
    ])

    mappable = plt.cm.ScalarMappable(
        norm=surface_norm,
        cmap=cmap
    )

    cbar = fig.colorbar(
        mappable,
        cax=cax,
        ticks=[0.0, 0.5, 1.0]
    )

    cbar.ax.set_title(
        r"$R/R_0$",
        fontsize=10.5,
        pad=7,
        color=INK
    )

    cbar.ax.yaxis.set_ticks_position("left")

    cbar.ax.tick_params(
        labelsize=9.5,
        length=2.5,
        width=0.6,
        pad=3,
        colors=MUTED
    )

    cbar.outline.set_edgecolor(GRID)
    cbar.outline.set_linewidth(0.6)

    ts = MAX_DELAY * np.linspace(0, 1, 400)**2

    def highlighted_line(x, y, z, color, width, halo, order):

        line, = ax.plot(
            x, y, z,
            color=color,
            lw=width,
            zorder=order
        )

        line.set_path_effects([
            pe.Stroke(
                linewidth=halo,
                foreground=BG,
                alpha=0.95
            ),
            pe.Normal()
        ])

        return line

    # Jirsa and Ding
    highlighted_line(
        np.zeros_like(ts),
        ts,
        np.ones_like(ts),
        JIRSA,
        2.0,
        3.1,
        9
    )

    # Pigani et al.
    pigani_r = np.array([
        threshold(t, t) for t in ts
    ]) / R_0

    highlighted_line(
        ts,
        ts,
        pigani_r,
        PIGANI,
        1.8,
        2.7,
        12.5
    )

    highlighted_line(
        mu_path,
        np.zeros_like(mu_path),
        self_r,
        SELF,
        3.6,
        4.8,
        12
    )

    highlighted_line(
        np.full_like(tau_path, MU_FIXED),
        tau_path,
        repair_r,
        INTER,
        2.8,
        4.1,
        13
    )

    points = [
        (0, 0, 1.0),
        (MU_FIXED, 0, self_r[-1]),
        (MU_FIXED, TAU_FINAL, repair_r[-1])
    ]

    for xyz, color in zip(points, (INK, SELF, INTER)):

        ax.scatter(
            *xyz,
            s=27,
            color=color,
            edgecolor=BG,
            linewidth=1.0,
            depthshade=False,
            zorder=20
        )

    # Update the projection before adding annotations
    fig.canvas.draw()

    callout(
        ax, points[0],
        "A", (7, 4),
        INK,
        fontsize=11,
        leader=False
    )

    callout(
        ax, points[1],
        "B", (-9, -6),
        SELF,
        align="right",
        fontsize=11,
        leader=False
    )

    callout(
        ax, points[2],
        "C", (7, 6),
        INTER,
        fontsize=11,
        leader=False
    )

    callout(
        ax, points[0],
        "May\n" + r"$\mu=\tau=0$",
        (-13, -9),
        MUTED,
        align="right",
        fontsize=10,
        leader=False
    )

    j_tau = 100.0

    callout(
        ax,
        (0, j_tau, 1),
        "Jirsa & Ding\n" + r"$\mu=0$",
        (0, 0),
        MUTED,
        align="center",
        fontsize=10,
        figure_position=(0.560, 0.810)
    )

    p_tau = 90.0

    callout(
        ax,
        (
            p_tau,
            p_tau,
            threshold(p_tau, p_tau) / R_0
        ),
        "Pigani et al.\n" + r"$\mu=\tau$",
        (0, 0),
        MUTED,
        fontsize=10,
        figure_position=(0.786, 0.810)
    )

    arrow3d(
        ax,
        (mu_path[90], 0, self_r[90]),
        (mu_path[110], 0, self_r[110]),
        SELF
    )

    arrow3d(
        ax,
        (MU_FIXED, tau_path[90], repair_r[90]),
        (MU_FIXED, tau_path[112], repair_r[112]),
        INTER
    )


# Panel (c) Stability along the path from A to C
def stability_path(
    fig, mu_path, tau_path, self_r, repair_r
):

    panel_title(
        fig, 0.045, 0.430,
        "c", "Stability along the path"
    )

    ax = fig.add_axes([
        0.090, 0.109, 0.325, 0.279
    ])

    xx = np.linspace(0, 1, len(mu_path))
    yy = np.linspace(1, 2, len(tau_path))

    x_all = np.r_[xx, yy[1:]]
    r_all = np.r_[self_r, repair_r[1:]]

    radius_normalized = R_B / R_0

    ax.fill_between(
        x_all,
        radius_normalized,
        r_all,
        where=r_all >= radius_normalized,
        color=STABLE,
        alpha=0.085,
        interpolate=True,
        linewidth=0
    )

    ax.fill_between(
        x_all,
        radius_normalized,
        r_all,
        where=r_all < radius_normalized,
        color=SELF,
        alpha=0.10,
        interpolate=True,
        linewidth=0
    )

    ax.axhline(
        radius_normalized,
        color=MUTED,
        lw=1,
        ls=(0, (4, 3))
    )

    ax.axvline(
        1,
        color=GRID,
        lw=0.8,
        zorder=0
    )

    ax.plot(
        xx, self_r,
        color=SELF,
        lw=2.5,
        zorder=3
    )

    ax.plot(
        yy, repair_r,
        color=INTER,
        lw=2.5,
        zorder=3
    )

    for x, y, color in (
        (0, 1, INK),
        (1, self_r[-1], SELF),
        (2, repair_r[-1], INTER)
    ):

        ax.scatter(
            x, y,
            color=color,
            edgecolor=BG,
            s=26,
            lw=1.0,
            zorder=5,
            clip_on=False
        )

    ax.text(
        0.035, 1.070,
        "Stable",
        fontsize=10.5,
        color=STABLE
    )

    ax.text(
        1.975, 1.070,
        "Stable",
        ha="right",
        fontsize=10.5,
        color=STABLE
    )

    ax.text(
        1.0, radius_normalized + 0.060,
        "Unstable",
        ha="center",
        fontsize=10.5,
        color=SELF
    )

    ax.text(
        1.98, radius_normalized + 0.055,
        r"$r_B/R_0$",
        ha="right",
        fontsize=10,
        color=MUTED
    )

    ax.set(
        xlim=(-0.06, 2.06),
        ylim=(0, 1.21),
        yticks=(0, 0.5, 1),
        xticks=(0, 1, 2),
        xticklabels=("A", "B", "C")
    )

    ax.set_yticklabels(["0", "0.5", "1"])

    ax.set_ylabel(
        r"$R/R_0$",
        fontsize=11.5,
        labelpad=4
    )

    ax.tick_params(
        axis="both",
        labelsize=10,
        length=3,
        width=0.7
    )

    ax.spines[["top", "right"]].set_visible(False)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    for label, color in zip(
        ax.get_xticklabels(),
        (INK, SELF, INTER)
    ):

        label.set_color(color)
        label.set_fontweight("bold")

    ax.text(
        0.5, -0.19,
        r"$\mu \uparrow$",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=11,
        color=SELF,
        clip_on=False
    )

    ax.text(
        1.5, -0.19,
        r"$\tau \uparrow$",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="center",
        fontsize=11,
        color=INTER,
        clip_on=False
    )


def main():

    validate()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "mathtext.fontset": "dejavusans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
    })

    # Increase self-delay from A to B.
    mu_path = np.expm1(
        np.linspace(0, np.log1p(MU_FIXED), 260)
    )

    # Increase interaction delay from B to C.
    tau_path = np.linspace(
        0, TAU_FINAL, 260
    )

    self_r = np.array([
        threshold(mu, 0)
        for mu in mu_path
    ]) / R_0

    repair_r = np.array([
        threshold(MU_FIXED, tau)
        for tau in tau_path
    ]) / R_0

    fig = plt.figure(
        figsize=(13.6, 6.2),
        facecolor=BG
    )

    feedback_channels(fig)

    stability_landscape(
        fig,
        mu_path,
        tau_path,
        self_r,
        repair_r
    )

    stability_path(
        fig,
        mu_path,
        tau_path,
        self_r,
        repair_r
    )

    fig.add_artist(plt.Line2D(
        [0.453, 0.453],
        [0.080, 0.958],
        transform=fig.transFigure,
        color=GRID,
        lw=0.8
    ))

    for extension in ("png", "pdf", "svg"):

        fig.savefig(
            OUT / f"figure1_delay_framework_compact.{extension}",
            dpi=300,
            facecolor=BG
        )

    plt.close(fig)

    print("Numerical checks passed.")

    for label, mu, tau in (
        ("A", 0, 0),
        ("B", MU_FIXED, 0),
        ("C", MU_FIXED, TAU_FINAL)
    ):

        R, omega = threshold(
            mu, tau,
            return_frequency=True
        )

        state = "stable" if R > R_B else "unstable"

        print(
            f"{label}: "
            f"mu={mu:g}, "
            f"tau={tau:g}, "
            f"R={R:.9f}, "
            f"omega_crit={omega:.9f}, "
            f"{state}"
        )


if __name__ == "__main__":
    main()
