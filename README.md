# Delay antagonism in complex ecosystems

This repository contains the code and data for studying how delays in self-regulation and interspecific interactions affect the stability of ecological communities. The analyses combine random matrix theory, numerical calculations of characteristic roots, and four reconstructed food webs.

[Main figures and Table 2](#main-figures-and-table-2) · [Supporting information](#supporting-information) · [Reproduction instructions](#reproduction-instructions) · [Food-web data](#food-web-data)

## Main results

1. **Antagonism.** Self-delay can destabilize a community. At fixed self-delay, increasing distributed interaction delay can restore stability. When the two delays grow in a fixed proportion, four dynamical regimes emerge. In one of them, interaction delay only partially restores the stability threshold.
2. **Reordering.** In correlated random communities, increasing interaction delay can change the ranking of community types by the coupling strength they tolerate. In the examples studied here, the ranking can reverse completely and later return to its original order.
3. **Extremality.** For circular spectra, discrete delays define the most fragile limit. Discrete interaction delay leaves the stability threshold unchanged. For $d_A\geq -D$, the threshold under discrete self-delay approaches its lower bound $d_A+D$ as self-delay grows.

## Main figures and Table 2

| Figure or table | Analysis | Code |
| --- | --- | --- |
| [Fig. 1](figures/main/Fig1.pdf) | Feedback channels, the stability landscape, and a path from stability through instability to recovery | [Fig1.py](code/main/Fig1.py) |
| [Fig. 2](figures/main/Fig2.pdf) | Exponential kernels, the four stability regimes, and the interaction delay required for recovery | [Fig2/](code/main/Fig2/) |
| [Fig. 3](figures/main/Fig3.pdf) | Changes in the stability ranking of communities with elliptic spectra | [Fig3.py](code/main/Fig3.py) |
| [Fig. 4](figures/main/Fig4.pdf) | Stability thresholds for Gamma kernels and the discrete-delay limit | [Fig4.py](code/main/Fig4.py) |
| [Fig. 5](figures/main/Fig5.pdf) | Critical curves and characteristic roots for discrete delays | [Fig5/](code/main/Fig5/) |
| Table 2 | Maximum real part of the characteristic roots along seven theoretical ellipse boundaries | [Table2.py](code/main/Table2.py) |

## Supporting information

| Figure | Analysis | Code |
| --- | --- | --- |
| [Fig. S1](figures/si/FigS1.pdf) | Phase boundaries, critical interaction delay, and the critical delay ratio | [FigS1.py](code/si/FigS1.py) |
| [Fig. S2](figures/si/FigS2.pdf) | Stability, loss of stability, and recovery in four reconstructed food webs | [FigS2/](code/si/FigS2/) |
| [Fig. S3](figures/si/FigS3.pdf) | Rightmost characteristic roots of finite random communities for seven correlation coefficients | [FigS3.py](code/si/FigS3.py) |
| [Fig. S4](figures/si/FigS4.pdf) | Phase diagram, recovery threshold, and characteristic roots for Gamma kernels of shape 2 | [FigS4/](code/si/FigS4/) |
| [Fig. S5](figures/si/FigS5.pdf) | Stability boundaries for shifted spectral disks of different radii | [FigS5.py](code/si/FigS5.py) |
| [Fig. S6](figures/si/FigS6.pdf) | Critical curves in the original and transformed coupling planes | [FigS6/](code/si/FigS6/) |
| [Fig. S7](figures/si/FigS7.pdf) | Maximum real part over the coupling circle at fixed self-delay fractions | [FigS7.py](code/si/FigS7.py) |
| [Fig. S8](figures/si/FigS8.pdf) | Onset of the decline in the stability threshold under discrete self-delay | [FigS8.py](code/si/FigS8.py) |
| [Fig. S9](figures/si/FigS9.pdf) | Stability rankings for elliptic spectra under discrete delays | [FigS9.py](code/si/FigS9.py) |

## Reproduction instructions

### Python environment

The numerical checks used Python 3.10.11. To use the same package versions, run the following command in a fresh Python environment.

```bash
python -m pip install numpy==1.26.4 scipy==1.15.3 matplotlib==3.10.6 threadpoolctl==3.6.0 Pillow==11.3.0
```

Several scripts use Matplotlib's `TkAgg` backend and open a plot window. Run them in a desktop session with Tk available. Close the window to finish the script. Some panels use Arial, so font substitution may affect label spacing.

### Run an analysis

Start from the repository root. The following commands reproduce the phase diagram and critical interaction delay curve in Fig. 2(e) and (f).

```bash
cd code/main/Fig2
python Fig2.e.py
python Fig2.f.py
```

The scripts save `phase_diagram.svg` and `critical_interaction_delay.svg` in the working directory. Run other panel scripts from their own directories as well.

For Table 2, run `python code/main/Table2.py` from the repository root. The script prints the seven rows and writes `code/main/Table2.csv`.

### Figure files

Assembled PDFs are organized under [main figures](figures/main/) and [supporting figures](figures/si/). The scripts listed below export panels or panel groups for separate assembly.

| Figure | Script layout |
| --- | --- |
| Figs. 2 and S4 | Six scripts generate panels (a) through (f) individually. The `.ghi.py` script generates (g) through (i) together. |
| Fig. 5 | [Fig5.ab.py](code/main/Fig5/Fig5.ab.py) exports two separate panels. [Fig5.c.py](code/main/Fig5/Fig5.c.py) generates the characteristic-root plot. |
| Fig. S6 | [FigS6.ab.py](code/si/FigS6/FigS6.ab.py) and [FigS6.cd.py](code/si/FigS6/FigS6.cd.py) each generate a group of panels. |

### Numerical checks

Here $\mu$ and $\tau$ denote the mean self-delay and interaction delay. For a coupling radius $r_B=1$, the following values provide a quick check of panels (a), (b), and (g)–(i).

| Quantity | Fig. 2 · Exponential | Fig. S4 · Gamma, shape 2 |
| --- | ---: | ---: |
| $d_A$ | 0.2 | 0.4 |
| $D$ | −2.0 | −1.8 |
| Critical self-delay $\mu^*$ | 0.979396 | 0.814827 |
| Critical interaction delay $\tau^*(10)$ | 7.333089 | 12.313026 |
| Final delay pair $(\mu,\tau)$ in panel (i) | (10, 10) | (10, 15) |

Both simulations recover stability in panel (i). The final delay pairs differ because $\tau=10$ exceeds the recovery threshold in Fig. 2 but falls below it in Fig. S4.

In Fig. 5(c), the theoretical circular support and the eigenvalues of a finite random matrix are distinct. The theoretical threshold is independent of discrete interaction delay. Individual eigenvalues of a finite sample can lie outside the nominal disk, so the rightmost sample root can cross the imaginary axis as $\tau$ varies.

## Food-web data

Fig. S2 uses four food webs from [Barnes et al.](https://doi.org/10.1038/s41586-026-10710-5) and their [data and code archive](https://doi.org/10.5281/zenodo.20130985).

| Food web | Habitat | Dynamic nodes |
| --- | --- | ---: |
| Afon Bidno | Stream | 31 |
| Bridge Brook Lake | Lake | 72 |
| SEW09 | Forest soil | 75 |
| F1P3 | Intertidal rock pool | 47 |

The reconstructed Jacobians supply the interspecific couplings. The self-regulation strengths and delays are model parameters. Each food web is evaluated without delays, with self-delay alone, and with both delays.

To reproduce the figure and both result tables from the supplied Jacobians, run the following commands from the repository root.

```bash
cd code/si/FigS2
python scripts/four_food_web_spectra.py --output-dir check
```

This writes the figure and tables to `check/figures/` and `check/results/`, preserving the reference files. The [reference summary](code/si/FigS2/results/stability_summary.csv) gives the largest real part for each food web and delay setting.

To rebuild the Jacobians from the bundled node and flux tables, run `Rscript --vanilla scripts/export_four_jacobians.R` from `code/si/FigS2/`. This step uses base R and writes to `rebuilt/data/`. The [food-web README](code/si/FigS2/README.md) describes the reconstruction, units, and optional workflow using the source archive.
