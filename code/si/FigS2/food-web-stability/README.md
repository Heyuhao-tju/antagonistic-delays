# Stability of four food webs with exponential delays

[Figure (PDF)](figures/four_food_webs.pdf) · [Stability by food web and stage](results/stability_summary.csv) · [Eigenvalues and characteristic roots](results/eigenvalues.csv) · [中文说明](#中文说明)

This example compares three delay settings for four food webs. In each column of the figure, the largest real part of the scaled characteristic roots is negative, positive, then negative. The comparison covers the three settings shown.

## Quick start

Extract the entire project into a writable folder. Keep `data/` and `scripts/` together inside it. All paths below are relative to the folder containing this README.

**To rebuild the four full Jacobians**, open [scripts/export_four_jacobians.R](scripts/export_four_jacobians.R) in RStudio and click **Source** once. This uses the bundled node and flux tables and only the standard R installation. The script writes four `J_*.csv` files to `rebuilt/data/` inside this project and returns the named list `food_web_J` to the session. For example, run `View(food_web_J$afon_bidno)` to inspect the first matrix. The equivalent terminal command is

```sh
Rscript --vanilla scripts/export_four_jacobians.R
```

The script resolves the project location from its own saved file. The default run works offline, leaves the working directory unchanged and preserves the supplied `data/J_*.csv` files. Repeating it refreshes the same four files in `rebuilt/data/`.

**To plot from the rebuilt matrices**, run the following commands from the project root. Results go into `rebuilt/results/` and `rebuilt/figures/`.

```sh
python -m pip install -r requirements.txt
python scripts/four_food_web_spectra.py --input-dir rebuilt/data --output-dir rebuilt
```

## Reproduce the figure and tables directly from the supplied matrices

Run these commands from the project root in a Python environment. We tested Python 3.10.11 with the versions pinned in [requirements.txt](requirements.txt). The four full Jacobians are included, so this step needs no R installation or external input data.

```sh
python -m pip install -r requirements.txt
python scripts/four_food_web_spectra.py
```

The [Python script](scripts/four_food_web_spectra.py) replaces the two CSV files in `results/` and the PDF in `figures/`. To compare a new run with the supplied files, use `python scripts/four_food_web_spectra.py --output-dir check`. This writes into `check/results/` and `check/figures/`.

## Inputs and model

Each CSV contains the full Jacobian $J$ with identical row and column labels. Hold the listed nodes fixed by setting their perturbations to zero. Restrict both axes to the remaining $N$ nodes and set all diagonal entries to zero to obtain the interaction matrix $B$.

| Food web and full matrix | Size of $J$ | $N$ | Fixed nodes | $T=d_A\tau$ in row 3 |
| --- | ---: | ---: | --- | ---: |
| [Afon Bidno](data/J_afon_bidno.csv) | 33 × 33 | 31 | CPOM, FPOM | 13 |
| [Bridge Brook Lake](data/J_bridge_brook_lake.csv) | 73 × 73 | 72 | benthic detritus | 180 |
| [SEW09](data/J_sew09.csv) | 80 × 80 | 75 | bacteria, dead.organic.matter, saphrophytes, leaf.litter, mykorrhiza | 280 |
| [F1P3](data/J_f1p3.csv) | 47 × 47 | 47 | None | 360 |

For Bridge Brook Lake, flux and biomass use different volume units. The script divides $B$ by $10^6$ before computing its spectrum. This also divides $d_A$ by $10^6$, leaving $B/d_A$ unchanged. The supplied lake matrix retains its original units.

The food-web data determine the off-diagonal interactions. The self-regulation and delay parameters below are choices for this model. For each web, set

$$
\alpha_B=\max_{b\in\operatorname{spec}(B)}\operatorname{Re}b,\qquad
D=-3d_A,\qquad d_A-D=2\alpha_B,\qquad d_A=\alpha_B/2.
$$

Write $m=d_A\mu$, $t=d_A\tau$, $\beta=b/d_A$ and $z=\lambda/d_A$. Both delay kernels are exponential. For each eigenvalue $b$ of $B$, solve

$$
z+1+\frac{3}{1+mz}-\frac{\beta}{1+tz}=0.
$$

| Figure row | Spectrum in the CSV files | $(m,t)$ | Roots per mode |
| --- | --- | --- | --- |
| 1 | `no_delay` | $(0,0)$ | One |
| 2 | `self_delay_only` | $(3,0)$ | Two |
| 3 | `both_delays` | $(3,T)$ | Three for a nonzero mode, two for a zero mode |

For $|\beta|<10^{-10}$ the solver sets $\beta=0$ and omits the interaction term. Clearing its denominator would introduce the spurious value $-1/t$ in row 3. The solver keeps repeated characteristic roots. Coincident roots can appear as a single point.

## Check the results

[The detailed table](results/eigenvalues.csv) has 1,472 rows of data. It contains 225 coupling eigenvalues and 1,247 characteristic roots. Each row gives `food_web`, `spectrum`, `scale`, `index`, `real` and `imaginary`.

- `coupling_B` with scale `original` gives $b$ after any volume conversion and before division by $d_A$. These entries supply the modes for the calculation.
- The three stage spectra use `lambda_over_d_A`. Plot `real` against `imaginary` as horizontal and vertical coordinates, respectively. Blue denotes a negative real part and red a positive one. Rings identify the rightmost roots in rows 2 and 3.
- `index` starts at 1 in each web and spectrum. Roots follow the coupling-mode order, grouped according to the table above. Numerical libraries can return modes in different orders. Compare spectra as sets with multiplicity.

[The summary](results/stability_summary.csv) has one row per web and stage. Group the detailed table by `food_web` and stage `spectrum`, then take the largest `real` in each group. This gives the dimensionless spectral abscissa $s=\max\operatorname{Re}(\lambda/d_A)$ across **all** valid roots. The dimensional value is $d_A s$.

| Summary fields | Definition |
| --- | --- |
| `N`, `alpha_B`, `d_A` | Dynamic node count, spectral abscissa of $B$, and the positive scaling rate |
| `D_over_d_A`, `d_A_mu`, `d_A_tau` | Self-regulation ratio and the two scaled mean delays |
| `n_roots`, `n_unstable` | Total number of roots and number with positive real part, counting multiplicity |
| `s`, `stability` | `Stable` for $s<0$, `Unstable` for $s>0$, `Boundary` for $s=0$ |

For a quick numerical check, the values of $s$ rounded to eight decimal places are

| Food web | No delays | Self-delay only | Both delays |
| --- | ---: | ---: | ---: |
| Afon Bidno | −2.00000000 | 0.33333333 | −0.04187126 |
| Bridge Brook Lake | −2.00000000 | 0.33333333 | −0.00279336 |
| SEW09 | −2.00000000 | 0.33333333 | −0.00179213 |
| F1P3 | −2.00000000 | 0.99997275 | −0.00277778 |

## How the R script builds each Jacobian

The two derived input tables come from the four sites in [Barnes et al.](https://doi.org/10.1038/s41586-026-10710-5). The optional procedure below regenerates them from the authors' site data and correction scripts.

- [nodes.csv](data/inputs/nodes.csv) gives the within-web node ID, label, biomass $M_j$, efficiency $e_j$ and metabolic type. Labels retain the source spelling and whitespace.
- [fluxes.csv](data/inputs/fluxes.csv) gives the nonzero energy flux $F_{ij}$ from resource $i$ to consumer $j$. The pair of node IDs is local to each web. Unlisted links have zero flux.

For $i\ne j$ the prey-level assimilation model gives

$$
J_{ij}=\frac{e_j F_{ji}-F_{ij}}{M_j}.
$$

For animal nodes, $J_{jj}=(e_j-1)F_{jj}/M_j$. Plant diagonals are zero. Detritus diagonals equal $\sum_k F_{jk}/M_j$. The R calculation uses the complete node set. Python selects dynamic nodes and sets the diagonal to zero only when constructing $B$.

## Optional upstream step using the authors' original data

The food webs come from [Barnes et al.](https://doi.org/10.1038/s41586-026-10710-5) and their [data and code archive](https://doi.org/10.5281/zenodo.20130985). Download and extract the [specific revision of the source repository](https://codeload.github.com/ecodivlab/BEF-in-Food-Webs/zip/059bb96327d7ff75632988ad7dc1abb88227f2b1) used for this calculation. The source archive is separate from this package.

When given the original data directory, the same R script runs selected calculations from the four FuSED correction scripts. Use the trusted snapshot linked above. This mode checks total flux and the largest real part of the eigenvalues of the full $J$ against the authors' summary tables. It also checks the matrix entry by entry against `fluxweb::create.jacob` with prey-level efficiencies.

We tested R 4.6.2 with `fluxweb` 2.0.1 and `igraph` 2.3.4. Install these packages if needed. Replace `path/to/BEF-in-Food-Webs` with the directory containing `Food_web_functions.r`, `UKstreams`, `Lakes`, `Biodiversity Exploratories` and `Intertidalrockpools`.

```sh
Rscript -e "install.packages(c('fluxweb','igraph'), repos='https://cloud.r-project.org')"
Rscript --vanilla scripts/export_four_jacobians.R "path/to/BEF-in-Food-Webs" upstream/data
python scripts/four_food_web_spectra.py --input-dir upstream/data --output-dir upstream
```

The second argument sets the output directory for this optional run. Here the script exports the derived tables under `upstream/data/inputs/` and the full matrices under `upstream/data/`. The comparison leaves the bundled files and the offline run intact.

## 中文说明

**重建矩阵只需一个 R 文件。** 完整解压后，用 RStudio 打开 [scripts/export_four_jacobians.R](scripts/export_four_jacobians.R)，点击 **Source**。无需设置工作目录、下载数据或安装额外 R 包。脚本从包内 `data/inputs/` 读取节点属性和能量通量，计算四份完整雅可比矩阵，写到本项目的 `rebuilt/data/`。重复运行会更新这四份结果，保留 `data/` 中随包提供的矩阵。可在控制台输入 `View(food_web_J$afon_bidno)` 查看第一份矩阵。

**使用重建的矩阵画图**时，在包含本说明的文件夹打开终端，运行以下命令。

```sh
python -m pip install -r requirements.txt
python scripts/four_food_web_spectra.py --input-dir rebuilt/data --output-dir rebuilt
```

结果保存在 `rebuilt/results/` 和 `rebuilt/figures/`。只想从现成矩阵画图时，可以跳过 R，运行 `python scripts/four_food_web_spectra.py --output-dir check`。若要从原作者的食物网资料重新估算能量通量，按上方可选步骤给同一 R 脚本传入作者资料目录和输出目录。仅该步骤需要外部资料、fluxweb 和 igraph。

- 四列依次为 Afon Bidno、Bridge Brook Lake、SEW09、F1P3。统一设 $D/d_A=-3$。三行依次为无时滞、仅自时滞和双时滞。后两行取 $d_A\mu=3$，第三行的 $d_A\tau$ 依次为 13、180、280、360。
- 读取 `eigenvalues.csv` 时，先按群落和谱类型分组。`coupling_B` 记录耦合矩阵的特征值，湖泊数据已统一体积单位。其余三组记录 $z=\lambda/d_A$ 的实部与虚部，对应图中的横、纵坐标。
- `stability_summary.csv` 的每一行对应一个子图。对该子图所有特征根的 `real` 列取最大值即可复核 `s`。四个群落在这三组配置下均表现为稳定、失稳、回稳。
