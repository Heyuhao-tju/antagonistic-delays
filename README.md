# Antagonistic delays in complex ecosystems: self-delay destroys, interaction delay repairs

This repository contains the code and data for the paper. The scripts are organized by figure and panel number in [code/main](code/main/) (Figs. 1–5 and Table 2) and [code/si](code/si/) (Figs. S1–S9). The figures and individual panels are available in [Figures](Figures/).

## Requirements

We used Python 3.10. Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Some plotting scripts use Matplotlib's `TkAgg` backend and require Tk and a graphical display.

## Usage

The following example generates Table 2 and panels (e) and (f) of Fig. 2. Start in the repository root.

```bash
python code/main/Table2.py
cd code/main/Fig2
python Fig2.e.py
python Fig2.f.py
```

For Fig. S2, the [Python script](code/si/FigS2/food-web-stability/scripts/four_food_web_spectra.py) uses four [Jacobian matrices](code/si/FigS2/food-web-stability/data/) reconstructed from the food-web data of [Barnes et al.](https://doi.org/10.1038/s41586-026-10710-5). R is needed only to [rebuild the matrices](code/si/FigS2/food-web-stability/scripts/export_four_jacobians.R) from the supplied node and energy flux tables.
