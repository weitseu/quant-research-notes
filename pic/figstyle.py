"""Shared style of the figures: the fonts of the notes and one palette.

Text is typeset by LaTeX with the same Palatino fonts as qr.tex. The four
colors stay distinguishable under the common forms of color blindness, and
every curve also has its own line style or marker.
"""
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent

NAVY = "#24508F"
CRIMSON = "#A62F3F"
TEAL = "#2A9D8F"
AMBER = "#C97B12"
SLATE = "#4A5568"
INK = "#2D3440"      # annotations

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}"
                           r"\usepackage{newpxtext}\usepackage[varg,bigdelims]{newpxmath}",
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
