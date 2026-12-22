"""Day 9: map of methane sites in India by source type.

Usage:  python 10_map.py [--shp Indian_States.shp]
Needs next to this script: india_methane_sites.csv (from script 09)
Writes: india_methane_map.png (400 dpi, 7.2 in wide)

All borders come from the given shapefile of Indian states. No other border data is used.
"""
import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
SHP = "/home/spt/Documents/Devesh/Thesis/Data/Indian_states/Indian_States.shp"
# type: (label, colour, marker, size)
STYLE = {"oil_gas": ("Oil and gas", "#0072B2", "^", 17), "landfill": ("Landfill", "#D55E00", "o", 17),
         "coal": ("Coal mine", "#222222", "s", 15), "other": ("Power or sewage", "#8A4F7D", "D", 14)}
ZOOMS = [("b", "Gujarat", (71.2, 74.1, 20.9, 23.85)), ("c", "Upper Assam", (94.4, 96.3, 26.6, 27.8))]
# town: text, lon, lat, and where the text stands
NAMES = {"b": [("Ahmedabad", 72.57, 23.03, 72.95, 23.0), ("Surat", 72.83, 21.17, 73.0, 21.2)],
         "c": [("Duliajan", 95.32, 27.36, 95.62, 27.0)]}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.linewidth": 0.6, "savefig.dpi": 400})


def draw(ax, states, d, box, scale=1.0):
    ax.set_facecolor("white")
    states.plot(ax=ax, facecolor="#F2F2F0", edgecolor="#A8A8A8", linewidth=0.4, aspect=None, zorder=1)
    for t, (_, colour, marker, size) in STYLE.items():
        g = d[d.kind == t]
        ax.scatter(g.lon, g.lat, s=size * scale, c=colour, marker=marker, edgecolors="white", linewidths=0.35, zorder=3)
    x0, x1, y0, y1 = box
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}°E")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}°N")
    ax.set(xlabel="", ylabel="")
    ax.tick_params(length=2.5, width=0.6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", default=SHP)
    args = ap.parse_args()
    d = pd.read_csv(HERE / "india_methane_sites.csv")
    d["kind"] = d.type.where(d.type.isin(STYLE), "other")
    states = gpd.read_file(args.shp)
    x0, y0, x1, y1 = states.total_bounds
    if not (60 < x0 < x1 < 105 and 0 < y0 < y1 < 45):
        raise SystemExit("Shapefile is not in degrees. Send me this message.")

    fig = plt.figure(figsize=(7.2, 4.9))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[1.55, 1], wspace=0.16, hspace=0.3,
                            left=0.065, right=0.985, top=0.945, bottom=0.1)
    main = fig.add_subplot(grid[:, 0])
    draw(main, states, d, (x0 - 1, x1 + 1, y0 - 1, y1 + 1))
    main.set_title(f"a   {len(d)} methane sites in India, by source type", loc="left")
    main.set_xticks([70, 80, 90])
    main.set_yticks([10, 20, 30])
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markeredgecolor="white", markersize=6,
                          label=f"{name} ({(d.kind == t).sum()})") for t, (name, c, m, _) in STYLE.items()]
    main.legend(handles=handles, loc="upper right", frameon=False, handletextpad=0.3, borderaxespad=0.6)
    for k, (letter, name, box) in enumerate(ZOOMS):
        ax = fig.add_subplot(grid[k, 1])
        draw(ax, states, d, box, 1.5)
        ax.set_title(f"{letter}   {name}", loc="left")
        ax.locator_params(axis="x", nbins=3)
        ax.locator_params(axis="y", nbins=4)
        for text, lon, lat, tx, ty in NAMES[letter]:
            ax.annotate(text, (lon, lat), xytext=(tx, ty), va="center", fontsize=8, zorder=4,
                        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#444444", "shrinkA": 1, "shrinkB": 0})
        main.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2], fill=False, ec="#222222", lw=0.8, zorder=4))
        main.annotate(letter, (box[1], box[3]), xytext=(2, 1), textcoords="offset points", fontsize=8, fontweight="bold")
    fig.text(0.065, 0.012, "Data by Carbon Mapper®. Source types are theirs.", fontsize=7, color="#555555")
    fig.savefig(HERE / "india_methane_map.png")
    print("Saved: india_methane_map.png")
    print("Sites by type:", d.kind.value_counts().to_dict())
