"""Figures of the paper. Every function returns a matplotlib figure."""
from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ForecastData
from .model import Schedule

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA)
MARKERS = ("o", "s", "^", "D", "v")
INK, MUTED = "#191919", "#666666"
LABELS = {"load": "Electricity demand", "price": "Electricity price", "pv": "PV", "wt": "WT",
          "h2_demand": "Hydrogen demand"}


def _axes(rows: int, height: float = 2.3, width: float = 7.5, sharex: bool = True):
    fig, axes = plt.subplots(rows, 1, figsize=(width, height * rows), sharex=sharex,
                             squeeze=False, layout="constrained")
    for ax in axes[:, 0]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bbbbbb")
        ax.grid(axis="y", color="#e8e8e8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8)
    return fig, axes[:, 0]


def _title(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def plot_inputs(data: ForecastData):
    """Figs. 8-10."""
    panels = (("Electricity demand", data.load, "kW"), ("Electricity price", data.price, "$/kWh"),
              ("Hydrogen demand", data.h2_demand, "kg"), ("PV output", data.pv, "kW"),
              ("WT output", data.wt, "kW"))
    fig, axes = _axes(len(panels), 1.5)
    x = np.arange(data.horizon)
    for ax, (title, values, unit) in zip(axes, panels):
        if title == "Electricity price":
            ax.step(x, values, where="mid", color=BLUE, linewidth=2)
        else:
            ax.bar(x, values, color=BLUE, width=0.8)
        _title(ax, title, unit)
    axes[-1].set_xlabel("Hour", fontsize=8, color=MUTED)
    return fig


def plot_objectives(schedules: Mapping[str, Schedule]):
    """Fig. 11."""
    fig, axes = _axes(3, 1.6)
    names = list(schedules)
    for ax, key, title, unit in zip(axes, ("f1", "f2", "f3"),
                                    ("Operation cost", "Carbon emission", "Energy export index"),
                                    ("$", "kg CO2", "-")):
        bars = ax.bar(names, [schedules[n].objectives[key] for n in names], width=0.35, color=BLUE)
        ax.bar_label(bars, fmt="%.4g", fontsize=8, color=INK, padding=2)
        ax.axhline(0, color="#bbbbbb", linewidth=0.8)
        ax.margins(y=0.2)
        _title(ax, title, unit)
    return fig


def plot_dispatch(schedules: Mapping[str, Schedule]):
    """Fig. 12. Consumption is positive, generation is negative."""
    fig, axes = _axes(len(schedules), 2.6)
    for ax, (name, s) in zip(axes, schedules.items()):
        t = s.table
        top, bottom = np.zeros(len(t)), np.zeros(len(t))
        bess = t.bess_charge_kw - t.bess_discharge_kw
        stack = (("Load", t.load_kw, BLUE), ("Electrolyzer", t.elz_power_kw, ORANGE),
                 ("PV", -t.pv_kw, YELLOW), ("WT", -t.wt_kw, AQUA), ("BESS", bess, MAGENTA))
        for label, values, color in stack:
            v = values.to_numpy()
            ax.bar(t.index, v, bottom=np.where(v >= 0, top, bottom), width=0.85, color=color,
                   edgecolor="white", linewidth=0.8, label=label)
            top += np.clip(v, 0, None)
            bottom += np.clip(v, None, 0)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        _title(ax, name, "kW")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5,
               frameon=False, fontsize=8)
    axes[-1].set_xlabel("Hour", fontsize=8, color=MUTED)
    return fig


def plot_grid_exchange(schedules: Mapping[str, Schedule]):
    """Figs. 13 and 21."""
    fig, axes = _axes(len(schedules), 1.7)
    for ax, (name, s) in zip(axes, schedules.items()):
        t = s.table
        ax.bar(t.index, t.grid_buy_kw, color=BLUE, width=0.8, label="Bought (G2I)")
        ax.bar(t.index, -t.grid_sell_kw, color=ORANGE, width=0.8, label="Sold (I2G)")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        _title(ax, name, "kW")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False, fontsize=8)
    axes[-1].set_xlabel("Hour", fontsize=8, color=MUTED)
    return fig


def _lines(ax, frame: pd.DataFrame) -> None:
    for (name, values), color, marker in zip(frame.items(), SERIES, MARKERS):
        ax.plot(frame.index, values, color=color, marker=marker, markersize=4.5, linewidth=2,
                markeredgecolor="white", markeredgewidth=0.6, label=name)


def plot_columns(schedules: Mapping[str, Schedule], columns: Mapping[str, tuple[str, str, float]]):
    """One panel per column; ``columns`` maps column -> (title, unit, scale)."""
    fig, axes = _axes(len(columns), 2.2)
    for ax, (column, (title, unit, scale)) in zip(axes, columns.items()):
        _lines(ax, pd.DataFrame({n: s.table[column] * scale for n, s in schedules.items()}))
        _title(ax, title, unit)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3,
               frameon=False, fontsize=8)
    axes[-1].set_xlabel("Hour", fontsize=8, color=MUTED)
    return fig


def plot_storage(schedules: Mapping[str, Schedule]):
    """Figs. 14 and 15."""
    return plot_columns(schedules, {"bess_soe": ("BESS state of energy", "%", 100),
                                    "hss_soe": ("HSS state of energy", "%", 100)})


def plot_electrolyzer(schedules: Mapping[str, Schedule], electrode_area: float):
    """Electrolyzer results of Figs. 17 and 18."""
    return plot_columns(schedules, {
        "elz_current_a": ("Current density", "A/m2", 1 / electrode_area),
        "elz_cell_voltage_v": ("Cell voltage", "V", 1),
        "h2_produced_kg": ("Hydrogen production", "kg", 1),
    })


def plot_horizons(table: pd.DataFrame, ylabel: str = "Robustness horizon"):
    """Fig. 20, from the output of ``IGDTStrategy.sensitivity``."""
    fig, (ax,) = _axes(1, 3.6)
    _lines(ax, table.drop(columns="cost_limit").rename(columns=LABELS))
    _title(ax, ylabel, "alpha")
    ax.set_xlabel("Deviation factor", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    return fig
