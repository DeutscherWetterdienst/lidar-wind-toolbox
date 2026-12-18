from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import cm
from matplotlib.ticker import MultipleLocator

from lidar_wind_toolbox.domain.time import normalize_utc
from lidar_wind_toolbox.stare.processing import _normalize_bound


@dataclass(frozen=True)
class StareQuicklookSettings:
    """Display limits for experimental Stare quicklooks."""

    max_height_m: float | None = None
    epsilon_min: float = 1e-5
    epsilon_max: float = 1e-2
    variance_min: float = 1e-4
    variance_max: float = 1.0
    wmean_abs_max: float = 2.0

    def __post_init__(self) -> None:
        if self.max_height_m is not None and self.max_height_m <= 0:
            raise ValueError("max_height_m must be positive")
        if not 0 < self.epsilon_min < self.epsilon_max:
            raise ValueError("epsilon limits must be positive and increasing")
        if not 0 < self.variance_min < self.variance_max:
            raise ValueError("variance limits must be positive and increasing")
        if self.wmean_abs_max <= 0:
            raise ValueError("wmean_abs_max must be positive")


def _quicklook_times(ds):
    time = np.asarray(ds.time.data)
    if np.issubdtype(time.dtype, np.number):
        return pd.to_datetime(time, unit="s", origin="unix")
    return pd.to_datetime(time)


def _setup_dltoolbox_axes_style(ax):
    ax.spines["left"].set_linewidth(2)
    ax.spines["right"].set_linewidth(2)
    ax.spines["top"].set_linewidth(2)
    ax.spines["bottom"].set_linewidth(2)


def _setup_dltoolbox_time_axis(ax, date_chosen, time_delta):
    d0 = _normalize_bound(date_chosen).date()
    d = dt.datetime(d0.year, d0.month, d0.day) - dt.timedelta(hours=time_delta)
    dp1 = (
        dt.datetime(d0.year, d0.month, d0.day)
        + dt.timedelta(days=1)
        - dt.timedelta(hours=time_delta)
    )

    ax.set_xlim(d, dp1)
    ax.set_aspect("auto")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    ax.xaxis.set_major_locator(
        mdates.HourLocator(byhour=np.mod(range(0 - time_delta, 24 - time_delta, 6), 24))
    )
    ax.xaxis.set_minor_locator(
        mdates.HourLocator(byhour=np.mod(range(0 - time_delta, 24 - time_delta, 1), 24))
    )

    ax.tick_params(
        axis="both",
        labelsize=18,
        length=34,
        width=2.0,
        pad=7.78,
        which="major",
        direction="in",
        top=True,
        right=True,
    )
    ax.tick_params(
        axis="both",
        labelsize=18,
        length=23,
        width=1.0,
        which="minor",
        direction="in",
        top=True,
        right=True,
    )


def _setup_dltoolbox_height_axis(ax, height, max_height):
    hmax_raw = float(max_height) if max_height is not None else float(np.nanmax(height))
    hmax = np.round(hmax_raw, -2) + 100

    if hmax >= 6000:
        delmajor = 2000
        delnom = 4
    elif (hmax > 2000) * (hmax < 6000):
        delmajor = 1000
        delnom = 4
    else:
        delmajor = 500
        delnom = 5

    ax.yaxis.set_major_locator(MultipleLocator(delmajor))
    ax.yaxis.set_minor_locator(MultipleLocator(delmajor // delnom))
    ax.set_ylim([0, hmax])


def _plot_stare_single_panel(
    date_chosen,
    time_mean,
    height,
    Z,
    *,
    title,
    cbar_label,
    outfile,
    cmap,
    vmin,
    vmax,
    logscale=True,
    max_height=None,
    utc_offset_hours=0,
):
    fig, axes = plt.subplots(1, 1, figsize=(18, 12))
    fig.set_facecolor("w")
    ax = axes

    _setup_dltoolbox_axes_style(ax)

    X, Y = np.meshgrid(mdates.date2num(pd.to_datetime(time_mean)), height)

    if np.all(np.isnan(Z)):
        print("all input is NaN")
        print("no quicklook is saved")
        plt.close(fig)
        return None

    if logscale:
        mask = np.isnan(Z) | (Z <= 0)
        masked_Z = np.ma.masked_where(mask, Z)
        c_temp = ax.pcolormesh(
            X.T,
            Y.T,
            masked_Z,
            cmap=cmap,
            norm=mcolors.LogNorm(vmin=vmin, vmax=vmax),
        )
    else:
        mask = np.isnan(Z)
        masked_Z = np.ma.masked_where(mask, Z)
        c_temp = ax.pcolormesh(
            X.T,
            Y.T,
            masked_Z,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    cbar = fig.colorbar(c_temp, ax=ax, extend="both", pad=0.01)
    cbar.set_label(cbar_label, rotation=270, fontsize=22, labelpad=37)
    cbar.ax.tick_params(which="major", direction="out", length=14, width=2, labelsize=22)
    cbar.ax.tick_params(which="minor", direction="out", length=8, width=2, labelsize=22)

    ax.set_title(title, fontsize=22)
    ax.set_xlabel(date_chosen.strftime("%Y-%m-%d") + "\n" + "time (UTC)", fontsize=22)
    ax.set_ylabel(r"$\rm{height}\;/\;\rm{m}$", fontsize=22)

    _setup_dltoolbox_time_axis(ax, date_chosen, utc_offset_hours)
    _setup_dltoolbox_height_axis(ax, height, max_height)

    if outfile is None:
        plt.close(fig)
        return None
    print("saving stare quicklook as... \n ... " + str(outfile))
    fig.savefig(str(outfile), transparent=False, bbox_inches="tight")
    plt.close(fig)
    return str(outfile)


def write_stare_quicklooks(
    input_path: Path,
    day: dt.datetime,
    *,
    epsilon_path: Path,
    variance_path: Path,
    wmean_path: Path,
    settings: StareQuicklookSettings = StareQuicklookSettings(),
) -> dict[str, Path | None]:
    """Write experimental Stare quicklooks to explicit paths for a UTC day."""
    day = normalize_utc(day)
    with xr.open_dataset(input_path) as dataset:
        times = _quicklook_times(dataset)
        height = dataset.height.data
        plots = (
            (
                "epsilon",
                "epsilon",
                epsilon_path,
                r"$\rm{TKE\;dissipation\;rate}$",
                r"$\rm{TKE\;dissipation\;rate}\;/\;\rm{m}^{2}\,\rm{s}^{-3}$",
                cm.CMRmap,
                settings.epsilon_min,
                settings.epsilon_max,
                True,
            ),
            (
                "atmospheric_variance",
                "atmospheric_variance",
                variance_path,
                r"$\rm{atmospheric\;variance}$",
                r"$\rm{atmospheric\;variance}\;/\;\rm{m}^{2}\,\rm{s}^{-2}$",
                cm.Spectral_r,
                settings.variance_min,
                settings.variance_max,
                True,
            ),
            (
                "wmean",
                "w_mean",
                wmean_path,
                r"$\rm{mean\;vertical\;wind\;speed}$",
                r"$\rm{mean\;vertical\;wind\;speed}\;/\;\rm{m}\,\rm{s}^{-1}$",
                cm.seismic,
                -settings.wmean_abs_max,
                settings.wmean_abs_max,
                False,
            ),
        )
        result: dict[str, Path | None] = {}
        for key, variable, path, title, label, cmap, vmin, vmax, logscale in plots:
            values = np.asarray(dataset[variable].data, dtype=float)
            path.parent.mkdir(parents=True, exist_ok=True)
            output = _plot_stare_single_panel(
                day,
                times,
                height,
                values,
                title=title,
                cbar_label=label,
                outfile=path,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                logscale=logscale,
                max_height=settings.max_height_m,
            )
            result[key] = Path(output) if output is not None else None
        return result
