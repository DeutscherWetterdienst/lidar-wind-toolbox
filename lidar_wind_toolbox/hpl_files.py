#!/usr/bin/env python
# -*- coding: utf-8 -*-

import datetime
from pathlib import Path

import numpy as np

from lidar_wind_toolbox.domain.merging.level_1 import combine_lvl1_to_ds
from lidar_wind_toolbox.readers.file_discovery import sort_scan_files


class hpl_files(object):
    file_paths = []
    time = []

    def __init__(self, name, time):
        self.file_paths = name
        self.time = time

    @staticmethod
    def make_file_list(
        date_chosen: datetime.datetime, confDict: dict[str, str], url: str | Path
    ) -> "hpl_files":
        path = (
            Path(url)
            / date_chosen.strftime("%Y")
            / date_chosen.strftime("%Y%m")
            / date_chosen.strftime("%Y%m%d")
        )
        if confDict["SYSTEM"] == "halo":
            scan_type = confDict["SCAN_TYPE"]
            mylist = list(path.glob("**/" + scan_type + "*.hpl"))

        elif confDict["SYSTEM"] == "windcube":
            scan_type = confDict["SCAN_TYPE"].lower().split("_")[0]
            l_rg = "*" + confDict["RANGE_GATE_LENGTH"] + "m"
            if (
                abs(
                    (
                        date_chosen
                        - datetime.datetime(date_chosen.year, date_chosen.month, date_chosen.day)
                    ).total_seconds()
                )
                > 0
            ):
                mylist = list(
                    path.glob(
                        "**/*" + date_chosen.strftime("%Y-%m-%d_%H*") + scan_type + l_rg + "*.nc"
                    )
                )
            else:
                mylist = list(path.glob("**/*" + scan_type + l_rg + "*.nc"))

            if "TP".lower() in confDict["SCAN_TYPE"].lower():
                mylist = list(filter(lambda k: "TP" in k.stem, mylist))
            else:
                mylist = list(filter(lambda k: "TP" not in k.stem, mylist))

        return hpl_files.filelist_to_hpl_files(mylist, confDict["SYSTEM"])

    @staticmethod
    def filelist_to_hpl_files(
        files: list[Path] | list[Path | str], inst_type: str, base_filename: str | None = None
    ) -> "hpl_files":
        files_sorted, file_times = sort_scan_files(files, inst_type, base_filename)
        return hpl_files(files_sorted, file_times)

    @staticmethod
    def combine_lvl1(
        hpl_list: "hpl_files",
        confDict: dict[str, str],
        date_chosen: datetime.datetime,
        time_chosen: datetime.datetime | None = None,
    ) -> Path:
        print(hpl_list.time)
        print(time_chosen)

        ds = combine_lvl1_to_ds(
            [path.read_bytes() for path in hpl_list.file_paths],
            confDict,
            None,
            None,
            date_chosen,
            time_chosen,
        )

        if time_chosen is not None:
            path = Path(confDict["NC_L1_PATH"])
            path.mkdir(parents=True, exist_ok=True)
            # use time of start of processing
            path = path / Path(
                confDict["NC_L1_BASENAME"]
                + "v"
                + confDict["VERSION"]
                + "_"
                + time_chosen.strftime("%Y%m%d%H%M")
                + ".nc"
            )
        else:
            path = Path(
                confDict["NC_L1_PATH"]
                + "/"
                + date_chosen.strftime("%Y")
                + "/"
                + date_chosen.strftime("%Y%m")
            )
            path.mkdir(parents=True, exist_ok=True)
            # use daily processing
            path = path / Path(
                confDict["NC_L1_BASENAME"]
                + "v"
                + confDict["VERSION"]
                + "_"
                + date_chosen.strftime("%Y%m%d")
                + ".nc"
            )

        # compress variables
        comp = dict(zlib=True, complevel=9)
        encoding = {var: comp for var in np.hstack([ds.data_vars, ds.coords])}

        try:
            ds.to_netcdf(path, encoding=encoding)
        except RuntimeError:
            print("CRITICAL - writing NetCDF file failed, re-trying without timestamps")
            for ts in ["timestamp", "timestamp_local"]:
                ds = ds.drop_vars(ts)
                encoding.pop(ts)
            ds.to_netcdf(path, encoding=encoding)
        ds.close()
        return path
