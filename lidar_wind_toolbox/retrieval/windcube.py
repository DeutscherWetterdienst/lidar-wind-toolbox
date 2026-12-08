"""Compatibility adapter for the WindCube DBS/VAD retrieval."""

import datetime

import xarray as xr

from lidar_wind_toolbox.domain.calculation import retrieve_array
from lidar_wind_toolbox.domain.models import RetrievalMethod, RetrievalParameters
from lidar_wind_toolbox.retrieval.xarray_adapter import result_to_xarray, windcube_scan


def lvl2wcdbs(
    ds_comb: xr.Dataset,
    start_datetime: datetime.datetime,
    end_datetime: datetime.datetime,
    confDict: dict[str, str],
) -> xr.Dataset:
    """Run WindCube retrieval using the NumPy retrieval core."""

    scan = windcube_scan(ds_comb)
    parameters = RetrievalParameters.from_legacy_config(confDict, scan.radial_velocity.shape[1])
    result = retrieve_array(
        scan, parameters, start_datetime, end_datetime, RetrievalMethod.WINDCUBE_DBS
    )
    return result_to_xarray(result, confDict)
