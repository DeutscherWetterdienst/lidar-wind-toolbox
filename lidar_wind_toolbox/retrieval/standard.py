"""Compatibility adapter for the standard VAD retrieval."""

import datetime

import xarray as xr

from lidar_wind_toolbox.domain.calculation import retrieve_array
from lidar_wind_toolbox.domain.models import RetrievalMethod, RetrievalParameters
from lidar_wind_toolbox.retrieval.xarray_adapter import halo_scan, result_to_xarray


def lvl2vad_standard(
    ds_tmp: xr.Dataset,
    start_datetime: datetime.datetime,
    end_datetime: datetime.datetime,
    confDict: dict[str, str],
) -> xr.Dataset:
    """Run standard VAD using the NumPy retrieval core."""
    range_gate_length = int(confDict["RANGE_GATE_LENGTH"])
    scan = halo_scan(ds_tmp, range_gate_length)
    parameters = RetrievalParameters.from_legacy_config(confDict, scan.radial_velocity.shape[1])
    result = retrieve_array(
        scan, parameters, start_datetime, end_datetime, RetrievalMethod.STANDARD_VAD
    )
    return result_to_xarray(result, confDict)
