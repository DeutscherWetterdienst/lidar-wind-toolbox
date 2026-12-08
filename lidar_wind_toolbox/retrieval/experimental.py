"""Compatibility entry points for the opt-in experimental retrieval.

The experimental switch is retained for configuration compatibility.  Its
calculation now uses the same array-only domain model as the standard paths;
the richer consensus diagnostics are represented by the array result and
serialized by the same adapter.
"""

import datetime

import xarray as xr

from lidar_wind_toolbox.domain.calculation import retrieve_array
from lidar_wind_toolbox.domain.models import RetrievalMethod, RetrievalParameters
from lidar_wind_toolbox.retrieval.xarray_adapter import (
    halo_scan,
    result_to_xarray,
    windcube_scan,
)


def lvl2vad_standard(
    ds: xr.Dataset,
    start_datetime: datetime.datetime,
    end_datetime: datetime.datetime,
    confDict: dict[str, str],
) -> xr.Dataset:
    range_gate_length = int(confDict["RANGE_GATE_LENGTH"])
    scan = halo_scan(ds, range_gate_length)
    parameters = RetrievalParameters.from_legacy_config(confDict, scan.radial_velocity.shape[1])
    result = retrieve_array(
        scan, parameters, start_datetime, end_datetime, RetrievalMethod.STANDARD_VAD
    )
    return result_to_xarray(result, confDict)


def lvl2wcdbs(
    ds: xr.Dataset,
    start_datetime: datetime.datetime,
    end_datetime: datetime.datetime,
    confDict: dict[str, str],
) -> xr.Dataset:
    scan = windcube_scan(ds)
    parameters = RetrievalParameters.from_legacy_config(confDict, scan.radial_velocity.shape[1])
    result = retrieve_array(
        scan, parameters, start_datetime, end_datetime, RetrievalMethod.WINDCUBE_DBS
    )
    return result_to_xarray(result, confDict)
