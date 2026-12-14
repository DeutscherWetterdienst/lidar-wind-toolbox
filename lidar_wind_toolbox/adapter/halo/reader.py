import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from lidar_wind_toolbox.adapter.common import (
    NormalizedRadialData,
    build_normalized_radial_dataset,
)
from lidar_wind_toolbox.adapter.halo.streamline_parser import get_time_for_dataset
from lidar_wind_toolbox.domain.constants import SPEED_OF_LIGHT
from lidar_wind_toolbox.retrieval.uncertainty import calc_sigma_single


@dataclass(frozen=True)
class HaloReaderSettings:
    range_gate_length: float
    pulse_duration_s: float
    pulses_per_direction: int
    pulse_repetition_frequency_hz: float
    fft_points: int
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    wavelength_m: float
    overlapping_gates: bool = False
    points_per_gate: int | None = None


def read_halo(file_content: bytes, confDict: dict[str, str]) -> xr.Dataset:
    """Legacy configuration adapter for the Halo reader."""
    settings = HaloReaderSettings(
        range_gate_length=float(confDict["RANGE_GATE_LENGTH"]),
        pulse_duration_s=float(confDict["PULS_DURATION"]),
        pulses_per_direction=int(confDict["PULSES_PER_DIRECTION"]),
        pulse_repetition_frequency_hz=float(confDict["PULS_REPETITION_FREQ"]),
        fft_points=int(confDict["FFT_POINTS"]),
        latitude_deg=float(confDict["SYSTEM_LATITUDE"]),
        longitude_deg=float(confDict["SYSTEM_LONGITUDE"]),
        altitude_m=float(confDict["SYSTEM_ALTITUDE"]),
        wavelength_m=float(confDict["SYSTEM_WAVELENGTH"]),
        overlapping_gates=bool(int(confDict.get("OVERLAPPING_GATES", "0"))),
        points_per_gate=(
            int(confDict["NUMBER_OF_GATE_POINTS"]) if "NUMBER_OF_GATE_POINTS" in confDict else None
        ),
    )
    return read_halo_typed(file_content, settings)


def read_halo_typed(file_content: bytes, settings: HaloReaderSettings) -> xr.Dataset:
    infile = file_content.decode("utf-8")

    header_info = True
    mheader: dict[str, str] = {}
    for line in infile.splitlines():
        if line.startswith("****"):
            header_info = False
            ## Adjust header in order to extract data formats more easily
            ## 1st for 'Data line 1' , i.e. time of beam etc.
            tmp = [x.split() for x in mheader["Data line 1"].split("  ")]
            if len(tmp) > 3:
                tmp.append(" ".join([tmp[2][2], tmp[2][3]]))
                tmp.append(" ".join([tmp[2][4], tmp[2][5]]))
            tmp[0] = " ".join(tmp[0])
            tmp[1] = " ".join(tmp[1])
            tmp[2] = " ".join([tmp[2][0], tmp[2][1]])
            mheader["Data line 1"] = tmp
            tmp = mheader["Data line 1 (format)"].split(",1x,")
            tmp.append(tmp[-1])
            tmp.append(tmp[-1])
            mheader["Data line 1 (format)"] = tmp
            ## Adjust header in order to extract data formats more easily
            ## 2st for 'Data line 2' , i.e. actual data
            tmp = [x.split() for x in mheader["Data line 2"].split("  ")]
            tmp[0] = " ".join(tmp[0])
            tmp[1] = " ".join(tmp[1])
            tmp[2] = " ".join(tmp[2])
            tmp[3] = " ".join(tmp[3])
            mheader["Data line 2"] = tmp
            tmp = mheader["Data line 2 (format)"].split(",1x,")
            mheader["Data line 2 (format)"] = tmp
            ## start counter for time and range gates
            counter_jj = 0
            continue  # stop the loop and continue with the next line

        tmp = hpl_switch(header_info, line)
        ## this temporary variable indicates whether the a given data line includes
        # the spectral width or not, so 2d information can be distinguished from
        # 1d information.
        indicator = len(line[:10].split())

        if header_info:
            try:
                if tmp[0][0:1] == "i":
                    tmp_tmp = {"Data line 2 (format)": tmp[0]}
                else:
                    tmp_tmp = {tmp[0]: tmp[1]}
            except Exception:
                if tmp[0][0] == "f":
                    tmp_tmp = {"Data line 1 (format)": tmp[0]}
                else:
                    tmp_tmp = {"blank": "nothing"}
            mheader.update(tmp_tmp)
        elif not header_info:
            if counter_jj == 0:
                n_o_rays = (len(infile.splitlines()) - 17) // (int(mheader["Number of gates"]) + 1)
                mbeam = np.recarray(
                    (n_o_rays,),
                    dtype=np.dtype(
                        [
                            ("time", "f8"),
                            ("azimuth", "f4"),
                            ("elevation", "f4"),
                            ("pitch", "f4"),
                            ("roll", "f4"),
                        ]
                    ),
                )
                mdata = np.recarray(
                    (n_o_rays, int(mheader["Number of gates"])),
                    dtype=np.dtype(
                        [
                            ("range gate", "i2"),
                            ("velocity", "f4"),
                            ("snrp1", "f4"),
                            ("beta", "f4"),
                            ("dels", "f4"),
                        ]
                    ),
                )
                mdata[:, :] = np.full(mdata.shape, -999.0)

            # store tmp in time array
            if indicator == 1:
                dt = np.dtype(
                    [
                        ("time", "f8"),
                        ("azimuth", "f4"),
                        ("elevation", "f4"),
                        ("pitch", "f4"),
                        ("roll", "f4"),
                    ]
                )
                if len(tmp) < 4:
                    tmp.extend(["-999"] * 2)
                if counter_jj < n_o_rays:
                    mbeam[counter_jj] = np.array(tuple(tmp), dtype=dt)
                    counter_jj = counter_jj + 1
            # store tmp in range gate array
            elif indicator == 2:
                dt = np.dtype(
                    [
                        ("range gate", "i2"),
                        ("velocity", "f4"),
                        ("snrp1", "f4"),
                        ("beta", "f4"),
                        ("dels", "f4"),
                    ]
                )
                ii_index = np.array(tmp[0], dtype=dt[0])

                if len(tmp) == 4:
                    tmp.append("-999")
                    mdata[counter_jj - 1, ii_index] = np.array(tuple(tmp), dtype=dt)
                elif len(tmp) == 5:
                    mdata[counter_jj - 1, ii_index] = np.array(tuple(tmp), dtype=dt)

    # set time information
    time_series = pd.DataFrame(mbeam)["time"]
    start_time = mheader["Start time"]

    time_ds = get_time_for_dataset(time_series, start_time)

    # calculate range in meters from range gate number, gate length
    gates = mdata["range gate"][0, :]
    if settings.overlapping_gates:
        if settings.points_per_gate is None:
            raise ValueError("points_per_gate is required for overlapping gates")
        range_values = (
            (gates / settings.points_per_gate + 0.5) * settings.range_gate_length
        ).astype("f4")
    else:
        range_values = ((gates + 0.5) * settings.range_gate_length).astype("f4")
    range_gate_half_width = (np.float32(settings.pulse_duration_s) * SPEED_OF_LIGHT / 4).astype(
        "f4"
    )
    range_bounds = np.array(
        [range_values - range_gate_half_width, range_values + range_gate_half_width]
    ).T
    gate_time_interval = (
        2 * np.array(settings.range_gate_length, dtype="f4") / SPEED_OF_LIGHT
    ).astype("f4")

    SNR_tmp = np.copy(mdata["snrp1"]) - 1
    SNR_tmp[abs(SNR_tmp) <= np.finfo(np.float32).eps] = np.finfo(np.float32).eps
    ## calculate SNR in dB
    SNR_dB = 10 * np.log10(SNR_tmp.astype(complex)).real
    ## calculate measurement uncertainty, with consensus indices
    sigma_tmp = calc_sigma_single(
        SNR_dB,
        int(mheader["Gate length (pts)"]),
        int(settings.pulses_per_direction),
        float(mheader["Gate length (pts)"]) / gate_time_interval / 2 * float(settings.wavelength_m),
        1.316,
    )

    gate_points = np.float32(mheader["Gate length (pts)"])
    number_of_gates = np.float32(mheader["Number of gates"])
    range_gate_length = np.float32(mheader["Range gate length (m)"])
    pulse_repetition_frequency = np.float32(settings.pulse_repetition_frequency_hz)
    pulses_per_direction = np.float32(settings.pulses_per_direction)
    focus_range = np.float32(mheader["Focus range"])
    velocity_resolution = np.float32(mheader["Resolution (m/s)"])
    nyquist_frequency = (gate_points / gate_time_interval / 2).astype("f4")
    nyquist_velocity = (
        gate_points / gate_time_interval / 2 * np.float32(settings.wavelength_m) / 2
    ).astype("f4")
    sampling_frequency = gate_points / gate_time_interval
    frequency_resolution = (gate_points / gate_time_interval / float(settings.fft_points)).astype(
        "f4"
    )
    zenith_values = 90 - mbeam["elevation"]

    return build_normalized_radial_dataset(
        NormalizedRadialData(
            radial_velocity=mdata["velocity"],
            radial_velocity_error=sigma_tmp.astype("f4"),
            intensity=mdata["snrp1"],
            beta=mdata["beta"],
            spectral_width=mdata["dels"],
            azimuth=mbeam["azimuth"],
            zenith=zenith_values,
            time=np.asarray(time_ds),
            time_units="seconds since 1970-01-01 00:00:00",
            range=range_values.astype("f4"),
            range_bounds=range_bounds.astype("f4"),
            lat=np.float32(settings.latitude_deg),
            lon=np.float32(settings.longitude_deg),
            altitude=np.float32(settings.altitude_m),
            wavelength=np.float32(settings.wavelength_m),
            pulse_duration=np.float32(settings.pulse_duration_s),
            number_of_fft_points=np.float32(settings.fft_points),
            number_of_range_gates=number_of_gates,
            range_gate_length=range_gate_length,
            points_per_range_gate=gate_points,
            pulse_repetition_frequency=pulse_repetition_frequency,
            pulses_per_direction=pulses_per_direction,
            focus=focus_range,
            velocity_resolution=velocity_resolution,
            nyquist_frequency=nyquist_frequency,
            nyquist_velocity=nyquist_velocity,
            sampling_frequency=sampling_frequency,
            frequency_resolution=frequency_resolution,
            gate_time_interval=gate_time_interval,
        )
    )


def split_header(string: str) -> list[str]:
    return [x.strip() for x in re.split(r"[:=\-]", re.sub("[\n\t]", "", string), 1)]


def split_data(string: str) -> list[str]:
    return re.split(r"\s+", re.sub("\n", "", string).strip())


def split_default(string: str) -> str:
    return string


def hpl_switch(case: bool, string: str) -> list[str] | str:
    return {True: split_header(string), False: split_data(string)}.get(case, split_default(string))
