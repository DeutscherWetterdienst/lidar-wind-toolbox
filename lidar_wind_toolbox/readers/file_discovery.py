import datetime
import re
from pathlib import Path

import numpy as np


def try_date(text: str) -> datetime.datetime:
    for fmt in ("%Y%m%dT%H", "%Y%m%dT%H%M%S"):
        try:
            return datetime.datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError("no valid date format found")


def sort_scan_files(
    files: list[Path] | list[Path | str], instrument: str, base_filename: str | None = None
) -> tuple[list[Path], np.ndarray]:
    """Deduplicate and sort Halo or WindCube filenames by their encoded time."""
    paths = list(set(Path(file) for file in files))
    if base_filename is not None:
        if not isinstance(base_filename, str):
            raise ValueError("type of input argument 'base_filename' must be string or None")
        if paths[0].name[len(base_filename)] == "_":
            raise ValueError(
                "input argument 'base_filename' must also contain the tailing fileparts separator _"
            )
        basename_parts = len(base_filename.split("_")) - 1
    else:
        basename_parts = None

    if instrument.lower() == "halo":
        date_parts = slice(2 if basename_parts is None else basename_parts, None)
    elif instrument.lower() == "windcube":
        start = 1 if basename_parts is None else basename_parts
        date_parts = slice(start, start + 2)
    else:
        raise ValueError(
            f"allowed values for inst_type are 'halo' and 'windcube' but found this: {instrument}"
        )

    times = [
        try_date("T".join(re.sub("-", "", path.stem).split("_")[date_parts])) for path in paths
    ]
    time_array = np.asarray(times, dtype=object)
    order = np.argsort(time_array).astype(int)
    return [paths[index] for index in order], np.sort(time_array)
