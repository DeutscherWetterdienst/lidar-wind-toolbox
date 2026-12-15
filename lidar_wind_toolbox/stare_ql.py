"""Compatibility alias for :mod:`lidar_wind_toolbox.stare.quicklooks`."""

import sys

from lidar_wind_toolbox.stare import quicklooks as _module

sys.modules[__name__] = _module
