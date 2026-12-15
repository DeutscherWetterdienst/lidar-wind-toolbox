"""Compatibility alias for :mod:`lidar_wind_toolbox.stare.calculation`."""

import sys

from lidar_wind_toolbox.stare import calculation as _module

sys.modules[__name__] = _module
