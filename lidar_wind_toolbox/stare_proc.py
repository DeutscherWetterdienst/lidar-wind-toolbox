"""Compatibility alias for :mod:`lidar_wind_toolbox.stare.processing`."""

import sys

from lidar_wind_toolbox.stare import processing as _module

sys.modules[__name__] = _module
