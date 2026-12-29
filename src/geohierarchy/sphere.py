"""Distances between points anywhere on the Earth, in metres, without choosing a projection.

A map in degrees needs the latitude of the area to turn longitudes into metres, and one latitude does not fit a country (Spain spans 27 to 44 degrees). Points on a sphere have no such choice: the
straight line between two of them differs from the distance along the ground by less than 1 mm at 10 km and 0.1 % at 1,000 km.
"""
from __future__ import annotations

import numpy as np

EARTH_M = 6_371_008.8   # mean radius


def sphere_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """``(n, 3)`` coordinates in metres of points given in degrees, for ``scipy.spatial.cKDTree`` or any straight-line distance.

    Args:
        lat: Latitudes (degrees).
        lon: Longitudes (degrees).
    """
    a, b = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return EARTH_M * np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
