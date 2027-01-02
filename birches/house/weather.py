"""Hourly weather at a house.

Typical usage example:

  site = Site.from_weather(hours, latitude=44.32, longitude=-69.8)
"""

import math
from typing import NamedTuple

import numpy as np
import pandas as pd
import pvlib

from birches.common import psychrometrics
from birches.common.units import (
    ATMOSPHERE_PSI,
    CELSIUS_TO_KELVIN,
    M_PER_S_PER_MPH,
    PA_PER_PSI,
    celsius_to_fahrenheit,
    fahrenheit_to_celsius,
    fahrenheit_to_kelvin,
)

# Typical winter day in Maine, for steady heat loss.
OUTDOOR_TEMP_F = 25.0
WIND_MPH = 7.0

_ATMOSPHERE_KPA = ATMOSPHERE_PSI * PA_PER_PSI / 1000
# Ratio of the molecular weights of water and dry air.
_VAPOR_TO_AIR_MASS = 0.622
# Lower limit on humidity, because completely dry air has no dew point.
_LEAST_VAPOR_PSI = 1 / PA_PER_PSI

# Columns required by Site.from_weather().
WEATHER_COLUMNS = ("outdoor_temp_f", "wind_mph", "relative_humidity_percent", "cloud_share")
SUN_COLUMNS = ("GHI (W/m^2)", "DNI (W/m^2)", "DHI (W/m^2)")


class Site(NamedTuple):
    """The weather and location of a house, in the format OCHRE reads.

    Attributes:
        weather: Hourly weather in metric units, with OCHRE's column names and a UTC index.
        location: Latitude, longitude, and the climate averages OCHRE uses for air films.
    """

    weather: pd.DataFrame
    location: dict

    @classmethod
    def from_weather(cls, hours: pd.DataFrame, latitude: float, longitude: float) -> "Site":
        """Creates a site from hourly weather observations.

        Few weather stations measure sunlight, so it is estimated from cloud cover if you don't provide it. Global
        sunlight follows Kasten and Czeplak, the split into direct and diffuse light follows Erbs, and the sky
        temperature follows EnergyPlus.

        Args:
            hours (pd.DataFrame): Hourly weather, indexed by the start of each hour. Required columns are
                outdoor_temp_f, wind_mph, relative_humidity_percent and cloud_share, the fraction of the sky covered by
                clouds. If you have measured sunlight, add sun_global_w_per_m2, sun_direct_w_per_m2 and
                sun_diffuse_w_per_m2. Times without a time zone are read as UTC. Use at least a year of data if you can,
                because the ground temperature is computed from the seasons.
            latitude (float): Latitude in degrees.
            longitude (float): Longitude in degrees.

        Returns:
            Site: The weather and location.

        Raises:
            ValueError: The index is not a pandas DatetimeIndex, or its times are not exactly one hour apart.
        """
        hours = _convert_to_utc_hours(hours)
        table = hours[list(WEATHER_COLUMNS)].interpolate(limit_direction="both")
        temp_c = fahrenheit_to_celsius(table["outdoor_temp_f"])
        sun = pvlib.solarposition.get_solarposition(table.index + pd.Timedelta(minutes=30), latitude, longitude)
        sun.index = table.index
        clear = np.clip(910 * np.sin(np.radians(sun["apparent_elevation"])) - 30, 0, None)
        if "sun_global_w_per_m2" in hours:
            global_w = hours["sun_global_w_per_m2"]
            split = {"dni": hours["sun_direct_w_per_m2"], "dhi": hours["sun_diffuse_w_per_m2"]}
        else:
            global_w = clear * (1 - 0.75 * table["cloud_share"] ** 3.4)
            split = pvlib.irradiance.erbs(global_w, sun["zenith"], table.index)

        saturation_psi = psychrometrics.compute_saturation_pressure(table["outdoor_temp_f"])
        vapor_psi = table["relative_humidity_percent"] / 100 * saturation_psi
        dew_point_f = psychrometrics.compute_dew_point(np.maximum(vapor_psi, _LEAST_VAPOR_PSI))
        tenths = 10 * table["cloud_share"]
        cloudiness = 1 + 0.0224 * tenths - 0.0035 * tenths**2 + 0.00028 * tenths**3
        emissivity = (0.787 + 0.764 * np.log(fahrenheit_to_kelvin(dew_point_f) / CELSIUS_TO_KELVIN)) * cloudiness

        weather = pd.DataFrame(
            {
                "Ambient Dry Bulb (C)": temp_c,
                "Ambient Humidity Ratio (-)": _VAPOR_TO_AIR_MASS * vapor_psi / (ATMOSPHERE_PSI - vapor_psi),
                "Ambient Pressure (kPa)": _ATMOSPHERE_KPA,
                "Wind Speed (m/s)": table["wind_mph"] * M_PER_S_PER_MPH,
                "Sky Temperature (C)": emissivity.clip(upper=1) ** 0.25 * (temp_c + CELSIUS_TO_KELVIN)
                - CELSIUS_TO_KELVIN,
                "GHI (W/m^2)": global_w,
                "DNI (W/m^2)": split["dni"],
                "DHI (W/m^2)": split["dhi"],
                "Ground Temperature (C)": fahrenheit_to_celsius(_compute_ground_temp_f(table["outdoor_temp_f"])),
            }
        )
        return cls(weather, _create_location(weather, latitude, longitude))

    @classmethod
    def from_constant_weather(cls, outdoor_temp_f: float, wind_mph: float = WIND_MPH, hour_count: int = 500) -> "Site":
        """Creates a site with constant weather and no sun. The ground and sky are at the outdoor temperature.

        Args:
            outdoor_temp_f (float): Outdoor temperature.
            wind_mph (float): Wind speed.
            hour_count (int): Number of hours.

        Returns:
            Site: The weather and location.
        """
        temp_c = fahrenheit_to_celsius(outdoor_temp_f)
        values = {
            "Ambient Dry Bulb (C)": temp_c,
            "Ambient Humidity Ratio (-)": 0.002,
            "Ambient Pressure (kPa)": _ATMOSPHERE_KPA,
            "Wind Speed (m/s)": wind_mph * M_PER_S_PER_MPH,
            "Sky Temperature (C)": temp_c,
            "Ground Temperature (C)": temp_c,
        } | dict.fromkeys(SUN_COLUMNS, 0.0)
        weather = pd.DataFrame(values, index=pd.date_range("2025-01-01", periods=hour_count, freq="h", tz="UTC"))
        return cls(weather, _create_location(weather, 45.0, -70.0))

    @property
    def outdoor_temp_f(self) -> pd.Series:
        """Outdoor temperature in each hour."""
        return celsius_to_fahrenheit(self.weather["Ambient Dry Bulb (C)"])


def _convert_to_utc_hours(hours: pd.DataFrame) -> pd.DataFrame:
    """Converts the index to UTC, and checks that it is hourly."""
    if not isinstance(hours.index, pd.DatetimeIndex):
        raise ValueError("The weather needs the start of each hour as its index, as a pandas DatetimeIndex.")
    if hours.index.tz is not None:
        hours = hours.tz_convert("UTC")
    is_wrong = hours.index[1:] - hours.index[:-1] != pd.Timedelta(hours=1)
    if is_wrong.any():
        first = int(np.argmax(is_wrong))
        raise ValueError(
            f"The hours of the weather must be one hour apart, without gaps or repeats, but {hours.index[first + 1]} "
            f"follows {hours.index[first]}."
        )
    return hours


def _create_location(weather: pd.DataFrame, latitude: float, longitude: float) -> dict:
    means = weather.mean()
    return {
        "latitude": latitude,
        "longitude": longitude,
        "Average Wind Speed (m/s)": float(means["Wind Speed (m/s)"]),
        "Average Ambient Temperature (C)": float(means["Ambient Dry Bulb (C)"]),
        "Average Ground Temperature (C)": float(means["Ground Temperature (C)"]),
    }


def _compute_ground_temp_f(temps_f: pd.Series) -> np.ndarray:
    """Computes the ground temperature with the DOE-2 correlation that OCHRE uses, but without its monthly steps."""
    monthly = temps_f.groupby(temps_f.index.month).mean()
    swing_f = (monthly.max() - monthly.min()) / 2
    beta = math.sqrt(math.pi / (8760 * 0.025)) * 10
    x = math.exp(-beta)
    damping = math.sqrt((x**2 - 2 * x * math.cos(beta) + 1) / (2 * beta**2))
    z = (1 - x * (math.cos(beta) + math.sin(beta))) / (1 - x * (math.cos(beta) - math.sin(beta)))
    phase = 2 * np.pi / 365 * temps_f.index.day_of_year.to_numpy() - 0.6 - math.atan(z)
    return monthly.mean() - swing_f * damping * np.cos(phase)
