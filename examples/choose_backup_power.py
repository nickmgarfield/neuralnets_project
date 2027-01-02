"""Compares a portable generator, a standby generator and no generator, using real outage data.

Usage: python examples/choose_backup_power.py

It prints how warm three heating systems keep an old Maine house in an outage with each generator, and what each
generator costs by 2035. The house and heating systems are those of examples/replace_old_heaters.py.

The outages are what Central Maine Power reported to the US Energy Information Administration for its average customer.
Years after 2025 use the average of the reported years.

Limitations:

- A house on a remote line has more outages than the average customer.
- Outages are counted in every season, including summer.
- Indoor temperatures are for a long outage. A house takes a day or more to cool down that far.
- A standby generator starts by itself. A portable generator and a wood stove need someone at home.
"""

import numpy as np

import birches
from birches import HeatPumpSystemType, StoveType

# Reliability of Central Maine Power, including major storms, from form EIA-861
# (https://www.eia.gov/electricity/data/eia861/): minutes without power per customer per year (SAIDI), and outages per
# customer per year (SAIFI).
OUTAGE_YEARS = np.arange(2013, 2026)
OUTAGE_MINUTES = np.array(
    [715.8, 745.8, 171.6, 404.4, 2693.3, 633.3, 856.0, 1774.8, 327.0, 856.4, 1656.5, 1893.5, 318.3]
)
OUTAGE_COUNTS = np.array([2.47, 5.31, 1.57, 2.20, 2.73, 2.64, 2.37, 3.74, 2.48, 2.77, 3.01, 3.37, 2.11])
# The generator is bought in 2020, together with the new heating system.
FIRST_YEAR, LAST_YEAR = 2020, 2035

# Design load of the house at this outdoor temperature, from examples/renovate_old_house.py.
DESIGN_LOAD_BTU_PER_H, DESIGN_TEMP_F = 49_800, 5
ROOM_TEMP_F = 68
HEAT_LOSS_BTU_PER_H_PER_F = DESIGN_LOAD_BTU_PER_H / (ROOM_TEMP_F - DESIGN_TEMP_F)
# ASSUMED: outdoor temperature during an outage. Most long outages in Maine follow storms from October to April.
OUTAGE_TEMP_F = 25.0

# Heating systems of examples/replace_old_heaters.py, each with the heat of its wood stove. The stove needs no
# electricity.
STOVE_HEAT_BTU_PER_H = float(birches.WoodStove.from_type(StoveType.NONCATALYTIC).run_at_burn_rate(3).heat_btu_per_h)
HEATERS = {
    "Heat pumps and wood stove": (
        birches.HeaterGroup(birches.HeatPump(22_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE), 3),
        STOVE_HEAT_BTU_PER_H,
    ),
    "Kerosene heaters": (birches.HeaterGroup(birches.Furnace(30_000, 0.87, fuel=birches.KEROSENE), 2), 0.0),
    "Propane boiler": (birches.CondensingBoiler(85_000, fuel=birches.PROPANE), 0.0),
}

# ASSUMED: generator power used by the refrigerator, well pump and lights.
OTHER_POWER_KW = 1.0
# ASSUMED: for each option, its power in kW, installed cost, yearly maintenance cost, and fuel cost per hour. The
# portable generator burns 0.6 gallons of gasoline an hour, and its installation includes an inlet box and an interlock.
# The standby generator burns 1.5 gallons of propane an hour.
BACKUPS = {
    "No generator": (0.0, 0, 0, 0.0),
    "Portable generator": (5.0, 1_000 + 1_200, 50, 0.6 * 3.20),
    "Standby generator": (14.0, 12_000, 300, 1.5 * 3.29),
}


def compute_held_temps() -> dict[str, dict[str, float]]:
    """Computes the indoor temperature in a long outage, for each heating system and generator.

    Returns:
        dict[str, dict[str, float]]: Temperature in F, by heating system and then by generator.
    """
    held = {}
    for name, (heater, stove_btu_per_h) in HEATERS.items():
        held[name] = {}
        for backup, (power_kw, *_) in BACKUPS.items():
            limited = birches.HeaterOnBackup(heater, power_kw - OTHER_POWER_KW) if power_kw > OTHER_POWER_KW else None
            held[name][backup] = float(
                birches.compute_holding_temp(
                    limited,
                    heat_loss_btu_per_h_per_f=HEAT_LOSS_BTU_PER_H_PER_F,
                    outdoor_temp_f=OUTAGE_TEMP_F,
                    setting_f=ROOM_TEMP_F,
                    gains_btu_per_h=stove_btu_per_h,
                )
            )
    return held


def list_outage_hours() -> np.ndarray:
    """Lists the hours without power in each year from FIRST_YEAR to LAST_YEAR.

    Returns:
        np.ndarray: Hours per customer. Years without a report get the average of the reported years.
    """
    years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    reported = dict(zip(OUTAGE_YEARS, OUTAGE_MINUTES / 60, strict=True))
    return np.array([reported.get(year, OUTAGE_MINUTES.mean() / 60) for year in years])


def choose_backup_power() -> dict[str, np.ndarray]:
    """Computes the cumulative cost of each generator: installation, maintenance, and fuel during outages.

    Returns:
        dict[str, np.ndarray]: Dollars spent by the end of each year from FIRST_YEAR to LAST_YEAR, by generator.
    """
    hours = list_outage_hours()
    return {
        name: install + np.cumsum(yearly + fuel_per_h * hours)
        for name, (_, install, yearly, fuel_per_h) in BACKUPS.items()
    }


def main() -> None:
    """Prints the outage history, the indoor temperatures and the cost of each generator."""
    hours = OUTAGE_MINUTES / 60
    worst = int(np.argmax(hours))
    print(f"Outages per Central Maine Power customer, {OUTAGE_YEARS[0]} to {OUTAGE_YEARS[-1]}:")
    print(f"{OUTAGE_COUNTS.mean():.1f} a year, {hours.mean():.0f} hours a year in total", end="")
    print(f" ({hours[worst]:.0f} hours in {OUTAGE_YEARS[worst]}, the worst year)")
    print()
    print(f"Indoor temperature in a long outage at {OUTAGE_TEMP_F:.0f} F outdoors:")
    print(f"{'':<27}" + "".join(f"{backup:>20}" for backup in BACKUPS))
    for name, by_backup in compute_held_temps().items():
        print(f"{name:<27}" + "".join(f"{f'{temp_f:.0f} F':>20}" for temp_f in by_backup.values()))
    print()
    all_hours = list_outage_hours().sum()
    print(f"Cost from {FIRST_YEAR} to {LAST_YEAR}, with {all_hours:.0f} hours of outages:")
    print(f"{'':<27}{'total':>9}{'per outage hour':>18}")
    for name, spent in choose_backup_power().items():
        print(f"{name:<27}{f'${round(spent[-1], -2):,.0f}':>9}{f'${spent[-1] / all_hours:.0f}':>18}")


if __name__ == "__main__":
    main()
