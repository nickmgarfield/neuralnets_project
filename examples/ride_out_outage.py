"""Compares how seven heating systems perform in a power outage with a home battery.

Usage: python examples/ride_out_outage.py

For each system it prints the power draw, the indoor temperature the house settles at on the battery, and how long the
battery lasts. The house is an average one in Maine, at 5 F outdoors. To try another house or battery, change the
constants at the top of the file.

Motors draw several times their running power for a moment when they start. The battery's inverter has to handle that
surge, which is not modeled.
"""

import birches
from birches import HeatPumpSystemType, StoveType

# Heating load at this outdoor temperature. Average of homes in a study of heat pumps in Maine,
# https://www.efficiencymaine.com/docs/Efficiency_Maine_Whole_Home_Heat_Pump_Study_2026.pdf
DESIGN_LOAD_BTU_PER_H, DESIGN_TEMP_F = 25_700, 5
# ASSUMED: balance point. In warmer weather, heat from the sun, people and appliances is enough. During the outage that
# heat is ignored.
BALANCE_TEMP_F = 60

# ASSUMED: outdoor temperature during the outage, and the thermostat setting.
OUTDOOR_TEMP_F = 5
SETTING_F = 68

# ASSUMED: energy and power of the home battery.
BATTERY_KWH = 13.5
BATTERY_KW = 5.0

# ASSUMED: equipment sizes, about what an installer would choose for this house.
HEATERS = {
    "Ductless heat pumps": birches.HeaterGroup(birches.HeatPump(22_000, HeatPumpSystemType.DUCTLESS_SINGLE_ZONE), 2),
    "Central heat pump": birches.HeatPump(41_000, HeatPumpSystemType.DUCTED),
    "Natural gas boiler": birches.CondensingBoiler(60_000, fuel=birches.NATURAL_GAS),
    "Propane furnace": birches.Furnace(60_000, rated_efficiency=0.95),
    "Oil boiler": birches.OilBoiler(85_000),
    "Electric baseboards": birches.ElectricHeater(60_000),
}
# ASSUMED: typical burn rate of the stove, in lb of dry wood per hour.
STOVE_BURN_RATE_LB_PER_H = 3


def ride_out_outage() -> dict[str, tuple[float, float, float]]:
    """Runs every heating system on the battery.

    Returns:
        dict[str, tuple[float, float, float]]: By heating system, the power draw in kW at the full heating load, the
        indoor temperature in F that the house settles at on the battery, and how many hours the battery lasts.
    """
    loss_btu_per_h_per_f = DESIGN_LOAD_BTU_PER_H / (BALANCE_TEMP_F - DESIGN_TEMP_F)
    load_btu_per_h = loss_btu_per_h_per_f * (SETTING_F - OUTDOOR_TEMP_F)
    house = {
        "heat_loss_btu_per_h_per_f": loss_btu_per_h_per_f,
        "outdoor_temp_f": OUTDOOR_TEMP_F,
        "setting_f": SETTING_F,
    }
    rows = {}
    for name, heater in HEATERS.items():
        draw_kw = heater.compute_running_power(load_btu_per_h, outdoor_temp_f=OUTDOOR_TEMP_F, room_temp_f=SETTING_F)
        on_battery = birches.HeaterOnBackup(heater, max_power_kw=BATTERY_KW)
        room_temp_f = birches.compute_holding_temp(on_battery, **house)
        held = on_battery.run_at_load(
            loss_btu_per_h_per_f * (room_temp_f - OUTDOOR_TEMP_F),
            outdoor_temp_f=OUTDOOR_TEMP_F,
            room_temp_f=room_temp_f,
        )
        rows[name] = (float(draw_kw), float(room_temp_f), birches.compute_supply_hours(held.power_kw, BATTERY_KWH))
    # The stove needs no electricity, so count its heat as a gain.
    stove = birches.WoodStove.from_type(StoveType.NONCATALYTIC)
    stove_btu_per_h = stove.run_at_burn_rate(STOVE_BURN_RATE_LB_PER_H).heat_btu_per_h
    rows["Wood stove"] = (0.0, float(birches.compute_holding_temp(None, gains_btu_per_h=stove_btu_per_h, **house)), 0.0)
    rows["No heat"] = (0.0, float(birches.compute_holding_temp(None, **house)), 0.0)
    return rows


def main() -> None:
    """Prints the results, warmest house first."""
    print(f"Outage at {OUTDOOR_TEMP_F} F outdoors, with a {BATTERY_KWH} kWh, {BATTERY_KW:.0f} kW battery")
    print()
    print(f"{'':<22}{'power draw':>12}{'indoor temp':>13}{'battery lasts':>15}")
    for name, (draw_kw, room_temp_f, hours) in sorted(
        ride_out_outage().items(), key=lambda item: (-item[1][1], -item[1][2])
    ):
        lasts = f"{hours:.0f} hours" if draw_kw else "-"
        draw = f"{draw_kw:.1f} kW" if draw_kw else "-"
        print(f"{name:<22}{draw:>12}{room_temp_f:11.0f} F{lasts:>15}")


if __name__ == "__main__":
    main()
