"""Greenhouse gases of each unit of energy on the bill, from the well, forest or mine to the house.

Everything is in lb of CO2e: carbon dioxide, methane and nitrous oxide, weighed by their warming over 100 years.

Fossil fuels: burning, and producing and moving the fuel. Methane that leaks on the way matters most for natural gas.
Electricity: see studies/create_grid_data.py.
Refrigerant: what heat pumps leak, and what is lost when they are scrapped.
Wood: the chimney releases more CO2 than any fossil fuel would. The forest takes it back, but over decades, and some of it
would have been taken up or released anyway. So a share of the chimney's CO2 counts, namely what is still in the air on
average over 40 years of steady burning.
"""

import io
from typing import NamedTuple

import pandas as pd

from comparison.systems import BTU_PER_CORD, BTU_PER_THERM
from model.boiler import BTU_PER_GALLON_OIL
from model.combustion import BTU_PER_GALLON_PROPANE
from studies import DATA_DIR

_LB_PER_KG = 2.20462
# Warming over 100 years, sixth assessment of the IPCC.
_CH4, _N2O = 29.8, 273

# ANSI/RESNET/ICC 301-2022 Addendum B, Table 7.1.2(1), in lb of CO2e per million Btu, burning and supply together.
# https://www.resnet.us/wp-content/uploads/ANSIRESNETICC_301-2022_Addendum-B-202263.pdf
_OIL, _PROPANE = 195.9, 177.8
# Burning gas, in kg per million Btu: EPA Emission Factors Hub 2025. Supply: Cambium 2024, Table 5, with a leak of 2.3%
# for homes that shrinks to 1.6% by 2030, on average for 2027 to 2041. The same leaks are part of the marginal rate of
# electricity, so gas burned at home and at a power plant count alike. RESNET has 147.3 lb for the sum.
_GAS = (53.06 + 0.001 * _CH4 + 0.0001 * _N2O + 6.27 + 0.425 * _CH4) * _LB_PER_KG
# Wood, in kg per million Btu: CO2 of the chimney and its methane and nitrous oxide from the EPA hub, supply from Cambium.
_WOOD_CO2 = 93.8
_WOOD_OTHER = 0.0072 * _CH4 + 0.0036 * _N2O + 2.46 + 0.00294 * _CH4

# Share of the chimney's CO2 that counts over 40 years. Manomet Center, Massachusetts Biomass Sustainability and Carbon
# Policy Study, 2010. https://portal.ct.gov/-/media/deep/air/siprac/2010/massbiomasssustainablestudypdf.pdf
# Mixed harvest: 36 kg of carbon per million Btu of heat from wood and 33 from oil, and by 2050 a total that is 7% to 34%
# below oil's in six harvest scenarios (15.5% in the median).
# Leftovers: logs that would have rotted anyway. A decay of 10% a year reproduces the study's break-even times, which
# are under 5 years against oil, 10 against gas heat and 30 against gas power. (1 - exp(-0.1 * 40)) / (0.1 * 40) = 0.25.
WOOD_SHARES = {"mixed": (1 - 0.155) * 33 / 36, "leftover": 0.25, "chimney": 1.0}

# Langevin and others, "Cold hard facts", ACEEE 2024: a 3-ton heat pump holds 3.59 kg, leaks 5.8% a year for 15.5 years,
# and loses 15% when scrapped. https://www.aceee.org/wp-content/uploads/2026/08/cold-hard-facts-impact-of-refrigerant-leakage.pdf
_CHARGE_LB_PER_TON = 3.59 / 3 * _LB_PER_KG
_LOSS_PER_YEAR = 0.058 + 0.15 / 15.5
# R-32. New heat pumps use it or R-454B (466). Older ones have R-410A (2,088).
_REFRIGERANT_WARMING = 675


class Factors(NamedTuple):
    """Greenhouse gases of each unit on the bill, in lb of CO2e.

    Attributes:
        fuels: By the names of the units, with wood from a mixed harvest and electricity for a new, lasting load.
        electricity_low: Electricity in the cleanest scenario of the future grid.
        electricity_high: Electricity in the dirtiest one.
        electricity_average: Electricity from the average power plant of the region today, without the supply of fuel.
        wood: A cord by the kind of wood, by the names in WOOD_SHARES.
        region: Grid region of the county.
        sources: Shares of the region's electricity by source.
        notes: Origin of the electricity data.
    """

    fuels: dict[str, float]
    electricity_low: float
    electricity_high: float
    electricity_average: float
    wood: dict[str, float]
    region: str
    sources: dict[str, float]
    notes: list[str]


def compute_refrigerant(tons: float) -> float:
    """Computes the yearly CO2e in lb of the refrigerant that heat pumps lose, given their heat at 5 F in tons."""
    return tons * _CHARGE_LB_PER_TON * _LOSS_PER_YEAR * _REFRIGERANT_WARMING


def load_factors(county: str, state: str) -> Factors:
    """Loads the factors for a county, given its five-digit federal code and the two letters of its state."""
    regions = pd.read_csv(DATA_DIR / "grid_regions.csv", dtype=str, index_col="county")["region"]
    text = (DATA_DIR / "grid_emissions.csv").read_text()
    grid = pd.read_csv(io.StringIO(text), comment="#", index_col="region")
    region = regions.get(county.lstrip("0"))
    if region is None:
        # The two states outside the study, or a county that was renamed: the region with most power plants of the state.
        is_member = grid["average_states"].str.split().map(lambda states: state in states)
        if not is_member.any():
            raise ValueError(f"There is no grid data for {state}.")
        region = grid.index[is_member][0]
    row = grid.loc[region]
    average = float(row["average"])
    marginal, low, high = (
        average if pd.isna(row[name]) else float(row[name]) for name in ("marginal", "marginal_low", "marginal_high")
    )
    wood = {
        kind: (share * _WOOD_CO2 + _WOOD_OTHER) * _LB_PER_KG * BTU_PER_CORD / 1e6 for kind, share in WOOD_SHARES.items()
    }
    fuels = {
        "electricity_kwh": marginal,
        "gas_therm": _GAS * BTU_PER_THERM / 1e6,
        "oil_gallon": _OIL * BTU_PER_GALLON_OIL / 1e6,
        "propane_gallon": _PROPANE * BTU_PER_GALLON_PROPANE / 1e6,
        "wood_cord": wood["mixed"],
    }
    sources = {name: float(share) for name, share in row.loc["coal":"other"].items()}
    notes = [line[2:] for line in text.splitlines() if line.startswith("#")]
    return Factors(fuels, low, high, average, wood, region, sources, notes)
