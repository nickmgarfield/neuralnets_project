"""What it costs to buy, install and service each way to heat a house.

Prices of real projects differ by a factor of two or more, so every price is a range between two sources, and the web
page takes the owner's own quote instead. Prices assume that the house already has what the system connects to: radiators
or baseboards for a boiler, ducts for a central heat pump and a sound chimney flue for a stove.

Sources:
  [EIA]   Energy Information Administration, "Updated Buildings Sector Appliance and Equipment Costs and Efficiencies",
          2023. https://www.eia.gov/analysis/studies/buildings/equipcosts/pdf/full.pdf
  [Mass]  NMR Group, "2024/2025 Residential Heat Pump Pricing Study" for Massachusetts, 2026: invoices of 1,047 projects.
          https://ma-eeac.org/wp-content/uploads/MA25X05-BR-RHPINV2_Res-HP-Invoice-Cost-Report_Final_2026.03.06.pdf
  [Maine] Efficiency Maine, example project with two indoor units, 2026. https://www.efficiencymaine.com/heat-pumps/
  [Globe] Boston Globe, 2026-10-16: $12,000 to $15,000 to replace a boiler in Massachusetts.
          https://www.bostonglobe.com/2026/10/16/real-estate/heat-pump-oil-prices-winter-massachusetts/
"""

from typing import NamedTuple

# The consumer price index was 336.0 in November 2026, 324.0 in August 2025 and 292.7 on average in 2022.
_FROM_2025 = 336.0 / 324.0
_FROM_2022 = 336.0 / 292.7

BTU_PER_H_PER_TON = 12_000


class _Price(NamedTuple):
    """Price of a system.

    Attributes:
        low: Installed price for each piece of equipment, or for each unit of its size.
        high: The same, from the dearer source.
        service: Yearly service for each piece of equipment.
        life_years: Middle of the range of usual lives.
    """

    low: float
    high: float
    service: float
    life_years: int


# The unit that a price is for is Plan.quantity in comparison/systems.py.
_PRICES = {
    # Each outdoor unit. [Maine]; [Mass] $7,333 per ton of heat at 5 F, of which a unit delivers 1.19.
    "ductless": _Price(5_000, 7_333 * 1.19 * _FROM_2025, 100 * _FROM_2022, 15),
    # Each ton of heat at 5 F. [EIA] $8,620 for the best 3-ton unit; [Mass] $8,355.
    "ducted": _Price(8_620 / 3 * _FROM_2022, 8_355 * _FROM_2025, 150 * _FROM_2022, 15),
    # One boiler. [EIA], condensing for gas and propane; the middle of [Globe].
    "gas": _Price(5_940 * _FROM_2022, 13_500, 160 * _FROM_2022, 25),
    "oil": _Price(5_510 * _FROM_2022, 13_500, 170 * _FROM_2022, 23),
    "propane": _Price(5_940 * _FROM_2022, 13_500, 160 * _FROM_2022, 25),
    # Each stove with hearth and liner. $4,700 in Barnhart and Sheikh, ACEEE 2022; [EIA] $7,710 for the best.
    "wood": _Price(4_700 * _FROM_2022, 7_710 * _FROM_2022, 190 * _FROM_2022, 18),
    # Each 1,000 Btu/h. [EIA] $390 to $1,190 for a unit of 5,100 Btu/h.
    "baseboard": _Price(390 / 5.1 * _FROM_2022, 1_190 / 5.1 * _FROM_2022, 0, 23),
}

_NOTES = {
    "ductless": "Efficiency Maine's example project, to the average invoice in Massachusetts",
    "ducted": "the federal estimate, to the average invoice in Massachusetts",
    "gas": "the federal estimate, to the price reported in Massachusetts",
    "oil": "the federal estimate, to the price reported in Massachusetts",
    "propane": "the federal estimate, to the price reported in Massachusetts",
    "wood": "two national estimates, with hearth and chimney liner",
    "baseboard": "the federal estimate for the plainest and the dearest units",
}


class Installation(NamedTuple):
    """Costs of a system in this house, in dollars of late 2026 and before rebates.

    Attributes:
        low: Low price for buying and installing it.
        middle: Best guess of that price.
        high: High price.
        service_per_year: Yearly service.
        life_years: Years that it usually lasts.
        note: Where the price comes from.
    """

    low: float
    middle: float
    high: float
    service_per_year: float
    life_years: int
    note: str


def estimate(key: str, quantity: float, pieces: int, state: str) -> Installation:
    """Estimates the costs of a system.

    Args:
        key: Key of the system.
        quantity: How much of it the house needs, in the unit that its price is for.
        pieces: Pieces of equipment that need service.
        state: Two letters.
    """
    price = _PRICES[key]
    low, high = price.low * quantity, price.high * quantity
    # In Maine itself, the state's own example is the best guess.
    middle = low if (key, state) == ("ductless", "ME") else (low + high) / 2
    return Installation(low, middle, high, price.service * pieces, price.life_years, _NOTES[key])
