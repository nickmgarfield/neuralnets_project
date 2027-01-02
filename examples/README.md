# Examples

Five case studies of heating a house in Maine. Each one is a single script with its assumptions at the top, so you can
change them to match your house.

| Example | Question | Needs |
|---|---|---|
| [compare_heaters.py](compare_heaters.py) | Which heating system is cheapest, and which emits the least? | `birches` |
| [renovate_old_house.py](renovate_old_house.py) | What did past renovations save, and which should come next? | `birches[house]` |
| [replace_old_heaters.py](replace_old_heaters.py) | Did switching from kerosene to heat pumps pay off? | `birches` |
| [ride_out_outage.py](ride_out_outage.py) | How warm does a house stay on a battery? | `birches` |
| [choose_backup_power.py](choose_backup_power.py) | Is a generator worth it? | `birches` |

Run any of them from a clone of the repository, for example with `python examples/compare_heaters.py`. To redraw the
figures, run `python examples/make_figures.py`.

CO2e means CO2 equivalent: all greenhouse gases, converted to the amount of CO2 with the same warming over 100 years.

## Compare heating systems

**Natural gas is the cheapest way to heat this house, and ductless heat pumps emit the least.** Ductless heat pumps cost
about $330 a year more than gas, and half as much as oil.

![Yearly energy cost and emissions of seven heating systems](figures/compare_heaters.png)

    Heating load: 62 million Btu a year

                           energy cost   lb of CO2e
    Natural gas boiler          $1,323        8,701
    Wood stove                  $1,555        7,999
    Ductless heat pumps         $1,656        3,089
    Central heat pump           $2,270        4,232
    Propane boiler              $2,904       10,110
    Oil boiler                  $3,058       14,535
    Electric baseboards         $5,493       10,243

The house has the average heating load in a study of Maine homes, 62 million Btu a year, and the weather is from Augusta.
Costs are at 2026 prices in Maine and cover energy only, not equipment or installation. Electricity is counted at the
average emissions of the New England grid. Scientists disagree on how to count CO2 from wood, and
[the emissions paper](../docs/emissions-model.md) explains the options.

## Renovate an old house

This made-up house is typical of Maine: built in 1930 without insulation and improved a piece at a time. The example
simulates it room by room.

**Insulating the empty walls and attic saves about $1,850 a year**, at today's prices with heat pumps. Rebuilding the south wall, which
already had cellulose, saves about $10.

![Heat loss after each renovation, by component](figures/renovate_history.png)

**Storm windows would cut the heat loss of the windows by 30%.** The old single-pane windows lose heat by conduction and
by air leaking around the sashes. An exterior storm window adds a second pane, and it cut the air leakage of 24 old
windows in Vermont by 46% on average.

![Heat loss of the windows by conduction and air leakage, with and without storm windows](figures/renovate_windows.png)

**Attic air sealing pays back first**, in about 2 years. More cellulose in the attic, mineral wool in the basement
ceiling, and storm windows follow at 8 to 12 years. Mineral wool and wood fiber batts in the attic save as much as
cellulose but cost over five times as much.

![Yearly savings, payback and cost of nine renovations](figures/renovate_next.png)

    Heat loss at 5 F outdoors in Btu/h, and yearly heating cost

                                        walls       ceilings windows, doors     foundation    air leakage          total      cost
    As built                           24,100         14,100         11,700          8,200         17,300         75,300    $4,700
    Cellulose in the walls              9,200         14,300         11,800          8,300         17,300         60,900    $3,550
    Cellulose in the attic              9,300          3,200         12,000          8,400         17,300         50,200    $2,850
    South wall redone                   9,100          3,200         12,000          8,400         17,300         50,000    $2,840
    Foam on the basement wall           9,100          3,200         12,000          8,200         17,300         49,800    $2,830

    Yearly heating load today: 105 million Btu

    Heat loss today              Btu/h   Btu/h per ft2
    Southwest rooms              9,100            20.2
    Southeast rooms             11,200            25.0
    Northwest rooms              9,100            20.4
    Northeast rooms             11,300            25.1
    Ell, near room               2,600            21.8
    Ell, far room                6,600            28.2

    Heat loss of the windows and door in Btu/h

                              conduction  air leakage   total
    Single pane                   12,000        3,900  15,900
    Storm windows                  9,000        2,100  11,100
    Low-e storm windows            8,300        2,100  10,400

    Next renovation                        Btu/h saved  saved/year  materials   payback
    Basement ceiling, 5.5" mineral wool          4,100        $250     $2,370   9 years
    Basement ceiling, 7.25" mineral wool         4,400        $270     $3,120  12 years
    Attic, add 7.25" mineral wool                1,700        $110     $4,340  41 years
    Attic, add 7.25" wood fiber batts            1,700        $100     $4,340  42 years
    Attic, add 9" cellulose                      1,700        $100       $790   8 years
    Attic, add 9" loose wood fiber               1,700        $110     $1,910  18 years
    Attic air sealing                            2,600        $160       $300   2 years
    Storm windows                                4,800        $290     $3,060  10 years
    Low-e storm windows                          5,500        $330     $3,910  12 years

Before acting on results like these, get a blower door test. The air leakage here is the average for a house of this age,
and the effect of air sealing is assumed. Costs are for materials only, and several of them are assumed too. The script
marks each assumption with `ASSUMED:`.

## Replace kerosene heaters

The same house used kerosene heaters and electric space heaters until 2020. Then three ductless heat pumps ($16,000) and a
wood stove ($4,000) replaced them. The example compares that choice with keeping the kerosene heaters and with installing
a propane boiler.

**The new heating system emits about a third as much as the kerosene heaters.**

![Cumulative emissions of three heating systems from 2020 to 2035](figures/replace_emissions.png)

**It pays for itself by the winter of 2027-28**, if energy prices rise 2% a year from now on.

![Cumulative cost of three heating systems from 2020 to 2035](figures/replace_cost.png)

**All three options cost more than you would have forecast in 2020**, because oil, propane and electricity prices rose by
much more than 2% a year. Kerosene missed its forecast by the most.

![Cost of each heating system through 2026: 2020 forecast and actual](figures/replace_expected.png)

    Energy use per year:
    Heat pumps and wood stove  6,375 kWh and 2 cords
    Kerosene heaters           5,301 kWh and 771 gallons of kerosene
    Propane boiler             374 kWh and 1,311 gallons of propane

                                 cost by 2026  (2020 forecast)   cost by 2035   CO2e/year
    Heat pumps and wood stove         $32,800          $30,300        $58,400    3.6 tons
    Kerosene heaters                  $27,700          $22,900        $78,000   10.2 tons
    Propane boiler                    $40,700          $36,200        $84,700    8.5 tons

    Payback compared with the kerosene heaters: winter of 2027-28
    Savings by 2035: $19,500 and 99 tons of CO2e

Winters through 2025-26 use actual prices in Maine from the US Energy Information Administration. The price of firewood,
the price difference between kerosene and heating oil, and the cost of the propane boiler are assumed. Every winter has
the same weather, and maintenance, interest and rebates are left out.

## Ride out a power outage

**On a home battery, a boiler or furnace keeps the house at 68 °F for days, and a heat pump for a few hours.** A boiler
or furnace only needs electricity for its burner, pump or fan. A heat pump makes all its heat with electricity.

![Indoor temperature on a home battery with each heating system](figures/ride_out_outage.png)

    Outage at 5 F outdoors, with a 13.5 kWh, 5 kW battery

                            power draw  indoor temp  battery lasts
    Oil boiler                  0.3 kW         68 F      127 hours
    Natural gas boiler          0.3 kW         68 F       91 hours
    Propane furnace             0.5 kW         68 F       58 hours
    Ductless heat pumps         3.3 kW         67 F        4 hours
    Central heat pump           4.2 kW         63 F        3 hours
    Electric baseboards         8.6 kW         42 F        3 hours
    Wood stove                       -         40 F              -
    No heat                          -          5 F              -

The indoor temperature is where the house settles after cooling for a day or more. The battery's inverter also has to
handle the surge when a motor starts, which is not modeled. The wood stove needs no battery, but this one is too small to
heat the whole house at 5 °F.

## Choose a generator

Is a generator worth it? That depends on how often the power goes out. Central Maine Power reports the outages of its
average customer every year.

![Hours without power per Central Maine Power customer, 2013 to 2025](figures/backup_outages.png)

**Without a generator, only the house with a wood stove stays above freezing** in a long outage at 25 °F. A portable
generator is enough to run any of the three heating systems.

![Indoor temperature in a long outage, by heating system and generator](figures/backup_temps.png)

**A standby generator costs about five times as much as a portable one** and keeps the house no warmer. What you pay for
is that it starts by itself when nobody is home.

![Cumulative cost of a portable and a standby generator from 2020 to 2035](figures/backup_cost.png)

    Outages per Central Maine Power customer, 2013 to 2025:
    2.8 a year, 17 hours a year in total (45 hours in 2017, the worst year)

    Indoor temperature in a long outage at 25 F outdoors:
                                       No generator  Portable generator   Standby generator
    Heat pumps and wood stove                  45 F                68 F                68 F
    Kerosene heaters                           25 F                68 F                68 F
    Propane boiler                             25 F                68 F                68 F

    Cost from 2020 to 2035, with 281 hours of outages:
                                   total   per outage hour
    No generator                      $0                $0
    Portable generator            $3,500               $13
    Standby generator            $18,200               $65

Generator prices, maintenance and fuel use are assumed. Houses on remote lines have more outages than the average
customer, so a generator is worth more to them.
