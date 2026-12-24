"""Compare CMP delivery rates on your own meter history: python -m heating.rates"""
from .data import TZ, load_meter
from .physics import load_config

WINTER = (11, 12, 1, 2, 3, 4)


def yearly_delivery(kwh_by_month, rate):
    total = 0
    for month, kwh in kwh_by_month:
        used = max(0, kwh - rate.get("free_kwh", 0))
        total += rate["fixed"] + used * rate["winter" if month in WINTER else "summer"]
    return total


def main():
    cfg, k = load_config(), load_meter().tz_convert(TZ).tz_localize(None)
    print("Delivery cost per year, before sales tax (supply is the same on every rate)")
    for a, b in (("2022-04-01", "2023-04-01"), ("2023-04-01", "2024-04-01"),
                 ("2024-04-01", "2025-04-01"), ("2025-04-01", "2026-04-01")):
        y = k[(k.index >= a) & (k.index < b)]
        m = [(p.month, v) for p, v in y.groupby(y.index.to_period("M")).sum().items()]
        w = sum(v for p, v in m if p in WINTER)
        cost = "  ".join(f"{n} ${yearly_delivery(m, r):,.0f}" for n, r in cfg["rates"].items())
        print(f"  {a[:7]} on: Nov-Apr {w:,.0f} kWh, May-Oct {sum(v for _, v in m) - w:,.0f} kWh | {cost}")


if __name__ == "__main__":
    main()
