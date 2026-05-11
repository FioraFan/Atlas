"""
Generate day_labels.csv with blizzard & workday flags for Jan-Mar 2022.

Blizzard criteria: snowfall > 15cm OR (snow > 5cm AND max wind > 35 km/h)
Workday: Mon-Fri, excluding US federal holidays.
"""
import pandas as pd
from datetime import date

# ── Load weather ──────────────────────────────────────────────
weather = pd.read_csv("output/nyc_weather_2022_q1.csv", parse_dates=["date"])
weather["date"] = weather["date"].dt.date

# ── US federal holidays in Q1 2022 ────────────────────────────
holidays = {
    date(2022, 1, 1),   # New Year's Day (Saturday, observed Friday 12/31)
    date(2022, 1, 17),  # Martin Luther King Jr. Day
    date(2022, 2, 21),  # Presidents' Day
}

# ── Known 2022 winter storm dates for NYC ─────────────────────
# Jan 28-29: Major nor'easter blizzard (the big one)
# Jan 29 saw 12"+ snow in parts of NYC metro, strong winds
known_blizzard_dates = {
    date(2022, 1, 28),
    date(2022, 1, 29),  # peak of the storm
    date(2022, 1, 30),  # residual impacts, heavy snow on ground
}

# ── Build labels ───────────────────────────────────────────────
rows = []
start, end = date(2022, 1, 1), date(2022, 3, 31)

for d in pd.date_range(start, end):
    dt = d.date()
    wrow = weather[weather["date"] == dt]

    snow = float(wrow["snowfall_cm"].iloc[0]) if len(wrow) > 0 else 0.0
    wind = float(wrow["wind_max_kmh"].iloc[0]) if len(wrow) > 0 else 0.0

    # Blizzard: known event OR (snow > 15cm) OR (snow > 5cm AND wind > 35 km/h)
    is_bliz = 0
    is_bliz_auto = int((snow > 15) or (snow > 5 and wind > 35))
    is_bliz_known = int(dt in known_blizzard_dates)
    is_bliz = max(is_bliz_auto, is_bliz_known)

    # Workday: Mon(0)-Fri(4), not a holiday
    is_work = 1 if (d.dayofweek < 5 and dt not in holidays) else 0

    rows.append({
        "date": dt.isoformat(),
        "is_blizzard": is_bliz,
        "is_workday": is_work,
        "snowfall_cm": snow,
        "wind_max_kmh": wind,
        "bliz_auto": is_bliz_auto,
        "bliz_known": is_bliz_known,
    })

df = pd.DataFrame(rows)

# ── Summary ────────────────────────────────────────────────────
bliz_days = df[df["is_blizzard"] == 1]
workdays = df[(df["is_workday"] == 1) & (df["is_blizzard"] == 0)]
bliz_workdays = df[(df["is_blizzard"] == 1) & (df["is_workday"] == 1)]

print(f"Total days: {len(df)}")
print(f"Blizzard days ({len(bliz_days)}):")
for _, r in bliz_days.iterrows():
    flags = []
    if r["bliz_known"]: flags.append("known-event")
    if r["bliz_auto"]: flags.append(f"snow={r['snowfall_cm']:.1f}cm,wind={r['wind_max_kmh']:.0f}km/h")
    print(f"  {r['date']}  workday={r['is_workday']}  ({', '.join(flags)})")

print(f"\nNormal workdays for training: {len(workdays)}")
print(f"Blizzard days (all): {len(bliz_days)}")

# ── Save core labels (only the 3 columns user asked for) ──────
out = df[["date", "is_blizzard", "is_workday"]]
out.to_csv("output/day_labels.csv", index=False)
print(f"\nSaved {len(out)} rows to output/day_labels.csv")

# Also save the enriched version for reference
df.to_csv("output/day_labels_full.csv", index=False)
print(f"Saved enriched version to output/day_labels_full.csv")
