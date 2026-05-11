"""Fetch NYC weather data for Jan-Mar 2022 using Open-Meteo API."""
import requests
import pandas as pd
from datetime import datetime

# Open-Meteo: free, no API key required
# NYC Central Park: 40.78, -73.97
url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 40.78,
    "longitude": -73.97,
    "start_date": "2022-01-01",
    "end_date": "2022-03-31",
    "daily": "temperature_2m_max,temperature_2m_min,temperature_2m_mean,snowfall_sum,wind_speed_10m_max,wind_gusts_10m_max,weather_code",
    "timezone": "America/New_York"
}

print("Fetching NYC weather from Open-Meteo...")
resp = requests.get(url, params=params, timeout=30)
resp.raise_for_status()
raw = resp.json()

daily = raw["daily"]
dates = daily["time"]
df = pd.DataFrame({
    "date": pd.to_datetime(dates),
    "tmax": daily["temperature_2m_max"],
    "tmin": daily["temperature_2m_min"],
    "tavg": daily["temperature_2m_mean"],
    "snowfall_cm": daily["snowfall_sum"],
    "wind_max_kmh": daily["wind_speed_10m_max"],
    "wind_gust_kmh": daily["wind_gusts_10m_max"],
    "weather_code": daily["weather_code"],
})

print(f"Fetched {len(df)} days")
print(f"\nDays with snow (>0):")
snow_days = df[df["snowfall_cm"].fillna(0) > 0]
print(snow_days[["date", "snowfall_cm", "wind_max_kmh", "tavg"]].to_string())

print(f"\nPotential blizzard days (snow>5cm & wind>30km/h):")
bliz = df[(df["snowfall_cm"].fillna(0) > 5) & (df["wind_max_kmh"].fillna(0) > 30)]
print(bliz[["date", "snowfall_cm", "wind_max_kmh", "tavg"]].to_string())

print(f"\nAll snowfall amounts:")
print(df[df["snowfall_cm"].fillna(0) > 0][["date", "snowfall_cm", "wind_max_kmh"]].to_string())

out_path = "output/nyc_weather_2022_q1.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")
