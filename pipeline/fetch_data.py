import pandas as pd
import requests
import csv
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw_prices.csv"

#Fetching the data thru EIA API calls.
def fetch_eia_data(base_url, api_key, start_date, series_ids, frequency="daily", length=5000):
    """Pull ALL available rows for the given series IDs from an EIA v2 endpoint, paging through the 5000-row cap."""
    all_rows = []
    offset = 0
    facet_params = "&".join(f"facets[series][]={s}" for s in series_ids)

    while True:
        url = (
            f"{base_url}?frequency={frequency}&data[0]=value&{facet_params}"
            f"&start={start_date}&sort[0][column]=period&sort[0][direction]=desc"
            f"&offset={offset}&length={length}"
        )
        response = requests.get(url, params={"api_key":api_key})
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            raise RuntimeError(f"EIA API error: {payload['error']['message']}")

        rows = payload['response']['data']
        if not rows:
            break

        all_rows.extend(rows)
        total = int(payload['response']['total'])
        offset += length

        if offset >= total:
            break

    return pd.DataFrame(all_rows)


#Brent, WTI crude oil spot prices data pull
load_dotenv()
API_KEY = os.getenv("EIA_API_KEY")
crude_df = fetch_eia_data(
    "https://api.eia.gov/v2/petroleum/pri/spt/data/",
    API_KEY,
    start_date='1993-12-24',
    series_ids=["RBRTE", "RWTC"]
)

#Henry Hub natural gas NYMEX Futures prices data pull
ng_df = fetch_eia_data(
    "https://api.eia.gov/v2/natural-gas/pri/fut/data/",
    API_KEY,
    start_date='1993-12-24',
    series_ids=["RNGWHHD"]
)

combined_long = pd.concat([crude_df, ng_df], ignore_index=True)

wide_df = combined_long.pivot_table(
    index='period',
    columns='series-description',
    values='value',
    aggfunc='first'
).reset_index()

wide_df['period'] = pd.to_datetime(wide_df['period'])
wide_df = wide_df.sort_values('period')

hh_col = 'Henry Hub Natural Gas Spot Price (Dollars per Million Btu)'
#print(wide_df[wide_df[hh_col].notna()]['period'].min())

wide_df = wide_df[wide_df['period'] >= wide_df[wide_df[hh_col].notna()]['period'].min()].reset_index(drop=True)

wide_df = wide_df.dropna().reset_index(drop=True)
#print(len(wide_df))
#print(wide_df.head())


#print(wide_df['period'].min())
#print(wide_df.isna().sum())
#print(wide_df.head(10))
#print(wide_df.columns)
wide_df.to_csv(RAW_PATH, index=False)