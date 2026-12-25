import pandas as pd
import requests
import csv
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os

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
wide_df.to_csv(r'C:\Aashutosh\Career_OS\03_projects\energypulse\data/raw_prices.csv', index=False)









'''

url = "https://api.eia.gov/v2/petroleum/pri/spt/data/?frequency=daily&data[0]=value&start=1993-12-24&sort[0][column]=period&sort[0][direction]=desc&offset=0&length=5000"
load_dotenv()
API_KEY = os.getenv("EIA_API_KEY")
params = {"api_key": API_KEY}
crude_price_req = requests.get(url, params=params)
crude_spotprice_data = crude_price_req.json()
#print(data)

crude_df = pd.DataFrame(crude_spotprice_data['response']['data'])
#print(df)
c_data = crude_df[['period', 'series-description', 'value', 'units']]
c_data = c_data[c_data['series-description'].isin([
    'Cushing, OK WTI Spot Price FOB (Dollars per Barrel)',
    'Europe Brent Spot Price FOB (Dollars per Barrel)'
])]
#print(c_data['series-description'].unique())
#print(c_data.head(10))

pivot_df = crude_df.pivot_table(
    index='period',
    columns='series-description',
    values='value',
    aggfunc='first'
).reset_index()

pivot_df['period'] = pd.to_datetime(pivot_df['period'])
pivot_df = pivot_df.sort_values('period')
#print(pivot_df.head(10))

url = "https://api.eia.gov/v2/natural-gas/pri/fut/data/?frequency=daily&data[0]=value&start=1993-12-24&sort[0][column]=period&sort[0][direction]=desc&offset=0&length=5000"
ng_prices_req = requests.get(url, params=params)
ng_futprice_data = ng_prices_req.json()
#print(ng_futprice_data)

ng_df = pd.DataFrame(ng_futprice_data['response']['data'])
#print(ng_df.head(10))

ng_data = ng_df[['period', 'series-description', 'value', 'units']]
#print(ng_data.head(10))
print(ng_data['series-description'].unique())

ng_data = ng_data[ng_data['series-description'] == 'Henry Hub Natural Gas Spot Price (Dollars per Million Btu)']


pivot_df.index = pd.to_datetime(pivot_df.index)

pivot_df = pivot_df.apply(pd.to_numeric, errors='coerce')

pivot_df = pivot_df.dropna(how='all')

fig, ax = plt.subplots(figsize=(16, 9))

for column in pivot_df.columns:
    ax.plot(
        pivot_df.index.to_pydatetime(),   
        pivot_df[column],
        label=column,
        linewidth=2
    )

ax.set_title('Oil Prices Over Time', fontsize=18)
ax.set_xlabel('Date', fontsize=14)
ax.set_ylabel('Price', fontsize=14)

plt.xticks(rotation=45)
ax.grid(True)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    fontsize=8
)

plt.tight_layout()
plt.savefig('oil_prices_line_graph.png', dpi=300)

plt.show()

with open('crude_spot_prices.csv', 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(list(pivot_df.columns))
    for index, row in pivot_df.iterrows():
        writer.writerow(row.tolist())




plot_df = pivot_df.set_index('period')
plot_df.plot(figsize=(14, 8), linewidth=1.5)
plt.title('Price Change by Series Description')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend(title='Series Description', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.grid(True)
plt.savefig('series_price_change.png', dpi=150)
plt.show()

brent_data.columns = ['Original Index', 'Date', 'Price ($/bbl)']
print(brent_data[brent_data['Price ($/bbl)']== brent_data['Price ($/bbl)'].max()])
'''