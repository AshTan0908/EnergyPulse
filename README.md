# EnergyPulse

A personal project testing whether open sourced public data can tell us if the oil prices will rise the next day. It pulls and collates data from US-sourced EIA public data through an API connection, cleans them, trains the model, and displays the data on a dashboard.

**Status:** first working version. The model scored 54.1% on 1,082 test days, against 50.6% for always guessing "up". The lead disappears without US oil prices, so it is not a proven way to predict oil.

## Setup
pip install -r requirements.txt

Add a `.env` file with `EIA_API_KEY=your_key_here` (free at eia.gov/opendata).

## Progress
See `docs/build_log.md`.