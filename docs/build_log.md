Running log of what was built, what broke, and what fixed it. Written for you in six months, not for an audience — short and honest beats polished.

## [date] — Day 1: environment + first EIA API call
- Registered an EIA API key at eia.gov/opendata
- Set up the local project folder and Python environment in VS Code
- Wrote a first version of fetch_data.py

## [date] — Debugging session
- Hit `SyntaxError: unterminated triple-quoted string literal` — an unmatched `'''` somewhere in the file. Found it by counting `'''` occurrences until one didn't have a pair.
- Hit `API_KEY_MISSING` even with a `.env` file present — python-dotenv wasn't picking it up. Fixed by [confirm and fill in: was it the Windows hidden .env.txt extension, or a working-directory mismatch?]
- Moved the API key fully into `.env`, confirmed it's excluded via `.gitignore`.

## [date] — First real data pull
- Got a working response from `petroleum/pri/spt` — Brent, WTI, and nine US refined-product spot price series, 2020–present.
- Ran `.unique()` on `series-description` to see what's actually in the dataset rather than assume.
- Finding: no Dubai crude, no TTF, no JKM here — those are proprietary Platts/ICE/DME data, not free anywhere. Henry Hub isn't in this endpoint either — it's under a separate `natural-gas` API route.
- Decision: v0 data set is Brent + WTI + Henry Hub, not the original five commodities from the playbook.

## 23 Dec 2026 — First LSTM run on real data (v1)
- Refreshed the EIA data to 15 Dec 2026 and ran `preprocess.py`, then `lstm_train.py`.
- Hit `KeyError: missing brent_vol22...`: the script expected the simple preprocessing column names. Fixed by using `_vol_22d` in `FEATURES`.
- Result on 1,082 test days (May 2022 to Dec 2026): LSTM 54.1%, logistic regression 52.9%, always-up 50.6%, luck band +/-3.0%. Not a real edge over logistic regression.

## 25 Dec 2026 — No-WTI run (v2_no_wti) and timing check
*Run and written up by Claude at my request, using the JAX backend for Keras (v1 used PyTorch).*
- Same script and settings as v1, without `wti_ret_1d` and `wti_vol_22d`: LSTM 50.4%, logistic regression 49.7%, always-up 50.6%. No edge.
- Repeated over 5 seeds (1, 7, 13, 42, 99): with WTI the LSTM averaged 53.5% (52.3 to 55.1); without WTI 50.1% (49.7 to 50.8).
- Correlation of returns, 1997 to 2026: WTI today with Brent tomorrow +0.16; Brent today with WTI tomorrow -0.03. The link only runs one way.
- That link has faded: +0.30 (1997-2007), +0.23 (2008-2017), +0.03 (2018-2026).
- Reading: the edge comes from WTI, and fits WTI's price being recorded later in the day than Brent's. Not proven: the EIA price times still need checking.
- Next: `baseline.py` with year-by-year walk-forward testing.

## [date] — your next entry