# Data: ECB G10 euro reference rates

## Source

- **Publisher:** European Central Bank (ECB), euro foreign exchange reference rates.
- **Dataset:** full daily history since 1999, `eurofxref-hist.zip`.
- **URL:** <https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip>
- **Retrieved:** 2026-12-30.
- **Local file:** `ecb_g10_quotes.csv` (525,905 bytes).
- **SHA-256:** `3ff6d7418192d7bce2c338f7bcf43352702938a55204bae6dd1be8579df23c9a`.
- **Coverage:** 7,168 TARGET business days, 1999-01-04 to 2026-12-30.
- **Missing values:** none.

## Columns

`date, USD, JPY, GBP, CHF, AUD, NZD, CAD, NOK, SEK`

Each currency column is **units of that currency per 1 EUR** at the ECB reference fixing (around 14:15 CET). For example, `USD = 1.0597` and `JPY = 172.23` on 2026-12-30 mean EUR/USD = 1.0597 and EUR/JPY = 172.23.

The extract keeps USD plus the nine non-USD G10 currencies used in the analysis: EUR, JPY, GBP, CHF, AUD, NZD, CAD, NOK, SEK. (DKK is excluded as a tightly managed EUR peg.)

## Transformations in the pipeline

For each non-USD currency `c`, the price of one unit of `c` in USD is:

```text
cUSD = USD per EUR / c per EUR
```

EURUSD is simply the quoted USD per EUR rate. Daily simple returns are `price_t / price_{t-1} - 1`, i.e. the USD spot return from holding the foreign currency. The equal-weight G10 basket (G10 EW) is the average of the nine daily returns.

## Refresh / reproducibility

```bash
python -m fxrisk refresh-data
```

downloads the latest ECB archive, validates the G10 rows, and overwrites `ecb_g10_quotes.csv`. The published results are tied to the committed vintage above; after refreshing, update the retrieval date and SHA-256 here and rerun `python -m fxrisk run`.

## Usage terms

ECB reference rates are published for information and statistical purposes; see the ECB's website notice for terms of use. This repository redistributes a small extract with attribution for reproducible research.
