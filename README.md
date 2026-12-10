# Automotive Data Cleaning

Turn a messy car-specification CSV into an auditable dataset without changing the source or detaching prices from their rows. The [notebook walkthrough](notebooks/car_cleaning.ipynb) compares raw and parsed prices, reports missing values, and charts engine displacement and battery capacity separately.

[![Executed notebook showing car spec cleaning and separate unit distributions](docs/demo.webp)](https://github.com/omid511/ultimate-cars-preprocessing/releases/download/v0.1.0/demo.mp4)

[Watch the demo (MP4)](https://github.com/omid511/ultimate-cars-preprocessing/releases/download/v0.1.0/demo.mp4)

## Quickstart

From the repository root with Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python parse_data.py
python preprocess_data.py
python -m unittest discover -s tests
jupyter nbconvert --to notebook --execute notebooks/car_cleaning.ipynb --output-dir /tmp
```

The scripts write `parsed_cars_data.csv` and `preprocessed_cars_data.csv` by default. Both accept `--input` and `--output`. The generated CSVs are ignored; the notebook runs both stages with a temporary intermediate instead of relying on them.

## What the walkthrough shows

- `$1,100,000` remains 1,100,000 USD. The Ford KA+ range `$12,000-$15,000` becomes 13,500 USD, `1,200 cc` becomes 1,200 cc, and `100 - 140 Nm` becomes 120 Nm. A hybrid can populate both the cc and kWh columns when both magnitudes have explicit units.
- Parsing accepts correctly grouped thousands, preserves decimals, and uses the midpoint of simple same-unit ranges. Unsupported formats are left blank. Cleaning trims text, standardizes known fuel spellings, and keeps the first of any exactly matching complete rows. It does not impute values, convert currencies, or remove price outliers.
- On the supplied 1,213 rows, the parser left 2 populated price fields and 99 populated capacity fields blank because they did not match the supported formats. Both stages retained 1,213 rows. A blank cc or kWh cell can also mean the measurement does not apply; the notebook reports those blanks separately.

The [original CSV](The%20Ultimate%20Cars%20Dataset%202024.csv) is supplied as-is. Its provenance and license have not been independently verified. No derived CSV dump is distributed.
