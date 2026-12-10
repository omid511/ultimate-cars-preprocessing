import argparse

import pandas as pd

from parse_data import PARSED_CSV


CLEANED_CSV = "preprocessed_cars_data.csv"
TEXT_COLUMNS = ("Company Names", "Cars Names", "Engines", "Fuel Types", "Turbo")
FUEL_NAMES = {
    "diesel": "Diesel",
    "petrol": "Petrol",
    "plug in hyrbrid": "Plug-in Hybrid",
    "plug-in hybrid": "Plug-in Hybrid",
}


def preprocess_data(filepath):
    data = pd.read_csv(
        filepath,
        dtype=dict.fromkeys(TEXT_COLUMNS, str),
        keep_default_na=False,
        na_values=[""],
    )
    for column in data.select_dtypes(include=["object", "string"]):
        values = data[column].str.strip()
        data[column] = values.mask(values.eq(""))

    fuel = data["Fuel Types"]
    data["Fuel Types"] = fuel.str.casefold().map(FUEL_NAMES).fillna(fuel)
    complete = data.notna().all(axis=1)
    return data.loc[~(complete & data.duplicated())]


def main():
    parser = argparse.ArgumentParser(description="Clean parsed car data without changing prices.")
    parser.add_argument("--input", default=PARSED_CSV)
    parser.add_argument("--output", default=CLEANED_CSV)
    args = parser.parse_args()
    data = preprocess_data(args.input)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data)} cleaned rows to {args.output}.")


if __name__ == "__main__":
    main()
