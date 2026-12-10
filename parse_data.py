import argparse
import re

import pandas as pd


RAW_CSV = "The Ultimate Cars Dataset 2024.csv"
PARSED_CSV = "parsed_cars_data.csv"
RAW_ENCODING = "ISO-8859-1"
CAPACITY = "CC/Battery Capacity"
DISPLACEMENT = "Engine Displacement (cc)"
BATTERY = "Battery Capacity (kWh)"
PRICE = "Cars Prices"
NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
DASH = r"[-–—\x96\x97]"
MISSING = {"", "-", "n/a", "na", "nan", "unknown"}


def _quantity(text, unit="", *, prefix=False):
    if not isinstance(text, str):
        return None

    number = f"({NUMBER})"
    if prefix:
        pattern = rf"{unit}\s*{number}(?:\s*{DASH}\s*(?:{unit}\s*)?{number})?"
    elif unit:
        pattern = rf"{number}(?:(?:\s*{unit})?\s*{DASH}\s*{number})?\s*{unit}"
    else:
        pattern = rf"{number}(?:\s*{DASH}\s*{number})?"
    match = re.fullmatch(pattern, text.strip(), flags=re.IGNORECASE)
    if match is None:
        return None
    first, last = match.groups()
    value = float(first.replace(",", ""))
    return value if last is None else (value + float(last.replace(",", ""))) / 2


def parse_capacity(text):
    if not isinstance(text, str):
        return None, None
    cc_unit = r"cc"
    kwh_unit = r"kwh(?:\s+battery)?"
    parts = re.split(r"[/+]", text)
    if len(parts) == 1:
        return _quantity(text, cc_unit), _quantity(text, kwh_unit)
    if len(parts) == 2:
        for engine, battery in (parts, parts[::-1]):
            cc, kwh = _quantity(engine, cc_unit), _quantity(battery, kwh_unit)
            if cc is not None and kwh is not None:
                return cc, kwh
    return None, None


def parse_cc(text):
    return parse_capacity(text)[0]


def parse_horsepower(text):
    return _quantity(text, r"hp")


def parse_seats(text):
    return _quantity(text)


def parse_speed(text):
    return _quantity(text, r"km/h")


def parse_performance(text):
    return _quantity(text, r"sec")


def parse_price(text):
    value = _quantity(text, r"\$", prefix=True)
    return _quantity(text, r"usd") if value is None else value


def parse_torque(text):
    return _quantity(text, r"nm")


def extract_turbo(engine):
    if not isinstance(engine, str) or engine.strip().casefold() in MISSING:
        return None
    return "Yes" if "turbo" in engine.casefold() else "No"


def parse_data(filepath):
    data = pd.read_csv(filepath, encoding=RAW_ENCODING, dtype=str, keep_default_na=False)
    capacity_index = data.columns.get_loc(CAPACITY)
    capacity = data.pop(CAPACITY)
    displacement, battery = zip(*capacity.map(parse_capacity)) if len(data) else ((), ())
    data.insert(capacity_index, DISPLACEMENT, displacement)
    data.insert(capacity_index + 1, BATTERY, battery)
    for column, parser in {
        "HorsePower": parse_horsepower,
        "Total Speed": parse_speed,
        "Performance(0 - 100 )KM/H": parse_performance,
        PRICE: parse_price,
        "Seats": parse_seats,
        "Torque": parse_torque,
    }.items():
        data[column] = data[column].map(parser)
    data["Engines"] = data["Engines"].mask(data["Engines"].str.strip().str.casefold().isin(MISSING))
    data["Turbo"] = data["Engines"].map(extract_turbo)
    return data


def main():
    parser = argparse.ArgumentParser(description="Parse unit-labelled car specifications.")
    parser.add_argument("--input", default=RAW_CSV)
    parser.add_argument("--output", default=PARSED_CSV)
    args = parser.parse_args()
    data = parse_data(args.input)
    data.to_csv(args.output, index=False)
    print(f"Parsed {len(data)} rows to {args.output}. Blank fields by column:")
    print(data.replace(r"^\s*$", pd.NA, regex=True).isna().sum().to_string())


if __name__ == "__main__":
    main()
