import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from parse_data import parse_data, parse_price, parse_torque
from preprocess_data import preprocess_data


FIELDS = (
    "Company Names", "Cars Names", "Engines", "CC/Battery Capacity",
    "HorsePower", "Total Speed", "Performance(0 - 100 )KM/H", "Cars Prices",
    "Fuel Types", "Seats", "Torque",
)


class CarCleaningTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "raw.csv"
        self.parsed = Path(temp.name) / "parsed.csv"

    def parse(self, *overrides):
        with self.raw.open("w", encoding="ISO-8859-1", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            defaults = dict(zip(FIELDS, (
                "Ford", "KA+", "1.2L Petrol", "1,200 cc", "70-85 hp", "165 km/h",
                "10.5 sec", "$12,000-$15,000", "Petrol", "5", "100 - 140 Nm",
            )))
            for row in overrides:
                writer.writerow(defaults | row)
        return parse_data(self.raw)

    def test_numeric_fields_and_units(self):
        data = self.parse({}, {
            "Cars Prices": "$1,100,000", "CC/Battery Capacity": "1,598 cc / 13.8 kWh",
            "Engines": "Turbo hybrid",
        }, {"CC/Battery Capacity": "40 - 58 kWh"})
        self.assertEqual(data["Cars Prices"].tolist(), [13500, 1100000, 13500])
        self.assertEqual(data.loc[0, "Torque"], 120)
        self.assertEqual(data.loc[0, "Engine Displacement (cc)"], 1200)
        self.assertEqual(data.loc[0, "HorsePower"], 77.5)
        self.assertEqual(data.loc[0, "Performance(0 - 100 )KM/H"], 10.5)
        self.assertTrue(pd.isna(data.loc[0, "Battery Capacity (kWh)"]))
        self.assertEqual(data.loc[1, "Engine Displacement (cc)"], 1598)
        self.assertEqual(data.loc[1, "Battery Capacity (kWh)"], 13.8)
        self.assertEqual(data.loc[1, "Turbo"], "Yes")
        self.assertTrue(pd.isna(data.loc[2, "Engine Displacement (cc)"]))
        self.assertEqual(data.loc[2, "Battery Capacity (kWh)"], 49)
        self.assertEqual(parse_price("$12,000–15,000"), 13500)
        self.assertEqual(parse_price("1,100,000 USD"), 1100000)
        self.assertEqual(parse_price("12,000–15,000 USD"), 13500)
        self.assertEqual(parse_torque("100 Nm–140 Nm"), 120)

    def test_ambiguous_and_missing_inputs_stay_blank(self):
        data = self.parse(
            {"CC/Battery Capacity": "1,200 / 18 kWh", "Engines": "UNKNOWN", "Cars Prices": "$12,00", "Torque": "100 - 140"},
            {"CC/Battery Capacity": "", "Engines": "", "Cars Prices": "", "Torque": ""},
            {"CC/Battery Capacity": "1,200 cc - 30 kWh", "Cars Prices": "£12,000", "Torque": "100 lb-ft - 140 Nm"},
        )
        for column in ("Engine Displacement (cc)", "Battery Capacity (kWh)", "Cars Prices", "Torque"):
            self.assertTrue(data[column].isna().all(), column)
        self.assertTrue(data.loc[:1, ["Engines", "Turbo"]].isna().all().all())

    def test_only_complete_exact_duplicates_are_removed_in_source_order(self):
        first = {
            "Company Names": " Ford ", "Cars Names": " First ",
            "CC/Battery Capacity": "1,200 cc + 9 kWh", "Fuel Types": " plug in hyrbrid ",
            "Cars Prices": "$1,100,000",
        }
        second = first | {"Cars Prices": "$12,000-$15,000"}
        incomplete = {"Cars Names": "Incomplete", "Cars Prices": "", "Fuel Types": " dIeSeL "}
        self.parse(first, second, first, incomplete, incomplete).to_csv(self.parsed, index=False)
        cleaned = preprocess_data(self.parsed)
        self.assertEqual(cleaned["Cars Names"].tolist(), ["First", "First", "Incomplete", "Incomplete"])
        self.assertEqual(cleaned["Cars Prices"].iloc[:2].tolist(), [1100000, 13500])
        self.assertTrue(cleaned["Cars Prices"].iloc[2:].isna().all())
        self.assertEqual(cleaned["Fuel Types"].tolist(), ["Plug-in Hybrid", "Plug-in Hybrid", "Diesel", "Diesel"])
