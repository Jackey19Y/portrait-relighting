"""Export the linear cheek luminance changes for every POLAR baseline failure."""

import argparse
import csv
from pathlib import Path

STAGES = ("input", "target", "dpr", "prior", "raw", "final")
METHODS = ("dpr", "final")


def failure_rows(records):
    for record in records:
        swap = record["case"] in {"L->R", "R->L"}
        key = "flip_success" if swap else "matches_target"
        failed = [method for method in METHODS if record[f"{key}_{method}"] == "False"]
        if not failed:
            continue
        target_side = "left" if record["case"].endswith("L") else "right"
        row = {
            "subject": record["subject"],
            "case": record["case"],
            "failure_dpr": "dpr" in failed,
            "failure_iclight": "final" in failed,
            "target_side": target_side,
            "first_iclight_off_target": record["first_iclight_off_target"],
        }
        for stage in STAGES:
            for side in ("left", "right"):
                field = f"y_{side}_{stage}"
                row[field] = float(record[field])
        for stage in ("dpr", "prior", "raw", "final"):
            changes = {side: row[f"y_{side}_{stage}"] - row[f"y_{side}_input"]
                       for side in ("left", "right")}
            row[f"target_side_y_change_{stage}"] = changes[target_side]
            row[f"both_cheeks_darker_{stage}"] = all(change < 0 for change in changes.values())
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with args.results.open(newline="", encoding="utf-8") as source:
        rows = list(failure_rows(csv.DictReader(source)))
    dest = args.results.with_name("failure_luminance.csv")
    columns = ["subject", "case", "failure_dpr", "failure_iclight", "target_side",
               "first_iclight_off_target"]
    columns += [f"y_{side}_{stage}" for stage in STAGES for side in ("left", "right")]
    for stage in ("dpr", "prior", "raw", "final"):
        columns.extend([f"target_side_y_change_{stage}", f"both_cheeks_darker_{stage}"])
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} failed conditions saved to {dest}")


if __name__ == "__main__":
    main()
