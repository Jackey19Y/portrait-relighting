"""Prepare per-person exposure comparisons and randomized review sheets."""
import json
import random
from statistics import mean

from scripts.run_exposure_validation import OUT, COLOR, read_csv, write_csv, read_rgb, save_panel, write_json


def angle_changes(records, people):
    rows = []
    for who in people:
        for side in (-1, 1):
            for group in ("A", "B"):
                small = records[who, 25 * side, group]
                large = records[who, 50 * side, group]

                def contrast(row, prefix=""):
                    return side * (float(row[prefix + "right"]) - float(row[prefix + "left"])) / 2

                predicted = contrast(large) - contrast(small)
                measured = contrast(large, "target_") - contrast(small, "target_")
                rows.append(dict(subject=who, side="L" if side < 0 else "R", group=group,
                                 predicted_gain=predicted, measured_gain=measured,
                                 gain_error=predicted - measured))
    write_csv(OUT / "angle_changes.csv", rows)


def prepare(dataset):
    rows = read_csv(OUT / f"{dataset}.csv")
    records = {(r["subject"], int(r["angle"]), r["group"]): r for r in rows}
    people = sorted({r["subject"] for r in rows})
    if dataset == "yale":
        angle_changes(records, people)
    angles = sorted({int(r["angle"]) for r in rows})
    paired = []
    panels = []
    folder = OUT / "review"
    folder.mkdir(exist_ok=True)
    key_path = OUT / f"{dataset}_review_key.json"
    key = json.loads(key_path.read_text()) if key_path.exists() else {}
    for who in people:
        source = OUT / f"{who}_0.png" if dataset == "yale" else COLOR / "subjects" / who / "F.png"
        errors = {}
        for group in "AB":
            cases = [records[who, a, group] for a in angles]
            errors[group] = mean(float(r["e"]) for r in cases)
        paired.append(dict(subject=who, original=errors["A"], adjusted=errors["B"],
                           delta=errors["B"] - errors["A"]))
        for angle in angles:
            case = f"{dataset}_{who}_{angle}"
            if case not in key:
                key[case] = random.SystemRandom().sample(["A", "B"], 2)
            paths = [OUT / f"{case}_{group}.png" for group in key[case]]
            panels.append((case, [(read_rgb(p), "") for p in [source, *paths]]))
    write_json(key_path, key)
    write_csv(OUT / f"{dataset}_people.csv", paired)
    for i in range(0, len(panels), 6):
        save_panel(folder / f"{dataset}_{1+i//6}.png", ("Source", "X", "Y"), panels[i:i+6], size=(210, 250))
    return list(key)


if __name__ == "__main__":
    cases = prepare("yale") + prepare("polar")
    template = OUT / "review/votes.csv"
    if not template.exists():
        write_csv(template, [dict(observer=person, case=case, natural_X_Y_tie="", identity_X_Y_tie="",
                                  clipped_or_too_dark="", notes="") for person in (1, 2, 3) for case in cases])
