"""Check archived A2 summaries using only the Python standard library."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

METRICS = Path(__file__).resolve().parents[1] / "results" / "metrics"


def read_rows(filename):
    with (METRICS / filename).open(newline="") as file:
        return list(csv.DictReader(file))


def verify(rows, filename, keys, prefix):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)

    for summary in read_rows(filename):
        group = tuple(summary[key] for key in keys)
        trials = groups.pop(group)
        for metric in ("Matches", "Inliers", "Inlier_Ratio", "Runtime"):
            column = prefix + metric
            if metric == "Runtime" and not prefix:
                continue
            average = mean(float(row[metric]) for row in trials)
            if not isclose(average, float(summary[column]), abs_tol=1e-12):
                raise ValueError(f"{filename} {group} {column} differs from {average}")
    if groups:
        raise ValueError(f"{filename} missing groups: {list(groups)}")


if __name__ == "__main__":
    for experiment in ("rotation", "scaling", "noise", "blur", "brightness"):
        rows = read_rows(f"{experiment}_results.csv")
        verify(rows, f"{experiment}_summary.csv", ("Representation", "Parameter"), "Avg_")
        if experiment == "rotation":
            verify(rows, "summary_results_10_scenes.csv", ("Representation",), "")
        print(f"{experiment}: verified means for {len(rows)} trials")
