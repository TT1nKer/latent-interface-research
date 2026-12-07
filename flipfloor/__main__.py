"""python -m flipfloor outcomes.csv --baseline COL --update COL [COL ...] --floor COL COL [COL ...]"""
import argparse
import csv
import json

import numpy as np

from .report import flip_report


def column(rows, name):
    try:
        return np.array([int(float(row[name])) != 0 for row in rows])
    except KeyError:
        raise SystemExit(f"No column named {name!r}. Columns: {', '.join(rows[0])}")
    except ValueError:
        raise SystemExit(f"Column {name!r} must hold 0/1 success values on every row")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m flipfloor", description=(
        "Compare a policy update's per-start flips with content-free perturbations on the same starts. "
        "The CSV has one row per start and one 0/1 success column per arm."))
    parser.add_argument("csv")
    parser.add_argument("--baseline", required=True, help="success column of the unchanged policy")
    parser.add_argument("--update", nargs="+", required=True, help="success column(s) of the updated policy")
    parser.add_argument("--floor", nargs="+", required=True, help="success columns of two or more perturbed copies")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("The CSV has no rows")
    report = flip_report(column(rows, args.baseline),
                         np.stack([column(rows, name) for name in args.update], axis=1),
                         np.stack([column(rows, name) for name in args.floor], axis=1),
                         draws=args.draws, seed=args.seed)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report)


if __name__ == "__main__":
    main()
