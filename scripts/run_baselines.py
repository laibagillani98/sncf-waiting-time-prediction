"""Holdout scores of the reference models: always 0, median table, median-class forest.

    python scripts/run_baselines.py --data-dir data            # about 3 minutes
    python scripts/run_baselines.py --data-dir data --no-forest
"""

import argparse
import time

import pandas as pd

from sncf_wait import baselines, data, evaluate, forest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--no-forest", action="store_true", help="skip the forest (the slow part)")
    ap.add_argument("--out", default="results/baselines_holdout.csv")
    args = ap.parse_args()

    train = data.prepare(data.load_train(args.data_dir))
    stations = sorted(train["gare"].unique())
    train["gare_id"] = pd.Categorical(train["gare"], categories=stations).codes
    fit, hold = data.time_split(train)
    print(f"fit rows {len(fit):,} | holdout rows {len(hold):,} | test-like holdout rows {int(hold['testlike'].sum()):,}")

    rows = [evaluate.score(hold, baselines.always_zero(hold), "always 0"),
            evaluate.score(hold, baselines.median_table(fit, hold), "median table (station + stop)")]
    if not args.no_forest:
        t0 = time.time()
        rows.append(evaluate.score(hold, forest.fit_predict(fit, hold), "median-class random forest"))
        print(f"forest: {(time.time() - t0) / 60:.1f} min")
    table = evaluate.report(rows)
    print(table.to_string(index=False))
    table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
