"""Fit the final model on all training data and write a submission file.

    python scripts/make_submission.py --data-dir data                    # one seed, about 10 minutes
    python scripts/make_submission.py --data-dir data --seeds 1 2 3      # the 3-seed average
    python scripts/make_submission.py --data-dir data --holdout          # also score on the holdout first
"""

import argparse
import time

from sncf_wait import boosting, config, data, evaluate, features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--features", choices=list(features.FEATURE_SETS), default="context")
    ap.add_argument("--holdout", action="store_true", help="score the model on the last 18 days first")
    ap.add_argument("--out", default="submissions/submission_context.csv")
    args = ap.parse_args()
    cols = features.FEATURE_SETS[args.features]

    train = data.prepare(data.load_train(args.data_dir))
    test, sample = data.load_test(args.data_dir)
    test = data.prepare(test)
    stations = sorted(train["gare"].unique())
    train = features.build_features(train, stations)
    test = features.build_features(test, stations)

    if args.holdout:
        t0 = time.time()
        fit, hold = data.time_split(train)
        fit, hold = features.add_encodings(fit, fit), features.add_encodings(fit, hold)
        pred = boosting.fit_predict(fit, hold, cols, seeds=args.seeds, weight=boosting.row_weights(fit))
        print("holdout:", evaluate.score(hold, pred, f"{args.features}, tuned"), f"({(time.time() - t0) / 60:.1f} min)",
              flush=True)

    t0 = time.time()
    full, test = features.add_encodings(train, train), features.add_encodings(train, test)
    rounds = int(config.LGB_TUNED_ROUNDS * 1.15)        # more rows, so a few more rounds
    pred = boosting.fit_predict(full, test, cols, rounds=rounds, seeds=args.seeds, weight=boosting.row_weights(full))
    path = data.write_submission(sample, pred, args.out)
    print(f"written {path} ({len(test):,} rows, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
