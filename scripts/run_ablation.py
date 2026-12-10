"""Holdout scores of the boosting model as the feature layers are added one by one.

    python scripts/run_ablation.py --data-dir data                 # fast settings, about 3 minutes
    python scripts/run_ablation.py --data-dir data --preset tuned  # final settings, much slower
"""

import argparse
import time

from sncf_wait import boosting, config, data, evaluate, features

STEPS = [("base", "boosting on the plain row (6 lags + station, stop, usual values)"),
         ("earlier", "+ same train, 6 and 12 stops earlier"),
         ("later", "+ same train, 6 and 12 stops later"),
         ("day", "+ same station and network on that day"),
         ("context", "+ far rows, share and chain features (96 features)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--preset", choices=["fast", "tuned"], default="fast")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    params, rounds = ((config.LGB_FAST, config.LGB_FAST_ROUNDS) if args.preset == "fast"
                      else (config.LGB_TUNED, config.LGB_TUNED_ROUNDS))

    train = data.prepare(data.load_train(args.data_dir))
    stations = sorted(train["gare"].unique())
    t0 = time.time()
    train = features.build_features(train, stations)
    print(f"features built in {(time.time() - t0) / 60:.1f} min, {train.shape[1]} columns")
    fit, hold = data.time_split(train)
    fit, hold = features.add_encodings(fit, fit), features.add_encodings(fit, hold)

    rows = []
    for name, label in STEPS:
        t0 = time.time()
        cols = features.FEATURE_SETS[name]
        pred = boosting.fit_predict(fit, hold, cols, params=params, rounds=rounds)
        rows.append({**evaluate.score(hold, pred, label), "features": len(cols)})
        print(f"{label:<68} {rows[-1]['mae_testlike']:.4f}   ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if args.preset == "tuned":
        pred = boosting.fit_predict(fit, hold, cols, params=params, rounds=rounds, weight=boosting.row_weights(fit))
        rows.append({**evaluate.score(hold, pred, "+ weight 3 on the test stop numbers"), "features": len(cols)})

    table = evaluate.report(rows)
    print(table.to_string(index=False))
    table.to_csv(args.out or f"results/ablation_holdout_{args.preset}.csv", index=False)


if __name__ == "__main__":
    main()
