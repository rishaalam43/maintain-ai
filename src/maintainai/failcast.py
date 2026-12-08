"""failcast - failure-risk forecasting and maintenance prioritisation.

Learns from run-to-failure history in the same long format that sensorwatch
reads, plus a `failed` column: 1 on the row of the cycle at which the asset
failed, 0 elsewhere. Assets whose `failed` column is all 0 are still running
(right-censored). Rows after an asset's first failure are ignored.

For every asset a window of the last W rows is slid along its history and
summarised per sensor by mean, standard deviation, least-squares slope (per
row) and last value. A window ending at row e is labelled 1 when the failure
row f satisfies f - e <= H (failure within the next H cycles), else 0. For
censored assets only windows with at least H observed rows after them are
kept, since their label is otherwise unknown.

The classifier is a from-scratch logistic regression: features standardised
with training means and standard deviations, full-batch gradient descent with
an L2 penalty. Assets, not windows, are split into train and test sets with a
seeded shuffle, so no asset contributes to both. `rank` scores the latest
window of every asset in a current-state file.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from .sensorwatch import read_long

STATS = ("mean", "std", "slope", "last")


def slope(values: Sequence[float]) -> float:
    """Least-squares slope of values against 0, 1, ..., n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den


def window_features(values: Dict[str, List[float]], sensors: Sequence[str],
                    end: int, window: int) -> List[float]:
    """Mean, std, slope and last value per sensor over rows end-window+1..end."""
    feats: List[float] = []
    for name in sensors:
        w = values[name][end - window + 1:end + 1]
        mean = sum(w) / len(w)
        std = math.sqrt(sum((v - mean) ** 2 for v in w) / len(w))
        feats += [mean, std, slope(w), w[-1]]
    return feats


def feature_names(sensors: Sequence[str]) -> List[str]:
    return [f"{s}_{stat}" for s in sensors for stat in STATS]


def build_dataset(sensors: Sequence[str], data: Dict[str, Dict], window: int = 20,
                  horizon: int = 20, step: int = 1) -> List[Dict]:
    """Labelled windows: [{"asset_id", "end", "x", "y"}, ...]."""
    rows = []
    for asset, rec in data.items():
        if rec["failed"] is None:
            raise ValueError("history needs a 'failed' column (1 at the failure cycle)")
        fail = next((i for i, f in enumerate(rec["failed"]) if f == 1), None)
        last = len(rec["times"]) - 1 if fail is None else fail
        for end in range(window - 1, last + 1, step):
            if fail is None:
                if end + horizon > last:
                    break
                label = 0
            else:
                label = 1 if fail - end <= horizon else 0
            rows.append({"asset_id": asset, "end": rec["times"][end],
                         "x": window_features(rec["values"], sensors, end, window), "y": label})
    return rows


def split_assets(assets: Sequence[str], test_fraction: float = 0.25,
                 seed: int = 0) -> Tuple[List[str], List[str]]:
    """Seeded asset-level split; returns (train_assets, test_assets)."""
    order = sorted(assets)
    random.Random(seed).shuffle(order)
    n_test = max(1, round(len(order) * test_fraction))
    if n_test >= len(order):
        raise ValueError("need at least two assets to split into train and test")
    return sorted(order[n_test:]), sorted(order[:n_test])


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def standardize_params(X: List[List[float]]) -> Tuple[List[float], List[float]]:
    n, d = len(X), len(X[0])
    means = [sum(r[j] for r in X) / n for j in range(d)]
    sds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in X) / n) or 1.0 for j in range(d)]
    return means, sds


def train_logistic(X: List[List[float]], y: List[int], lr: float = 0.5, epochs: int = 400,
                   l2: float = 0.01) -> Tuple[List[float], float]:
    """Full-batch gradient descent on mean log-loss + (l2 / 2) * ||w||^2.
    X must already be standardised. Returns (weights, bias)."""
    n, d = len(X), len(X[0])
    w, b = [0.0] * d, 0.0
    for _ in range(epochs):
        grad_w, grad_b = [0.0] * d, 0.0
        for row, target in zip(X, y):
            err = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, row))) - target
            grad_b += err
            for j in range(d):
                grad_w[j] += err * row[j]
        w = [wj - lr * (gj / n + l2 * wj) for wj, gj in zip(w, grad_w)]
        b -= lr * grad_b / n
    return w, b


def predict(model: Dict, x: Sequence[float]) -> float:
    """Failure probability for one raw (unstandardised) feature vector."""
    z = [(v - m) / s for v, m, s in zip(x, model["means"], model["sds"])]
    return _sigmoid(model["bias"] + sum(w * v for w, v in zip(model["weights"], z)))


def roc_auc(y: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """ROC AUC via the rank-sum statistic, averaging ranks of ties."""
    pairs = sorted(zip(scores, y))
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        rank_sum += avg_rank * sum(label for _, label in pairs[i:j])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def evaluate(y: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> Dict:
    tp = sum(1 for t, s in zip(y, scores) if t == 1 and s >= threshold)
    fp = sum(1 for t, s in zip(y, scores) if t == 0 and s >= threshold)
    fn = sum(1 for t, s in zip(y, scores) if t == 1 and s < threshold)
    tn = len(y) - tp - fp - fn
    return {"precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "roc_auc": roc_auc(y, scores), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def fit(sensors: Sequence[str], data: Dict[str, Dict], window: int = 20, horizon: int = 20,
        step: int = 1, test_fraction: float = 0.25, seed: int = 0, lr: float = 0.5,
        epochs: int = 400, l2: float = 0.01, threshold: float = 0.5) -> Tuple[Dict, Dict]:
    """Train on train assets, evaluate on held-out assets. Returns (model, report)."""
    rows = build_dataset(sensors, data, window, horizon, step)
    train_ids, test_ids = split_assets(list(data), test_fraction, seed)
    train = [r for r in rows if r["asset_id"] in set(train_ids)]
    test = [r for r in rows if r["asset_id"] in set(test_ids)]
    if not train or not test:
        raise ValueError("not enough windows; reduce --window or --horizon")
    means, sds = standardize_params([r["x"] for r in train])
    Xs = [[(v - m) / s for v, m, s in zip(r["x"], means, sds)] for r in train]
    weights, bias = train_logistic(Xs, [r["y"] for r in train], lr, epochs, l2)
    model = {"sensors": list(sensors), "window": window, "horizon": horizon,
             "features": feature_names(sensors), "means": means, "sds": sds,
             "weights": weights, "bias": bias, "threshold": threshold,
             "train_assets": train_ids, "test_assets": test_ids}
    scores = [predict(model, r["x"]) for r in test]
    report = {"windows": {"train": len(train), "test": len(test),
                          "test_positive": sum(r["y"] for r in test)},
              "assets": {"train": len(train_ids), "test": len(test_ids)},
              "test_metrics": evaluate([r["y"] for r in test], scores, threshold),
              "coefficients": sorted(zip(model["features"], weights),
                                     key=lambda p: abs(p[1]), reverse=True)}
    return model, report


def rank(model: Dict, data: Dict[str, Dict]) -> List[Dict]:
    """Score the latest window of every asset, highest failure risk first.
    `driver` is the feature adding most to the risk (weight * standardised value)."""
    window, out = model["window"], []
    for asset, rec in data.items():
        n = len(rec["times"])
        if n < window:
            continue
        x = window_features(rec["values"], model["sensors"], n - 1, window)
        contrib = [w * (v - m) / s for w, v, m, s
                   in zip(model["weights"], x, model["means"], model["sds"])]
        top = max(range(len(contrib)), key=lambda j: contrib[j])
        out.append({"asset_id": asset, "last": rec["times"][-1], "risk": predict(model, x),
                    "driver": model["features"][top] if contrib[top] > 0 else "-"})
    out.sort(key=lambda r: (-r["risk"], r["asset_id"]))
    return out


def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def render_report(report: Dict, horizon: int) -> str:
    m, w = report["test_metrics"], report["windows"]
    lines = [f"assets: {report['assets']['train']} train, {report['assets']['test']} test "
             f"(no asset in both)",
             f"windows: {w['train']} train, {w['test']} test "
             f"({w['test_positive']} test windows fail within {horizon} cycles)", "",
             f"test precision  {_fmt(m['precision'])}",
             f"test recall     {_fmt(m['recall'])}",
             f"test ROC AUC    {_fmt(m['roc_auc'])}",
             f"confusion       tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']}", "",
             "largest coefficients (standardised features):"]
    for name, coef in report["coefficients"][:5]:
        lines.append(f"  {name:<20} {coef:+.3f}")
    return "\n".join(lines)


def render_rank(ranked: List[Dict], threshold: float) -> str:
    width = max(5, max(len(r["asset_id"]) for r in ranked))
    lines = [f"{'rank':>4}  {'asset':<{width}}  {'last':>6}  {'risk':>6}  flag  driver"]
    for i, r in enumerate(ranked, start=1):
        flag = "HIGH" if r["risk"] >= threshold else ""
        lines.append(f"{i:>4}  {r['asset_id']:<{width}}  {r['last']:>6}  {r['risk']:>6.3f}  "
                     f"{flag:<4}  {r['driver']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="failcast", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train and evaluate on run-to-failure history")
    t.add_argument("--history", required=True, help="long CSV with a 'failed' column")
    t.add_argument("--model", default="model.json", help="output path (default model.json)")
    t.add_argument("--window", type=int, default=20, help="rows per window (default 20)")
    t.add_argument("--horizon", type=int, default=20, help="H, cycles ahead (default 20)")
    t.add_argument("--step", type=int, default=1, help="rows between windows (default 1)")
    t.add_argument("--test-fraction", type=float, default=0.25)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--lr", type=float, default=0.5)
    t.add_argument("--epochs", type=int, default=400)
    t.add_argument("--l2", type=float, default=0.01)
    t.add_argument("--threshold", type=float, default=0.5)
    t.add_argument("--json", action="store_true")
    r = sub.add_parser("rank", help="rank assets in a current-state file by failure risk")
    r.add_argument("--model", default="model.json")
    r.add_argument("--current", required=True, help="long CSV of recent sensor readings")
    r.add_argument("--top", type=int, help="show only the N riskiest assets")
    r.add_argument("--json", action="store_true")
    r.add_argument("--fail-on-risk", type=float, metavar="P",
                   help="exit with status 1 when any asset's risk is at least P")
    args = p.parse_args(argv)
    try:
        if args.command == "train":
            if args.window < 2 or args.horizon < 1 or args.step < 1:
                raise ValueError("--window must be >= 2, --horizon and --step >= 1")
            sensors, data = read_long(args.history)
            model, report = fit(sensors, data, args.window, args.horizon, args.step,
                                args.test_fraction, args.seed, args.lr, args.epochs,
                                args.l2, args.threshold)
            with open(args.model, "w", encoding="utf-8") as fh:
                json.dump(model, fh, indent=2)
            print(json.dumps(report, indent=2) if args.json
                  else render_report(report, args.horizon) + f"\n\nmodel saved to {args.model}")
            return 0
        with open(args.model, encoding="utf-8") as fh:
            model = json.load(fh)
        _, data = read_long(args.current, sensors=model["sensors"])
        ranked = rank(model, data)
        if not ranked:
            raise ValueError(f"no asset has at least {model['window']} rows")
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    shown = ranked[:args.top] if args.top else ranked
    print(json.dumps(shown, indent=2) if args.json else render_rank(shown, model["threshold"]))
    breach = args.fail_on_risk is not None and ranked[0]["risk"] >= args.fail_on_risk
    return 1 if breach else 0


if __name__ == "__main__":
    raise SystemExit(main())
