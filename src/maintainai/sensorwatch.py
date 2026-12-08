"""sensorwatch - condition monitoring for equipment sensor time series.

Reads a long-format CSV with one row per asset and cycle (columns asset_id,
cycle or timestamp, one numeric column per sensor). For every asset and sensor
it estimates the in-control mean and standard deviation from an initial
baseline window, then runs two statistical process control charts on the
points that follow:

* EWMA chart: z_t = lam * x_t + (1 - lam) * z_(t-1), started at the baseline
  mean, with exact time-varying limits
  mean +/- L * sd * sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t))).
  Defaults: lam = 0.2, L = 3.5.
* Two-sided tabular CUSUM on u_t = (x_t - mean) / sd:
  C+ = max(0, C+ + u_t - k), C- = max(0, C- - u_t - k). A signal is raised
  when either sum exceeds h, after which both restart at zero.
  Defaults: k = 0.5 (tuned to a sustained shift of about one sd), h = 10.

The textbook limits (L = 3, h = 5) assume the in-control mean and sd are known
exactly. Here they are estimated from a short baseline (default 40 points),
and that estimation error alone makes the textbook limits raise frequent false
alarms, so the defaults are wider. Tune them with --L, --h and --baseline.

A sensor is "alarm" when both charts signalled, "watch" when only one did and
"ok" otherwise. An asset takes the worst status of its sensors.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from typing import Dict, List, Optional, Sequence, Tuple

LAMBDA, L_SIGMA = 0.2, 3.5
CUSUM_K, CUSUM_H = 0.5, 10.0
BASELINE = 40
SEVERITY = {"alarm": 0, "watch": 1, "ok": 2, "short": 3}
ID_COL = "asset_id"
MARKER_COL = "failed"


def _sort_key(times: List[str]):
    """Sort numerically when every time value is a number, otherwise as text
    (ISO-8601 timestamps sort correctly as text)."""
    try:
        [float(t) for t in times]
    except ValueError:
        return lambda t: t
    return float


def read_long(path: str, time_col: Optional[str] = None,
              sensors: Optional[Sequence[str]] = None) -> Tuple[List[str], Dict[str, Dict]]:
    """Read a long-format sensor CSV.

    Returns (sensor names, {asset_id: {"times": [...], "values": {sensor: [...]},
    "failed": [...] or None}}), each asset sorted by time. Sensors default to
    every column except asset_id, the time column and the optional `failed`
    marker. Every sensor cell must be numeric.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        if ID_COL not in fields:
            raise ValueError(f"{path} has no '{ID_COL}' column")
        if time_col is None:
            time_col = next((c for c in ("cycle", "timestamp") if c in fields), None)
            if time_col is None:
                raise ValueError(f"{path} needs a 'cycle' or 'timestamp' column")
        elif time_col not in fields:
            raise ValueError(f"time column '{time_col}' not found in {path}")
        names = list(sensors) if sensors else [
            c for c in fields if c not in (ID_COL, time_col, MARKER_COL)]
        missing = [c for c in names if c not in fields]
        if missing or not names:
            raise ValueError(f"sensor columns not found in {path}: {missing or 'none'}")
        has_marker = MARKER_COL in fields
        rows: Dict[str, List[Tuple[str, List[float], int]]] = {}
        for line, row in enumerate(reader, start=2):
            try:
                vals = [float(row[n]) for n in names]
                flag = int(float(row[MARKER_COL] or 0)) if has_marker else 0
            except (TypeError, ValueError):
                raise ValueError(f"{path} line {line}: non-numeric or empty sensor value") from None
            rows.setdefault(row[ID_COL], []).append((row[time_col], vals, flag))
    if not rows:
        raise ValueError(f"{path} has no data rows")
    data: Dict[str, Dict] = {}
    for asset, items in rows.items():
        key = _sort_key([t for t, _, _ in items])
        items.sort(key=lambda item: key(item[0]))
        data[asset] = {
            "times": [t for t, _, _ in items],
            "values": {n: [v[i] for _, v, _ in items] for i, n in enumerate(names)},
            "failed": [f for _, _, f in items] if has_marker else None,
        }
    return names, data


def mean_sd(values: Sequence[float]) -> Tuple[float, float]:
    """Sample mean and standard deviation (n - 1 denominator)."""
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return mean, math.sqrt(var)


def ewma_chart(values: Sequence[float], mean: float, sd: float,
               lam: float = LAMBDA, width: float = L_SIGMA) -> List[bool]:
    """EWMA control chart; True where the statistic is outside its limits."""
    z, out = mean, []
    for t, x in enumerate(values, start=1):
        z = lam * x + (1 - lam) * z
        limit = width * sd * math.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
        out.append(abs(z - mean) > limit)
    return out


def cusum_chart(values: Sequence[float], mean: float, sd: float,
                k: float = CUSUM_K, h: float = CUSUM_H) -> List[bool]:
    """Two-sided tabular CUSUM; True where a signal is raised (sums then reset)."""
    hi = lo = 0.0
    out = []
    for x in values:
        u = (x - mean) / sd
        hi = max(0.0, hi + u - k)
        lo = max(0.0, lo - u - k)
        signal = hi > h or lo > h
        if signal:
            hi = lo = 0.0
        out.append(signal)
    return out


def monitor_series(values: Sequence[float], baseline: int = BASELINE, lam: float = LAMBDA,
                   width: float = L_SIGMA, k: float = CUSUM_K, h: float = CUSUM_H) -> Dict:
    """Calibrate on the first `baseline` points and chart the rest.

    Returns baseline mean/sd, alarm counts, the index (into `values`) of the
    first alarm from either chart, and the sensor status.
    """
    if baseline < 2:
        raise ValueError("baseline must be at least 2 points")
    mean, sd = mean_sd(values[:baseline])
    sd = sd if sd > 0 else 1e-9
    rest = values[baseline:]
    ewma = ewma_chart(rest, mean, sd, lam, width)
    cusum = cusum_chart(rest, mean, sd, k, h)
    first = next((i for i, (a, b) in enumerate(zip(ewma, cusum)) if a or b), None)
    n_ewma, n_cusum = sum(ewma), sum(cusum)
    fired = (n_ewma > 0) + (n_cusum > 0)
    return {
        "baseline_mean": mean, "baseline_sd": sd,
        "ewma_alarms": n_ewma, "cusum_alarms": n_cusum,
        "first_alarm_index": None if first is None else baseline + first,
        "status": ("ok", "watch", "alarm")[fired],
    }


def monitor(sensors: Sequence[str], data: Dict[str, Dict], baseline: int = BASELINE,
            lam: float = LAMBDA, width: float = L_SIGMA, k: float = CUSUM_K,
            h: float = CUSUM_H) -> Dict:
    """Run both charts for every asset and sensor and summarise the fleet."""
    assets = []
    for asset, rec in data.items():
        n = len(rec["times"])
        entry = {"asset_id": asset, "cycles": n, "status": "short", "sensors": []}
        if n > baseline:
            for name in sensors:
                res = monitor_series(rec["values"][name], baseline, lam, width, k, h)
                idx = res.pop("first_alarm_index")
                res["first_alarm"] = None if idx is None else rec["times"][idx]
                entry["sensors"].append({"sensor": name, **res})
            entry["status"] = min((s["status"] for s in entry["sensors"]), key=SEVERITY.get)
        assets.append(entry)
    assets.sort(key=lambda a: (SEVERITY[a["status"]], a["asset_id"]))
    counts = {s: sum(a["status"] == s for a in assets) for s in SEVERITY}
    return {
        "settings": {"baseline": baseline, "ewma_lambda": lam, "ewma_L": width,
                     "cusum_k": k, "cusum_h": h},
        "sensors": list(sensors), "counts": counts, "assets": assets,
    }


def render(report: Dict) -> str:
    c = report["counts"]
    lines = [f"assets: {len(report['assets'])}  alarm: {c['alarm']}  watch: {c['watch']}  "
             f"ok: {c['ok']}" + (f"  too short: {c['short']}" if c["short"] else ""),
             "cell = first alarm [EWMA points out / CUSUM signals], - = no alarm", ""]
    width = max(5, max(len(a["asset_id"]) for a in report["assets"]))
    cols = [max(14, len(s)) for s in report["sensors"]]
    lines.append(f"{'asset':<{width}}  {'status':<6}  {'cycles':>6}  "
                 + "  ".join(f"{s:<{w}}" for s, w in zip(report["sensors"], cols)))
    for a in report["assets"]:
        cells = []
        for s, w in zip(a["sensors"], cols):
            cell = "-" if s["first_alarm"] is None else (
                f"{s['first_alarm']} [{s['ewma_alarms']}/{s['cusum_alarms']}]")
            cells.append(f"{cell:<{w}}")
        lines.append(f"{a['asset_id']:<{width}}  {a['status']:<6}  {a['cycles']:>6}  "
                     + "  ".join(cells))
    return "\n".join(line.rstrip() for line in lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sensorwatch", description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="long-format sensor CSV")
    p.add_argument("--time-col", help="time column (default: cycle, else timestamp)")
    p.add_argument("--sensors", help="comma-separated sensor columns (default: all others)")
    p.add_argument("--baseline", type=int, default=BASELINE,
                   help=f"points per asset used to calibrate (default {BASELINE})")
    p.add_argument("--lam", type=float, default=LAMBDA, help="EWMA smoothing (default 0.2)")
    p.add_argument("--L", type=float, default=L_SIGMA, dest="width",
                   help="EWMA limit width in sd (default 3.5)")
    p.add_argument("--k", type=float, default=CUSUM_K, help="CUSUM allowance (default 0.5)")
    p.add_argument("--h", type=float, default=CUSUM_H, help="CUSUM decision limit (default 10)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--fail-on-alarm", action="store_true",
                   help="exit with status 1 when any asset is in alarm")
    args = p.parse_args(argv)
    try:
        if not 0 < args.lam <= 1:
            raise ValueError("--lam must be in (0, 1]")
        sensors = args.sensors.split(",") if args.sensors else None
        names, data = read_long(args.data, args.time_col, sensors)
        report = monitor(names, data, args.baseline, args.lam, args.width, args.k, args.h)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 1 if args.fail_on_alarm and report["counts"]["alarm"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
