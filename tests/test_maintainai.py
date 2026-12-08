import csv
import json
import os
import random
import tempfile

from maintainai import (build_dataset, cusum_chart, ewma_chart, fit, monitor, rank,
                        read_long, roc_auc, slope, split_assets)
from maintainai import failcast, sensorwatch


def _series(n, shift_at=None, shift=0.0, seed=0):
    r = random.Random(seed)
    return [r.gauss(0, 1) + (shift if shift_at is not None and i >= shift_at else 0.0)
            for i in range(n)]


def _fleet(n_assets=16, seed=0):
    """Small run-to-failure fleet: vibration climbs over the last 25 cycles of failing assets."""
    r = random.Random(seed)
    rows = []
    for a in range(n_assets):
        life = r.randint(60, 90)
        fails = a % 4 != 0
        for cycle in range(1, life + 1):
            wear = max(0.0, (cycle - (life - 25)) / 25) if fails else 0.0
            rows.append({"asset_id": f"A{a:02d}", "cycle": cycle,
                         "vibration": round(2 + 1.5 * wear + r.gauss(0, 0.1), 4),
                         "temperature": round(60 + r.gauss(0, 0.5), 4),
                         "failed": int(fails and cycle == life)})
    return rows


def _write(rows, name):
    path = os.path.join(tempfile.mkdtemp(), name)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_charts_stay_quiet_in_control_and_catch_a_shift():
    quiet = _series(200, seed=1)
    assert not any(ewma_chart(quiet, 0, 1, width=3.5)) and not any(cusum_chart(quiet, 0, 1, h=10))
    shifted = _series(60, shift_at=20, shift=2.0, seed=2)
    first_ewma = ewma_chart(shifted, 0, 1, width=3.5).index(True)
    first_cusum = cusum_chart(shifted, 0, 1, h=10).index(True)
    assert 20 <= first_ewma < 30 and 20 <= first_cusum < 30


def test_monitor_flags_degrading_asset_only():
    healthy = _series(100, seed=3)
    drifting = [v + max(0.0, (i - 60) * 0.1) for i, v in enumerate(_series(100, seed=4))]
    data = {name: {"times": [str(i) for i in range(100)], "values": {"s": vals}, "failed": None}
            for name, vals in (("good", healthy), ("bad", drifting))}
    report = monitor(["s"], data, baseline=40)
    status = {a["asset_id"]: a["status"] for a in report["assets"]}
    assert status == {"bad": "alarm", "good": "ok"}
    bad = report["assets"][0]["sensors"][0]
    assert report["assets"][0]["asset_id"] == "bad" and int(bad["first_alarm"]) > 60


def test_sensorwatch_cli_exit_codes():
    rows = _fleet()
    path = _write([{k: v for k, v in row.items() if k != "failed"} for row in rows], "s.csv")
    assert sensorwatch.main(["--data", path, "--baseline", "30", "--fail-on-alarm"]) == 1
    assert sensorwatch.main(["--data", path, "--baseline", "30"]) == 0
    bad = _write([{"asset_id": "X", "cycle": 1, "vibration": "n/a"}], "bad.csv")
    assert sensorwatch.main(["--data", bad]) == 2


def test_slope_and_auc():
    assert abs(slope([1, 3, 5, 7]) - 2.0) < 1e-12
    assert slope([4.0]) == 0.0
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert roc_auc([1, 1], [0.3, 0.4]) is None


def test_labels_respect_horizon_and_censoring():
    times = [str(i) for i in range(30)]
    failing = {"times": times, "values": {"s": [float(i) for i in range(30)]},
               "failed": [0] * 29 + [1]}
    running = {"times": times, "values": {"s": [1.0] * 30}, "failed": [0] * 30}
    rows = build_dataset(["s"], {"F": failing, "R": running}, window=5, horizon=10)
    f_rows = [r for r in rows if r["asset_id"] == "F"]
    assert [r["y"] for r in f_rows] == [0] * 15 + [1] * 11  # windows end at rows 4..29
    r_rows = [r for r in rows if r["asset_id"] == "R"]
    assert len(r_rows) == 16 and all(r["y"] == 0 for r in r_rows)  # ends 4..19 only
    assert f_rows[-1]["x"] == [27.0, (2.0 ** 0.5), 1.0, 29.0]


def test_split_is_seeded_and_disjoint():
    assets = [f"A{i}" for i in range(20)]
    train, test = split_assets(assets, 0.25, seed=7)
    assert len(test) == 5 and not set(train) & set(test) and set(train) | set(test) == set(assets)
    assert split_assets(assets, 0.25, seed=7) == (train, test)
    assert split_assets(assets, 0.25, seed=8) != (train, test)


def test_fit_separates_failing_windows_and_ranks_worn_asset_first():
    path = _write(_fleet(), "h.csv")
    sensors, data = read_long(path)
    model, report = fit(sensors, data, window=10, horizon=15, step=2, seed=1, epochs=200)
    assert not set(model["train_assets"]) & set(model["test_assets"])
    assert report["test_metrics"]["roc_auc"] > 0.9
    assert report["coefficients"][0][0].startswith("vibration")
    current = {k: v for k, v in data.items() if k in ("A00", "A01")}  # A00 healthy, A01 failed
    ranked = rank(model, current)
    assert ranked[0]["asset_id"] == "A01" and ranked[0]["risk"] > ranked[1]["risk"]


def test_failcast_cli_train_and_rank(capsys):
    history = _write(_fleet(), "h.csv")
    model_path = os.path.join(tempfile.mkdtemp(), "model.json")
    assert failcast.main(["train", "--history", history, "--model", model_path,
                          "--window", "10", "--epochs", "100"]) == 0
    assert json.load(open(model_path, encoding="utf-8"))["window"] == 10
    capsys.readouterr()
    assert failcast.main(["rank", "--model", model_path, "--current", history,
                          "--json", "--top", "3", "--fail-on-risk", "0.5"]) == 1
    ranked = json.loads(capsys.readouterr().out)
    assert len(ranked) == 3 and ranked[0]["risk"] >= ranked[2]["risk"]
    assert failcast.main(["rank", "--model", model_path, "--current", "missing.csv"]) == 2
