"""Regenerate the synthetic example files (seeded, so the output is identical every run).

history.csv  40 assets: 32 run to failure, 8 still running when observation stopped.
current.csv  15 assets observed for 100 cycles; C03, C07, C11 and C14 are degrading.

Each asset has its own healthy operating level plus Gaussian noise. Assets that
fail degrade gradually over their final 25-45 cycles, following one of three
failure modes (bearing wear, overheating, seal leak) that load the vibration,
temperature and pressure sensors differently. All data are synthetic.
"""
import csv
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["asset_id", "cycle", "vibration", "temperature", "pressure"]
# change at full degradation: (vibration mm/s, temperature C, pressure kPa)
MODES = {"bearing": (1.4, 3.0, -1.0), "overheat": (0.4, 7.0, -1.5), "leak": (0.2, 1.5, -6.0)}


def simulate(r, asset, n_cycles, failure_cycle=None, ramp=35):
    """Rows for one asset; degradation ramps up over `ramp` cycles before failure_cycle."""
    base = (r.gauss(2.0, 0.15), r.gauss(65.0, 2.0), r.gauss(100.0, 3.0))
    noise = (0.12, 0.8, 1.2)
    effect = MODES[r.choice(sorted(MODES))]
    severity = r.uniform(0.8, 1.2)
    rows = []
    for cycle in range(1, n_cycles + 1):
        health = 0.0
        if failure_cycle is not None and cycle > failure_cycle - ramp:
            health = ((cycle - (failure_cycle - ramp)) / ramp) ** 1.5
        values = [round(b + severity * e * health + r.gauss(0, s), 3)
                  for b, e, s in zip(base, effect, noise)]
        rows.append([asset, cycle] + values)
    return rows


def write(path, rows, extra=()):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS + list(extra))
        writer.writerows(rows)


def main():
    r = random.Random(42)
    history = []
    censored = set(r.sample(range(1, 41), 8))
    for i in range(1, 41):
        asset = f"H{i:02d}"
        life = r.randint(70, 130)
        if i in censored:
            rows = simulate(r, asset, life)
            history += [row + [0] for row in rows]
        else:
            rows = simulate(r, asset, life, failure_cycle=life, ramp=r.randint(25, 45))
            history += [row + [1 if row[1] == life else 0] for row in rows]
    write(os.path.join(HERE, "history.csv"), history, extra=["failed"])

    current = []
    for i in range(1, 16):
        asset = f"C{i:02d}"
        if i in (3, 7, 11, 14):  # will fail 5-15 cycles after the observation window
            current += simulate(r, asset, 100, failure_cycle=100 + r.randint(5, 15), ramp=40)
        else:
            current += simulate(r, asset, 100)
    write(os.path.join(HERE, "current.csv"), current)
    print(f"history.csv: {len(history)} rows, current.csv: {len(current)} rows")


if __name__ == "__main__":
    main()
