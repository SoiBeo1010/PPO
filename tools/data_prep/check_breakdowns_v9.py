"""Run the remaining S2 OR checks under the two approved exclusions."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/step2_scenario_bank"
P = 42 / (426 * 21)
N = 100_000
PAIRS = ((9, 21), (20, 21))


def outcomes(rooms):
    conflicts = [pair for pair in PAIRS if set(pair) <= rooms]
    if not conflicts:
        return {rooms: 1.0}
    result = {}
    for pair in conflicts:
        for room in pair:
            for kept, weight in outcomes(rooms - {room}).items():
                result[kept] = result.get(kept, 0.0) + weight / (2 * len(conflicts))
    return result


def tail(samples, observed):
    return float((1 + np.count_nonzero(samples >= observed - 1e-10)) / (1 + len(samples)))


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(order), 0, -1)))
    return adjusted.tolist()


def main():
    rng = np.random.default_rng(20261211)
    days = pd.read_csv(OUT / "v9_P2_breakdown_daily.csv").sort_values(["instance", "day"])
    events = pd.read_csv(OUT / "v9_P2_breakdown_events.csv")
    equipped = pd.read_excel(ROOT / "data_raw/StaticParameters.xlsx", sheet_name="Equipped", header=None)
    specialty_4 = (np.flatnonzero(equipped.iloc[3].to_numpy() == 1) + 1).tolist()
    assert equipped.shape == (27, 21) and specialty_4 == [20, 21]
    observed = np.zeros((len(days), 21), dtype=int)
    keys = {(row.instance, row.day): i for i, row in enumerate(days.itertuples())}
    for event in events.itertuples():
        observed[keys[event.instance, event.day], event.or_id - 1] = 1
    counts = observed.sum(axis=1)
    assert np.array_equal(days["count"], counts)
    assert all(not np.any(observed[:, a - 1] & observed[:, b - 1]) for a, b in PAIRS)

    # Exact OR-count distribution, including a random choice of violated pair
    # whenever both pairs are present. The other 18 rooms are independent.
    special = (9, 20, 21)
    special_weights = {}
    for k in range(4):
        for drawn in combinations(special, k):
            for kept, weight in outcomes(frozenset(drawn)).items():
                special_weights[kept] = special_weights.get(kept, 0.0) + weight * P**k * (1-P)**(3-k)
    special_count = np.bincount([len(s) for s in special_weights], weights=list(special_weights.values()))
    pmf = np.convolve(stats.binom.pmf(np.arange(19), 18, P), special_count)
    bins = np.array([pmf[0], pmf[1], pmf[2:].sum()])
    expected = len(days) * bins
    actual = np.bincount(np.minimum(2, counts), minlength=3)
    chi = np.sum((actual - expected)**2 / expected)
    gof = tail(np.sum((rng.multinomial(len(days), bins, size=N) - expected)**2 / expected, axis=1), chi)

    weekdays = days.groupby("dow")["count"].agg(["sum", "size"])
    by_weekday = stats.chi2_contingency([weekdays["sum"], 21*weekdays["size"]-weekdays["sum"]]).pvalue

    # Sparse OR cells: pool the two lowest-tail count categories only in GOF.
    # For the OR test, calibrate Pearson by simulating room labels conditional
    # on the observed number of failures per day, with the model restrictions.
    room_totals = np.zeros((N, 21), dtype=int)
    room_expected = np.zeros(21)
    for count in sorted(set(counts) - {0}):
        options, weights = [], []
        for rooms in combinations(range(1, 22), int(count)):
            kept = frozenset(rooms) & set(special)
            regular_n = count - len(kept)
            weight = special_weights.get(kept, 0) * P**regular_n * (1-P)**(18-regular_n)
            if weight:
                options.append(np.isin(np.arange(1, 22), rooms).astype(int))
                weights.append(weight)
        options = np.asarray(options)
        weights = np.asarray(weights) / sum(weights)
        n_days = int((counts == count).sum())
        room_expected += n_days * (weights @ options)
        draws = rng.choice(len(options), size=(N, n_days), p=weights)
        for j in range(n_days):
            room_totals += options[draws[:, j]]
    by_room = tail(np.sum((room_totals-room_expected)**2/room_expected, axis=1),
                   np.sum((observed.sum(axis=0)-room_expected)**2/room_expected))

    grouped = counts.reshape(6, 71)
    centered = grouped - grouped.mean(axis=1, keepdims=True)
    lag = abs(np.sum(centered[:, 1:] * centered[:, :-1]))
    lag_hits = 0
    for _ in range(N // 1000):
        permuted = rng.permuted(np.broadcast_to(centered, (1000, *centered.shape)), axis=2)
        lag_hits += np.count_nonzero(abs(np.sum(permuted[:, :, 1:] * permuted[:, :, :-1], axis=(1, 2))) >= lag-1e-10)
    by_lag = (1 + lag_hits) / (1 + N)
    before, after = observed.reshape(6, 71, 21)[:, :-1], observed.reshape(6, 71, 21)[:, 1:]
    pairs = np.bincount((2*before + after).ravel(), minlength=4).reshape(2, 2)
    fisher = stats.fisher_exact(pairs).pvalue

    names = ["GOF", "weekday", "OR", "lag1", "same_OR_next_day"]
    raw = [gof, by_weekday, by_room, by_lag, fisher]
    adjusted = [gof, *holm(raw[1:3]), *holm(raw[3:])]
    result = {
        "p": P, "specialty_4_ORs": specialty_4, "observed_daily_bins_0_1_2plus": actual.tolist(),
        "expected_daily_bins_0_1_2plus": expected.tolist(), "expected_weekly": float(7 * (pmf @ np.arange(len(pmf)))),
        "tests": {name: {"raw": float(r), "holm_within_group": a} for name, r, a in zip(names, raw, adjusted)},
        "passed": all(a >= .05 for a in adjusted),
    }
    with (OUT / "v9_P2_breakdown_approved_checks.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
