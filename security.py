"""
security.py -- Threshold + physics + risk + early warning (Warda's part).

Reads:  sensor_data.csv
Writes: monitored_data.csv  (all original columns + 6 new columns):

    baseline_alarm  1 if reported temp < 2 or > 8 C
    expected_temp   physics-predicted temp from previous reading + door/power/t_out
    physics_error   |reported - expected|
    physics_alarm   1 if physics_error > threshold OR sustained flat-line during
                    conditions that should cause heating
    risk_score      cumulative degree-minutes outside 2-8 C (from reported)
    early_warning   1 if recent trend predicts a breach within next 5 minutes
"""

from __future__ import annotations
import numpy as np
import pandas as pd

ALPHA_HAT = 0.010
BETA_HAT  = 0.20
GAMMA_HAT = 0.08
COMP_ON_TH  = 5.2
COMP_OFF_TH = 3.8

SAFE_MIN = 2.0
SAFE_MAX = 8.0

FLAT_WINDOW     = 5
FLAT_THRESHOLD  = 0.05
T_OUT_DIFF_MIN  = 2.0

EW_WINDOW     = 5
EW_LOOKAHEAD  = 5

CSV_ORDER = [
    "scenario_id", "timestamp", "temperature", "actual_temperature",
    "outside_temperature", "humidity", "door_open", "power_status", "event_label",
    "baseline_alarm", "expected_temp", "physics_error",
    "physics_alarm", "risk_score", "early_warning",
]


def add_baseline_alarm(df: pd.DataFrame) -> pd.DataFrame:
    df["baseline_alarm"] = (
        (df["temperature"] < SAFE_MIN) | (df["temperature"] > SAFE_MAX)
    ).astype(int)
    return df


def add_physics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["scenario_id", "timestamp"]).copy()
    df["expected_temp"] = np.nan
    df["physics_error"] = np.nan

    for _, group in df.groupby("scenario_id", sort=False):
        g_idx = group.index.to_numpy()
        T_rep = group["temperature"].to_numpy()
        T_out = group["outside_temperature"].to_numpy()
        door  = group["door_open"].to_numpy()
        power = group["power_status"].to_numpy()
        n = len(T_rep)

        expected = np.zeros(n)
        expected[0] = T_rep[0]
        comp = 0
        for k in range(1, n):
            if T_rep[k - 1] > COMP_ON_TH:
                comp = 1
            elif T_rep[k - 1] < COMP_OFF_TH:
                comp = 0
            cooling   = BETA_HAT  * comp * power[k - 1]
            heat_amb  = ALPHA_HAT * (T_out[k - 1] - T_rep[k - 1])
            heat_door = GAMMA_HAT * door[k - 1]
            expected[k] = T_rep[k - 1] + heat_amb - cooling + heat_door

        df.loc[g_idx, "expected_temp"] = expected
        df.loc[g_idx, "physics_error"] = np.abs(T_rep - expected)

    return df


def choose_physics_threshold(df: pd.DataFrame) -> float:
    train_mask  = (df["scenario_id"] % 5) != 0
    normal_train = df[train_mask & (df["event_label"] == 0)]
    raw = float(np.nanpercentile(normal_train["physics_error"], 99))
    return float(np.clip(raw, 0.10, 0.50))


def set_physics_alarm(df: pd.DataFrame, error_threshold: float) -> pd.DataFrame:
    df = df.sort_values(["scenario_id", "timestamp"]).copy()
    df["physics_alarm"] = 0

    for _, group in df.groupby("scenario_id", sort=False):
        g_idx = group.index.to_numpy()
        T_rep = group["temperature"].to_numpy()
        T_out = group["outside_temperature"].to_numpy()
        err   = group["physics_error"].to_numpy()
        n = len(T_rep)

        alarm = np.zeros(n, dtype=int)
        alarm[err > error_threshold] = 1

        for k in range(FLAT_WINDOW - 1, n):
            window = T_rep[k - FLAT_WINDOW + 1:k + 1]
            if (window.max() - window.min()) < FLAT_THRESHOLD:
                if (T_out[k] - T_rep[k]) > T_OUT_DIFF_MIN:
                    alarm[k] = 1

        df.loc[g_idx, "physics_alarm"] = alarm

    return df


def add_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["scenario_id", "timestamp"]).copy()
    df["risk_score"] = 0.0

    for _, group in df.groupby("scenario_id", sort=False):
        g_idx = group.index.to_numpy()
        T = group["temperature"].to_numpy()
        dev = np.zeros(len(T))
        below = T < SAFE_MIN
        above = T > SAFE_MAX
        dev[below] = SAFE_MIN - T[below]
        dev[above] = T[above] - SAFE_MAX
        df.loc[g_idx, "risk_score"] = np.cumsum(dev)

    return df


def add_early_warning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["scenario_id", "timestamp"]).copy()
    df["early_warning"] = 0

    for _, group in df.groupby("scenario_id", sort=False):
        g_idx = group.index.to_numpy()
        T = group["temperature"].to_numpy()
        n = len(T)

        for k in range(EW_WINDOW - 1, n):
            curr = T[k]
            if curr < SAFE_MIN or curr >= SAFE_MAX:
                continue
            y = T[k - EW_WINDOW + 1:k + 1]
            x = np.arange(EW_WINDOW)
            slope = float(np.polyfit(x, y, 1)[0])
            if slope <= 0.0:
                continue
            minutes_to_breach = (SAFE_MAX - curr) / slope
            if minutes_to_breach <= EW_LOOKAHEAD:
                df.loc[g_idx[k], "early_warning"] = 1

    return df


def main() -> None:
    df = pd.read_csv("sensor_data.csv")

    df = add_baseline_alarm(df)
    df = add_physics(df)

    threshold = choose_physics_threshold(df)
    print(f"physics_error threshold (99th pct on normal train, clamped): {threshold:.4f} C")

    df = set_physics_alarm(df, threshold)
    df = add_risk_score(df)
    df = add_early_warning(df)

    df = df[CSV_ORDER]
    df.to_csv("monitored_data.csv", index=False)

    print(f"Wrote monitored_data.csv   rows={len(df)}")
    print("\nAlarm counts (all rows):")
    print(f"  baseline_alarm: {int(df['baseline_alarm'].sum())}")
    print(f"  physics_alarm : {int(df['physics_alarm'].sum())}")
    print(f"  early_warning : {int(df['early_warning'].sum())}")

    label_names = {0: "normal", 1: "fault", 2: "attack"}
    print("\nPer-scenario detection rate (any alarm within the scenario):")
    for lbl in (0, 1, 2):
        sub = df[df["event_label"] == lbl]
        if sub.empty:
            continue
        base = (sub.groupby("scenario_id")["baseline_alarm"].max() == 1).mean()
        phys = (sub.groupby("scenario_id")["physics_alarm"].max() == 1).mean()
        print(f"  {label_names[lbl]:7s}  baseline={base:6.2%}  physics={phys:6.2%}")

    print("\nMean max risk_score per scenario, by label:")
    for lbl in (0, 1, 2):
        sub = df[df["event_label"] == lbl]
        if sub.empty:
            continue
        maxrisk = sub.groupby("scenario_id")["risk_score"].max().mean()
        print(f"  {label_names[lbl]:7s}  {maxrisk:6.2f} deg-min")

    print("\n-- Scenario spot checks --")
    for label, name in [(0, "normal"), (1, "fault"), (2, "attack")]:
        sub = df[df["event_label"] == label]
        if sub.empty:
            continue
        sid = int(sub["scenario_id"].iloc[0])
        g = df[df["scenario_id"] == sid]
        breach  = g["baseline_alarm"].max()
        phys    = g["physics_alarm"].max()
        riskmax = g["risk_score"].max()
        print(f"  scenario {sid:3d} ({name:6s}): baseline={breach}  physics={phys}  max_risk={riskmax:.2f}")


if __name__ == "__main__":
    main()
    