"""
simulator.py -- Cold-chain scenario simulator (Warda's part).

Generates 100 independent scenarios (20 each of 5 event types):
    normal, door_open, power_outage, replay, false_injection

Each scenario = 60 one-minute readings.
Fixed seed 42 for reproducibility.

Output:  sensor_data.csv  (exact columns per CSV contract)

Labels:
    0 = normal
    1 = genuine fault (door_open, power_outage)
    2 = suspected attack (replay, false_injection)
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# ---------- Global constants ----------
SEED         = 42
N_SCENARIOS  = 100
N_STEPS      = 60
EVENT_START  = 20       # events begin at minute index 20

# Thermal model (per-minute coefficients)
ALPHA = 0.008           # coupling to outside temperature
BETA  = 0.25            # cooling strength when compressor is on
GAMMA = 0.05            # heat added per minute when door is open
SIGMA = 0.05            # process noise
COMP_ON_TH  = 5.2       # compressor turns ON above this temp
COMP_OFF_TH = 3.8       # compressor turns OFF below this temp
T0_MEAN = 4.0           # initial temp (mean)
T0_STD  = 0.2           # initial temp (std)
REPLAY_HEAT   = 0.20    # extra heating during replay (hides a real spoilage event)
SENSOR_NOISE  = 0.05    # measurement noise on reported temp

EVENT_TYPES = ["normal", "door_open", "power_outage", "replay", "false_injection"]
LABEL_MAP = {
    "normal":          0,
    "door_open":       1,
    "power_outage":    1,
    "replay":          2,
    "false_injection": 2,
}

CSV_COLS = [
    "scenario_id", "timestamp", "temperature", "actual_temperature",
    "outside_temperature", "humidity", "door_open", "power_status", "event_label",
]


def simulate_one(scenario_id: int, event_type: str,
                 rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one 60-minute scenario -> DataFrame of 60 rows."""
    n = N_STEPS

    # --- Outside temperature: varies per scenario ---
    t_out_base = rng.uniform(20.0, 30.0)
    t_out = t_out_base + rng.normal(0.0, 0.3, n)

    # --- Humidity: slowly varying, 40-70% ---
    hum_base = rng.uniform(45.0, 65.0)
    humidity = np.clip(hum_base + rng.normal(0.0, 2.0, n), 30.0, 85.0)

    # --- Door: mostly closed, occasional short openings (1-3 brief blips) ---
    door = np.zeros(n, dtype=int)
    for _ in range(int(rng.integers(1, 4))):
        s = int(rng.integers(0, n - 5))
        d = int(rng.integers(1, 3))
        door[s:s + d] = 1

    if event_type == "door_open":
        door[EVENT_START:] = 1          # door forced open from minute 20 onward

    # --- Power: mostly on, rare short blips ---
    power = np.ones(n, dtype=int)
    if event_type == "power_outage":
        power[EVENT_START:] = 0
    else:
        # 25% chance of a short brownout, so power alone can't reveal label
        if rng.random() < 0.25:
            s = int(rng.integers(0, n - 4))
            d = int(rng.integers(1, 3))
            power[s:s + d] = 0

    # --- Simulate actual temperature ---
    T_actual = np.zeros(n)
    T_actual[0] = T0_MEAN + rng.normal(0.0, T0_STD)
    comp_state = 0

    for k in range(n - 1):
        if T_actual[k] > COMP_ON_TH:
            comp_state = 1
        elif T_actual[k] < COMP_OFF_TH:
            comp_state = 0

        cooling   = BETA  * comp_state * power[k]           # only if power ON
        heat_amb  = ALPHA * (t_out[k] - T_actual[k])
        heat_door = GAMMA * door[k]
        extra     = REPLAY_HEAT if (event_type == "replay" and k >= EVENT_START) else 0.0
        noise     = rng.normal(0.0, SIGMA)

        T_actual[k + 1] = T_actual[k] + heat_amb - cooling + heat_door + extra + noise

    # --- Reported (sensor) temperature ---
    reported = T_actual + rng.normal(0.0, SENSOR_NOISE, n)

    # --- Attack modifications on the reported stream ---
    if event_type == "replay":
        # Freeze the reported value at the pre-event reading -> hides real rise
        reported[EVENT_START:] = reported[EVENT_START - 1]

    elif event_type == "false_injection":
        # Slow drift + occasional big spikes; some values stay in 2-8 C
        drift = np.zeros(n)
        for k in range(EVENT_START, n):
            drift[k] = drift[k - 1] + rng.normal(0.0, 0.10)
        reported[EVENT_START:] = reported[EVENT_START:] + drift[EVENT_START:]
        for _ in range(int(rng.integers(2, 5))):
            idx = int(rng.integers(EVENT_START + 2, n - 1))
            reported[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 6.0)

    # --- Labels ---
    label = np.zeros(n, dtype=int)
    label[EVENT_START:] = LABEL_MAP[event_type]

    timestamp = np.arange(1, n + 1)      # minute counter 1..60

    return pd.DataFrame({
        "scenario_id":        scenario_id,
        "timestamp":          timestamp,
        "temperature":        np.round(reported, 3),
        "actual_temperature": np.round(T_actual, 3),
        "outside_temperature": np.round(t_out, 3),
        "humidity":           np.round(humidity, 2),
        "door_open":          door,
        "power_status":       power,
        "event_label":        label,
    })


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 20 of each event type, shuffled across scenario IDs 1..100
    assignment = (
        ["normal"] * 20 + ["door_open"] * 20 + ["power_outage"] * 20
        + ["replay"] * 20 + ["false_injection"] * 20
    )
    rng.shuffle(assignment)

    frames = []
    for i, et in enumerate(assignment):
        frames.append(simulate_one(i + 1, et, rng))

    df = pd.concat(frames, ignore_index=True)[CSV_COLS]
    df.to_csv("sensor_data.csv", index=False)

    # ---- Summary ----
    print(f"Wrote sensor_data.csv   rows={len(df)}   scenarios={df['scenario_id'].nunique()}")
    print("\nScenario counts by event type:")
    print(pd.Series(assignment).value_counts().to_string())

    print("\nReading counts by label:")
    label_names = {0: "normal", 1: "fault", 2: "attack"}
    print(df["event_label"].map(label_names).value_counts().to_string())

    print(f"\nTemperature range (reported): {df['temperature'].min():.2f} .. {df['temperature'].max():.2f} C")
    print(f"Temperature range (actual):   {df['actual_temperature'].min():.2f} .. {df['actual_temperature'].max():.2f} C")

    print("\nPer-event-type checks (mean reported vs actual after minute 20):")
    post = df[df["timestamp"] > EVENT_START]
    for et in EVENT_TYPES:
        sc_ids = [i + 1 for i, e in enumerate(assignment) if e == et]
        sub = post[post["scenario_id"].isin(sc_ids)]
        print(f"  {et:16s}  reported={sub['temperature'].mean():6.2f}  "
              f"actual={sub['actual_temperature'].mean():6.2f}  "
              f"actual_max={sub['actual_temperature'].max():6.2f}")


if __name__ == "__main__":
    main()