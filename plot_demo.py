"""
plot_demo.py -- Report demo figure for Warda's part.

Produces demo_plot.png with 5 panels (one per event type):
    - reported temperature vs actual temperature vs physics-expected temperature
    - shaded event region
    - baseline alarm markers (red triangles)
    - physics alarm markers (orange squares)
    - risk score on secondary axis
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

EVENT_ORDER = ["normal", "door_open", "power_outage", "replay", "false_injection"]
LABEL_MAP = {
    "normal":          0,
    "door_open":       1,
    "power_outage":    1,
    "replay":          2,
    "false_injection": 2,
}
TITLES = {
    "normal":          "Normal",
    "door_open":       "Fault: door left open",
    "power_outage":    "Fault: power outage",
    "replay":          "Attack: replay (hides spoilage)",
    "false_injection": "Attack: false-data injection",
}


def get_one_scenario(mon: pd.DataFrame, sim: pd.DataFrame, event_type: str) -> pd.DataFrame:
    """Find a scenario ID whose event_type matches, return merged rows."""
    # Recover event_type from sensor_data by comparing label patterns
    label = LABEL_MAP[event_type]
    candidates = sim[sim["event_label"] == label]["scenario_id"].unique()

    target = None
    for sid in candidates:
        s = sim[sim["scenario_id"] == sid].sort_values("timestamp")
        if event_type == "normal" and s["event_label"].max() == 0:
            target = sid
            break
        if event_type == "door_open" and s["door_open"].iloc[25] == 1 and s["power_status"].max() == 1:
            target = sid
            break
        if event_type == "power_outage" and s["power_status"].iloc[25] == 0 and s["door_open"].max() <= 1:
            target = sid
            break
        if event_type == "replay":
            diff = (s["actual_temperature"] - s["temperature"]).iloc[30:].mean()
            if diff > 1.5:
                target = sid
                break
        if event_type == "false_injection":
            dev = (s["temperature"] - s["actual_temperature"]).abs().iloc[30:].max()
            if dev > 2.0:
                target = sid
                break

    if target is None:
        target = candidates[0]

    sub = mon[mon["scenario_id"] == target].sort_values("timestamp").copy()
    return sub


def main() -> None:
    sim = pd.read_csv("sensor_data.csv")
    mon = pd.read_csv("monitored_data.csv")

    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)

    for ax, et in zip(axes, EVENT_ORDER):
        sub = get_one_scenario(mon, sim, et)
        t = sub["timestamp"].values

        # Actual, reported, expected
        ax.plot(t, sub["actual_temperature"], color="tab:blue",  lw=1.6,
                label="Actual temperature")
        ax.plot(t, sub["temperature"],        color="tab:red",   lw=1.2,
                alpha=0.85, label="Reported temperature")
        ax.plot(t, sub["expected_temp"],      color="tab:green", lw=1.0,
                ls="--", alpha=0.8, label="Physics expected")

        # Safe band
        ax.axhspan(2, 8, color="lightgray", alpha=0.25, zorder=0)
        ax.axhline(2, color="gray", ls=":", lw=0.8)
        ax.axhline(8, color="gray", ls=":", lw=0.8)

        # Event region shading (from event_label > 0)
        ev_mask = sub["event_label"].values > 0
        if ev_mask.any():
            ev_start = t[np.argmax(ev_mask)]
            ax.axvspan(ev_start, t[-1], color="orange", alpha=0.10)

        # Alarm markers
        base_mask = sub["baseline_alarm"].values == 1
        phys_mask = sub["physics_alarm"].values == 1
        if base_mask.any():
            ax.scatter(t[base_mask], sub["temperature"].values[base_mask],
                       marker="v", color="red", s=25, label="Baseline alarm", zorder=5)
        if phys_mask.any():
            ax.scatter(t[phys_mask], sub["expected_temp"].values[phys_mask],
                       marker="s", color="darkorange", s=20, label="Physics alarm", zorder=4)

        # Risk score on secondary axis
        ax2 = ax.twinx()
        ax2.plot(t, sub["risk_score"], color="purple", lw=0.9, alpha=0.6,
                 label="Risk (deg-min)")
        ax2.set_ylabel("Risk (deg-min)", color="purple", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="purple", labelsize=8)

        sid = int(sub["scenario_id"].iloc[0])
        ax.set_title(f"{TITLES[et]}  (scenario {sid})", fontsize=10, loc="left")
        ax.set_ylabel("Temperature (°C)")
        ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Time (minutes)")
    fig.suptitle("ColdChainAI — Warda's simulator + security layer\n"
                 "Reported vs actual vs physics-expected temperature, alarms and risk",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig("demo_plot.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    print("Wrote demo_plot.png")

    # Print a quick summary per scenario for the report
    print("\nScenario spot-check summary:")
    for et in EVENT_ORDER:
        sub = get_one_scenario(mon, sim, et)
        sid = int(sub["scenario_id"].iloc[0])
        print(f"  {et:16s}  scenario {sid:3d}  "
              f"baseline_alarms={int(sub['baseline_alarm'].sum()):3d}  "
              f"physics_alarms={int(sub['physics_alarm'].sum()):3d}  "
              f"max_risk={sub['risk_score'].max():6.2f} deg-min")


if __name__ == "__main__":
    main()