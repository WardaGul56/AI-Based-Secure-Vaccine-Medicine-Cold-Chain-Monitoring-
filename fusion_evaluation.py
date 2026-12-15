"""
fusion_evaluation.py 
Compares Threshold, Original RF, Physics, Original LSTM and a fixed OR-fusion
(alert if any of RF / physics / LSTM alarms) on the same held-out test rows.

The held-out set is the one already used in Version 1 (scenario_id % 5 == 0).
This is an exploratory comparison, not a new trained model.
"""

import pandas as pd
import matplotlib.pyplot as plt
from model import read_data, KEYS

try:
    from model import binary_metrics
except ImportError:
    # Fallback only if model.py does not define binary_metrics.
    # This does NOT edit model.py.
    from sklearn.metrics import precision_score, recall_score, f1_score

    def binary_metrics(y_true, y_pred):
        y_true = pd.Series(y_true).astype(int)
        y_pred = pd.Series(y_pred).astype(int)
        far = ((y_pred == 1) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)
        return {
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "False alarm rate": float(far),
        }


def _normalise_scores(scores):
    """Make binary_metrics output keys consistent for the bar plot."""
    out = {}
    for k, v in scores.items():
        kl = str(k).lower().replace("_", " ")
        if "precision" in kl:
            out["Precision"] = v
        elif "recall" in kl:
            out["Recall"] = v
        elif "f1" in kl:
            out["F1"] = v
        elif "false" in kl and ("alarm" in kl or "rate" in kl or kl == "far"):
            out["False alarm rate"] = v
        else:
            out[k] = v
    return out


mon = read_data("monitored_data.csv")
rf = read_data("predictions.csv")
lstm = read_data("lstm_predictions.csv")

d = mon.merge(rf[KEYS + ["rf_prediction"]], on=KEYS, validate="one_to_one")
d = d.merge(lstm[KEYS + ["lstm_alarm"]], on=KEYS, validate="one_to_one")

# Keep only held-out test scenarios (IDs divisible by 5), same split as Version 1.
d = d[d.scenario_id % 5 == 0].copy()
assert len(d) > 0, "No held-out rows matched after merging."

label_col = "label" if "label" in d.columns else "event_label"
truth = (d[label_col] != 0).astype(int)

rf_alarm = (d.rf_prediction != 0).astype(int)
physics = d.physics_alarm.astype(int)
lstm_alarm = d.lstm_alarm.astype(int)

# Fixed OR rule: alert if any detector flags an anomaly.
fusion = (rf_alarm | physics | lstm_alarm).astype(int)

methods = {
    "Threshold": d.baseline_alarm.astype(int),
    "Original RF": rf_alarm,
    "Physics": physics,
    "Original LSTM": lstm_alarm,
    "Hybrid OR": fusion,
}

rows = []
for name, pred in methods.items():
    scores = _normalise_scores(binary_metrics(truth, pred))
    scores["Attack alert recall"] = pred[d[label_col] == 2].mean()
    rows.append({"Method": name, **scores})

result = pd.DataFrame(rows).set_index("Method")
result.to_csv("fusion_comparison.csv")
print("Matched test readings:", len(d))
print(result.round(4).to_string())

result[["Recall", "F1", "False alarm rate"]].plot.bar(figsize=(9, 5), rot=15)
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("fusion_comparison.png", dpi=150)
plt.close()