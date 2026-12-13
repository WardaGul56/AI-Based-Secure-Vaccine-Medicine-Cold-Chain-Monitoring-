# ColdChainAI — AI-Based Secure Vaccine / Medicine Cold-Chain Monitoring

Team: **Warda Gul (2024663)** · **Irab Zara (2024244)** · Supervisor: Dr. M. Fawad Khan

## Goal
Python prototype that distinguishes **normal operation**, **genuine refrigeration faults**, and **suspected sensor manipulation** in a vaccine cold chain, and compares an AI detector with a traditional fixed-threshold alarm.

## Setup (Windows, Python 3.10+)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install numpy pandas scikit-learn matplotlib streamlit joblib

(PyTorch is only needed for the optional LSTM step — not required for simulator or security.)

## Run order
    python simulator.py        -> sensor_data.csv
    python security.py         -> monitored_data.csv
    python model.py            -> random_forest.pkl, predictions.csv,
                                  confusion_matrix.png, metrics.txt
    python lstm_model.py       -> lstm_predictions.csv (optional)
    python -m streamlit run app.py

## Warda's deliverables (this folder)
- `simulator.py`     generates 100 labelled scenarios
- `security.py`      adds baseline / physics alarms, risk score, early warning
- `sensor_data.csv`  raw simulated readings (100 × 60 = 6000 rows)
- `monitored_data.csv` same rows with 6 extra detection columns
- `plot_demo.py`     makes `demo_plot.png` for the report

## Simulator assumptions
- 100 scenarios, 20 per event type (`normal`, `door_open`, `power_outage`, `replay`, `false_injection`), 60 one-minute readings each. Seed 42.
- Thermal model (simulator):
      T[t+1] = T[t] + a·(T_out − T[t]) − b·comp·power + c·door + extra + noise
  with `a=0.008, b=0.25, c=0.05, noise σ=0.05`; compressor hysteresis 3.8–5.2 °C.
- Events begin at minute 20.
- Faults (label 1): door_open, power_outage — genuine cooling failures.
- Attacks (label 2): replay (reported temp frozen while true temp rises) and
  false_injection (drift + spikes; some values remain inside 2–8 °C).
- `actual_temperature` is evaluation-only; models must not use it.

## Threat model
An attacker who can spoof or replay sensor readings to hide a spoilage event, or inject false data to trigger needless disposal. Fixed-threshold alarms (2–8 °C) miss in-range spoofing; the physics cross-check compares reported temperature against a simple heat-transfer model to flag contradictions such as a flat-line while heating is expected.

## Security layer (`security.py`)
- **`baseline_alarm`** — reported temperature outside 2–8 °C.
- **`expected_temp` / `physics_error`** — next-value prediction from an approximate
  thermal model (different parameters from the simulator on purpose); error is
  |reported − expected|.
- **`physics_alarm`** — error above a 99th-percentile train threshold (clamped
  to [0.10, 0.50] °C), or a sustained flat-line while (T_out − T) > 2 °C.
- **`risk_score`** — cumulative degree-minutes outside 2–8 °C (exposure proxy,
  not a validated spoilage probability).
- **`early_warning`** — recent linear trend predicts a breach within 5 minutes
  while still in-range.

## Limitations
- All results come from **simulated** data; no real-world calibration.
- Physics model uses approximate parameters — not fitted to real sensors.
- Risk score is an exposure proxy, **not** a spoilage probability.
- The LSTM step is optional and may be reported as incomplete.
- Message signing (proposal §optional) is not implemented in this prototype.