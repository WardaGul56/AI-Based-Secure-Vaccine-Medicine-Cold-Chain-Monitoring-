# Irab's AI and dashboard module
Place model.py, lstm_model.py and app.py beside Warda's simulator.py, security.py and CSVs.

Run from the project directory:
```
python -m pip install numpy pandas scikit-learn matplotlib joblib streamlit
python -m pip install torch
python simulator.py
python security.py
python model.py
python lstm_model.py
python -m streamlit run app.py
```
If torch installation fails, skip the LSTM script and report it as incomplete. The dashboard runs without it. Use the same scenario IDs and timestamps for all CSVs. If you rerun the simulator, rerun all downstream steps; remove old LSTM results if skipping LSTM. Stop the dashboard with Ctrl+C.

RF: 100 trees, balanced classes, trailing five-reading features; test IDs divisible by five. LSTM: 10-reading windows, 16 hidden units, eight epochs, normal-only training and normal calibration scenarios reserved from the training split. Ground-truth actual temperatures and event labels are not predictors. Compare binary metrics on matched held-out readings; separate three-class RF confusion matrix. The dashboard reports scenario-specific timing and optional ground truth. Exposure and temperature limits are simulation assumptions, not validated medical measures. No real-world validation or public dataset calibration is claimed.
