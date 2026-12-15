"""Random Forest and held-out scenario evaluation for ColdChainAI."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, accuracy_score, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
KEYS = ['scenario_id', 'timestamp']
NAMES = ['Normal', 'Genuine fault', 'Suspected attack']
FEATURES = ['temperature', 'outside_temperature', 'humidity', 'door_open',
            'power_status', 'temp_mean5', 'temp_std5', 'temp_change',
            'temp_change5', 'door_mean5', 'power_mean5']

def read_data(name):
    df = pd.read_csv(ROOT / name)
    df['scenario_id'] = pd.to_numeric(df['scenario_id']).astype(int)
    if 'label' not in df.columns and 'event_label' in df.columns:
        df['label'] = df['event_label'].astype(int)
    if 'event' not in df.columns and 'label' in df.columns:
        df['event'] = df['label'].map({0: 'normal', 1: 'genuine_fault', 2: 'suspected_attack'})
    if pd.api.types.is_numeric_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='m')
    else:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values(KEYS).reset_index(drop=True)

def features(df):
    df = df.copy()
    g = df.groupby('scenario_id', sort=False)
    # Trailing windows never use future readings or cross scenario boundaries.
    df['temp_mean5'] = g['temperature'].transform(lambda s: s.rolling(5, min_periods=1).mean())
    df['temp_std5'] = g['temperature'].transform(lambda s: s.rolling(5, min_periods=1).std(ddof=0))
    df['temp_change'] = g['temperature'].diff().fillna(0)
    df['temp_change5'] = df['temperature'] - g['temperature'].transform(lambda s: s.shift(4).fillna(s.iloc[0]))
    for col, new in [('door_open', 'door_mean5'), ('power_status', 'power_mean5')]:
        df[new] = g[col].transform(lambda s: s.rolling(5, min_periods=1).mean())
    return df

def binary_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0),
            'F1': f1_score(y, pred, zero_division=0),
            'False alarm rate': fp / (fp + tn) if fp + tn else np.nan}

def compare(df):
    y = (df['label'] != 0).astype(int)
    methods = {'Threshold': df['baseline_alarm'].astype(int),
               'Random Forest': (df['rf_prediction'] != 0).astype(int)}
    if 'physics_alarm' in df:
        methods['Physics'] = df['physics_alarm'].astype(int)
    return pd.DataFrame({name: binary_metrics(y, pred) for name, pred in methods.items()}).T

def main():
    df = features(read_data('sensor_data.csv'))
    test_mask = df['scenario_id'] % 5 == 0
    train, test = df.loc[~test_mask], df.loc[test_mask].copy()
    for name, part in [('training', train), ('test', test)]:
        if set(part['label'].unique()) != {0, 1, 2}:
            raise ValueError(f'The {name} split must contain labels 0, 1 and 2. Check simulator scenario assignments.')
    model = RandomForestClassifier(n_estimators=100, random_state=42,
                                   class_weight='balanced', n_jobs=-1)
    model.fit(train[FEATURES], train['label'])
    test['rf_prediction'] = model.predict(test[FEATURES])
    joblib.dump(model, ROOT / 'random_forest.pkl')
    test[KEYS + ['rf_prediction']].to_csv(ROOT / 'predictions.csv', index=False)
    report = classification_report(test['label'], test['rf_prediction'], labels=[0,1,2], target_names=NAMES, zero_division=0)
    summary = (f'Training scenarios: {train.scenario_id.nunique()}\nTest scenarios: {test.scenario_id.nunique()}\n'
               f'Test readings: {len(test)}\nAccuracy: {accuracy_score(test.label, test.rf_prediction):.4f}\n\n{report}')
    fig, ax = plt.subplots(figsize=(6.7, 5))
    ConfusionMatrixDisplay.from_predictions(test.label, test.rf_prediction, labels=[0,1,2], display_labels=NAMES, cmap='Blues', ax=ax, colorbar=False)
    ax.set_title('Random Forest — held-out scenarios')
    fig.tight_layout(); fig.savefig(ROOT / 'confusion_matrix.png', dpi=160); plt.close(fig)
    if (ROOT / 'monitored_data.csv').exists():
        mon = read_data('monitored_data.csv')
        evaluation = test[KEYS + ['label','rf_prediction']].merge(mon[KEYS + ['baseline_alarm','physics_alarm']], on=KEYS, validate='one_to_one')
        if len(evaluation) != len(test):
            raise ValueError('monitored_data.csv does not match all held-out sensor readings. Rerun security.py.')
        scores = compare(evaluation)
        scores.to_csv(ROOT / 'model_comparison.csv')
        ax = scores.T.plot.bar(figsize=(9, 4.6), rot=0, ylim=(0, 1.08))
        ax.set_ylabel('Score'); ax.set_title('Binary anomaly detection — same held-out readings')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5,-0.15), ncol=3)
        fig = ax.figure; fig.tight_layout(); fig.savefig(ROOT / 'model_comparison.png', dpi=160); plt.close(fig)
        summary += '\nBinary anomaly detection (normal vs fault/attack):\n' + scores.to_string(float_format=lambda x: f'{x:.4f}') + '\n'
    else:
        summary += '\nNo monitored_data.csv: run security.py then rerun model.py for baseline comparison.\n'
    (ROOT / 'metrics.txt').write_text(summary, encoding='utf-8')
    print(summary)
    print('Random Forest complete. Predictions and evaluation saved.')

if __name__ == '__main__':
    main()
