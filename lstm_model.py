"""Learn normal temperature dynamics and flag unusual next readings."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from model import read_data, KEYS
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
WINDOW = 10
HIDDEN = 16
EPOCHS = 8

class TemperatureLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        states, _ = self.lstm(x)
        return self.output(states[:, -1, :]).squeeze(-1)

def windows(df, normal_only=False):
    x, y, keys = [], [], []
    for _, group in df.groupby('scenario_id', sort=False):
        values = group.temperature.to_numpy(dtype=np.float32)
        labels = group.label.to_numpy()
        for i in range(WINDOW, len(group)):
            if normal_only and np.any(labels[i-WINDOW:i+1] != 0):
                continue
            x.append(values[i-WINDOW:i]); y.append(values[i]); keys.append(tuple(group.iloc[i][KEYS]))
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32), keys

def main():
    torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(2)
    df = read_data('sensor_data.csv')
    train = df[df.scenario_id % 5 != 0]
    test = df[df.scenario_id % 5 == 0]
    # Reserve some training scenarios to calibrate the normal prediction error.
    ids = sorted(train.scenario_id.unique())
    calibration_ids = set(ids[::5])
    fit = train[~train.scenario_id.isin(calibration_ids)]
    cal = train[train.scenario_id.isin(calibration_ids)]
    x, y, _ = windows(fit, True)
    cx, cy, _ = windows(cal, True)
    tx, ty, keys = windows(test)
    if min(len(x), len(cx), len(tx)) == 0:
        raise ValueError('Not enough normal training/calibration or held-out sequences.')
    normal = fit.loc[fit.label == 0, 'temperature']
    mean = float(normal.mean()); scale = max(float(normal.std(ddof=0)), 1e-3)
    def inputs(v): return torch.tensor((v-mean)/scale, dtype=torch.float32).unsqueeze(-1)
    model = TemperatureLSTM()
    dataset = TensorDataset(inputs(x), torch.tensor((y-mean)/scale, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(EPOCHS):
        model.train(); total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(); loss = loss_fn(model(xb), yb)
            loss.backward(); optimizer.step(); total += loss.item()*len(xb)
        print(f'Epoch {epoch+1}/{EPOCHS}: loss={total/len(dataset):.4f}')
    model.eval()
    with torch.no_grad():
        cal_expected = model(inputs(cx)).numpy()*scale + mean
        expected = model(inputs(tx)).numpy()*scale + mean
    threshold = float(np.quantile(np.abs(cy-cal_expected), 0.99))
    errors = np.abs(ty-expected)
    result = pd.DataFrame(keys, columns=KEYS)
    result['lstm_expected'] = expected
    result['lstm_error'] = errors
    result['lstm_alarm'] = (errors > threshold).astype(int)
    result.to_csv(ROOT / 'lstm_predictions.csv', index=False)
    torch.save({'state_dict':model.state_dict(), 'mean':mean, 'scale':scale,
                'threshold':threshold,'window':WINDOW,'hidden':HIDDEN}, ROOT/'lstm_model.pt')
    evaluation = result.merge(test[KEYS+['label']], on=KEYS, validate='one_to_one')
    truth = (evaluation.label != 0).astype(int); pred = evaluation.lstm_alarm
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0,1]).ravel()
    summary = (f'Normal calibration threshold: {threshold:.4f} C\nHeld-out windows: {len(result)}\n'
               f'Precision: {precision_score(truth,pred,zero_division=0):.4f}\n'
               f'Recall: {recall_score(truth,pred,zero_division=0):.4f}\n'
               f'F1: {f1_score(truth,pred,zero_division=0):.4f}\n'
               f'False alarm rate: {fp/(fp+tn) if fp+tn else float("nan"):.4f}\n'
               'LSTM evaluated after 10-reading warm-up; not directly comparable to all-row RF scores.\n')
    (ROOT/'lstm_metrics.txt').write_text(summary, encoding='utf-8')
    print(summary); print('LSTM complete. Predictions saved.')

if __name__ == '__main__':
    main()
