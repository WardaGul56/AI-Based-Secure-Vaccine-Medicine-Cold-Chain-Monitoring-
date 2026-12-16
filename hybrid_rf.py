import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
from model import read_data, features, FEATURES, KEYS

df = features(read_data('monitored_data.csv'))
g = df.groupby('scenario_id')['physics_error']

df['error_mean5'] = g.transform(
    lambda s: s.rolling(5, min_periods=1).mean()
)
df['error_change'] = g.diff().fillna(0)

extra = ['physics_error', 'error_mean5', 'error_change']

train = df[df.scenario_id % 5 != 0]
test = df[df.scenario_id % 5 == 0]
y = test['label']
rows = []

for name, cols in [('Original RF', FEATURES),
                   ('Physics-aware RF', FEATURES + extra)]:
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    rf.fit(train[cols], train['label'])
    pred = rf.predict(test[cols])

    rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y, pred),
        'Attack recall': recall_score(
            y, pred, labels=[2], average='macro',
            zero_division=0
        ),
        'Macro F1': f1_score(y, pred, average='macro')
    })

score = pd.DataFrame(rows)
score.to_csv('rf_upgrade_comparison.csv', index=False)
print(score.to_string(index=False))

imp = permutation_importance(
    rf, test[cols], y,
    n_repeats=3, random_state=42,
    scoring='f1_macro', n_jobs=1
)

importance = pd.Series(
    imp.importances_mean, index=cols
).sort_values()

importance.to_csv(
    'rf_feature_importance.csv',
    header=['Macro F1 decrease']
)

importance.plot.barh(
    figsize=(8, 5),
    title='Permutation feature importance'
)

plt.xlabel('Mean decrease in macro F1')
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=150)
plt.close()

print('UPGRADE COMPLETE')
