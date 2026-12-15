"""ColdChainAI dashboard for held-out simulated scenarios."""
from pathlib import Path
import pandas as pd
import streamlit as st
from model import read_data, KEYS, NAMES, compare, binary_metrics

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ColdChainAI', page_icon='❄️', layout='wide')
st.title('ColdChainAI | Secure Vaccine Monitoring')
st.caption('Simulated IoT data • Held-out scenarios • Research prototype, not a medical safety tool')

@st.cache_data
def load_data():
    mon = read_data('monitored_data.csv')
    rf = read_data('predictions.csv')
    df = mon.merge(rf, on=KEYS, validate='one_to_one')
    if len(df) != len(rf):
        raise ValueError('CSV mismatch: regenerate the files in the documented run order.')
    if (ROOT / 'lstm_predictions.csv').exists():
        df = df.merge(read_data('lstm_predictions.csv'), on=KEYS, how='left', validate='one_to_one')
    return df

try:
    df = load_data()
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(f'Cannot load results: {exc}. Run simulator.py, security.py and model.py first.')
    st.stop()

monitor, evaluation = st.tabs(['Scenario monitoring', 'Model evaluation'])
with monitor:
    ids = sorted(df.scenario_id.unique())
    def scenario_name(sid):
        events = df.loc[df.scenario_id == sid, 'event']
        nonnormal = events[events != 'normal']
        return f'Scenario {sid} — {nonnormal.iloc[0] if len(nonnormal) else "normal"}'
    sid = st.selectbox('Select held-out scenario', ids, format_func=scenario_name)
    scenario = df[df.scenario_id == sid].sort_values('timestamp').reset_index(drop=True)
    idx = st.slider('Reading index', 0, len(scenario)-1, len(scenario)-1) if len(scenario)>1 else 0
    row = scenario.iloc[idx]
    seen = scenario.iloc[:idx+1]
    cols = st.columns(4)
    cols[0].metric('Reported temperature', f'{row.temperature:.2f} °C')
    cols[1].metric('Physics estimate', f'{row.expected_temp:.2f} °C')
    cols[2].metric('Door', 'OPEN' if row.door_open else 'CLOSED')
    cols[3].metric('Power', 'ON' if row.power_status else 'OFF')
    prediction = NAMES[int(row.rf_prediction)]
    if row.rf_prediction == 2:
        st.error('Random Forest: suspected sensor manipulation')
    elif row.rf_prediction == 1:
        st.warning('Random Forest: genuine refrigeration fault suspected')
    else:
        st.success('Random Forest: normal operation predicted')
    cols = st.columns(4)
    cols[0].metric('Threshold alarm', 'ALARM' if row.baseline_alarm else 'Clear')
    cols[1].metric('Physics alarm', 'ALARM' if row.physics_alarm else 'Clear')
    cols[2].metric('Early warning', 'WARNING' if row.early_warning else 'Clear')
    cols[3].metric('Reported exposure', f'{row.risk_score:.2f} °C·min')
    if 'lstm_alarm' in row and pd.notna(row.lstm_alarm):
        st.write(f'LSTM anomaly alarm: **{"ALARM" if row.lstm_alarm else "Clear"}** | Prediction error: {row.lstm_error:.3f} °C')
    else:
        st.caption('LSTM result unavailable for this reading (warm-up or LSTM not run).')
    st.subheader('Temperature history')
    graph = seen.set_index('timestamp')[['temperature','expected_temp']].rename(columns={'temperature':'Reported','expected_temp':'Physics estimate'})
    if 'lstm_expected' in seen:
        graph['LSTM estimate'] = seen.set_index('timestamp').lstm_expected
    if st.checkbox('Show simulated ground truth (evaluation only)'):
        graph['Actual (hidden from model)'] = seen.set_index('timestamp').actual_temperature
    graph['Upper limit'] = 8.0; graph['Lower limit'] = 2.0
    st.line_chart(graph)
    st.caption('Exposure score is based on reported data; it may underestimate risk during spoofing.')
    st.write('Simulated ground truth at selected reading:', str(row.event))
    st.dataframe(seen[['timestamp','temperature','event','rf_prediction','baseline_alarm','physics_alarm','early_warning']].tail(10), hide_index=True)
with evaluation:
    st.subheader('Binary anomaly detection — all held-out readings')
    scores = compare(df)
    st.dataframe(scores.style.format('{:.3f}'))
    if (ROOT / 'model_comparison.png').exists():
        st.image(str(ROOT / 'model_comparison.png'))
    st.subheader('Random Forest — three-class classification')
    if (ROOT / 'confusion_matrix.png').exists():
        st.image(str(ROOT / 'confusion_matrix.png'))
    if (ROOT / 'metrics.txt').exists():
        st.code((ROOT / 'metrics.txt').read_text(encoding='utf-8'), language='text')
    if 'lstm_alarm' in df:
        common = df.dropna(subset=['lstm_alarm'])
        if not common.empty:
            st.subheader('All methods on the same post-warm-up readings')
            subset_scores = compare(common)
            subset_scores.loc['LSTM'] = binary_metrics((common.label != 0).astype(int), common.lstm_alarm.astype(int))
            st.dataframe(subset_scores.style.format('{:.3f}'))
    st.subheader('Detection timing by abnormal scenario')
    records = []
    for sid, group in df.groupby('scenario_id'):
        abnormal = group[group.label != 0]
        if abnormal.empty: continue
        onset = abnormal.timestamp.iloc[0]
        after = group[group.timestamp >= onset]
        breach = after[(after.actual_temperature < 2) | (after.actual_temperature > 8)]
        first_breach = breach.timestamp.iloc[0] if len(breach) else None
        methods = {'Threshold': after.baseline_alarm == 1, 'Random Forest': after.rf_prediction != 0, 'Physics': after.physics_alarm == 1, 'Early warning': after.early_warning == 1}
        if 'lstm_alarm' in after: methods['LSTM'] = after.lstm_alarm == 1
        for method, mask in methods.items():
            alarms = after[mask]
            first = alarms.timestamp.iloc[0] if len(alarms) else None
            records.append({'Scenario': sid, 'Event': abnormal.event.iloc[0], 'Method': method,
                'Delay after onset (min)': (first-onset).total_seconds()/60 if first is not None else None,
                'Lead before actual breach (min)': (first_breach-first).total_seconds()/60 if first is not None and first_breach is not None else None})
    timing = pd.DataFrame(records)
    if not timing.empty:
        st.dataframe(timing, hide_index=True)
        st.download_button('Download detection timing CSV', timing.to_csv(index=False), 'detection_timing.csv', 'text/csv')
    st.caption('Missing values indicate no alarm or no actual breach. Negative lead means the alarm arrived after the breach. Timing excludes pre-onset alerts.')
