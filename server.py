import os
import sys
import glob
import json
import zipfile
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Ensure UTF-8 output encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload

# Global app state
DATASET_STATE = {
    'df': None,
    'X': None,
    'y': None,
    'feature_names': [],
    'model': None,
    'model_name': 'Random Forest Classifier',
    'trained_metrics': None,
    'dataset_name': 'No dataset loaded'
}

def extract_zip(zip_path, extract_to):
    os.makedirs(extract_to, exist_ok=True)
    csv_files = []
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    for root, _, files in os.walk(extract_to):
        for f in files:
            if f.endswith('.csv'):
                csv_files.append(os.path.join(root, f))
    return csv_files

def process_dataframe(dfs, source_name="Uploaded Dataset"):
    if not dfs:
        raise ValueError("No valid CSV files found.")

    df = pd.concat(dfs, ignore_index=True)

    # Standardize columns
    cols = {c.upper().strip(): c for c in df.columns}

    can_id_col = None
    for cand in ['CAN_ID_DEC', 'CAN_ID', 'ARBITRATION_ID', 'ID']:
        if cand in cols:
            can_id_col = cols[cand]
            break

    label_col = None
    for cand in ['ATTACK_TYPE', 'LABEL', 'CLASS', 'CATEGORY']:
        if cand in cols:
            label_col = cols[cand]
            break

    if label_col is None:
        df['Attack_Type'] = 'BENIGN'
        label_col = 'Attack_Type'

    if can_id_col:
        def parse_can_id(val):
            try:
                if isinstance(val, str):
                    return int(val.strip().replace('0x', '').replace('0X', ''), 16)
                return int(val)
            except:
                return 0
        df['Parsed_CAN_ID'] = df[can_id_col].apply(parse_can_id)
    else:
        df['Parsed_CAN_ID'] = 0

    payload_cols = []
    for i in range(8):
        found_col = None
        for c in df.columns:
            if c.upper().strip() in [f'DATA_{i}', f'D{i}', f'BYTE_{i}', f'DATA{i}']:
                found_col = c
                break
        if found_col:
            payload_cols.append(found_col)
            df[f'Feature_DATA_{i}'] = pd.to_numeric(df[found_col], errors='coerce').fillna(0)
        else:
            df[f'Feature_DATA_{i}'] = 0

    ts_col = None
    for cand in ['TIMESTAMP', 'TIME', 'TS']:
        if cand in cols:
            ts_col = cols[cand]
            break

    if ts_col:
        df['Parsed_TS'] = pd.to_numeric(df[ts_col], errors='coerce').fillna(0)
        df['Delta_TS'] = df['Parsed_TS'].diff().fillna(0).clip(lower=0, upper=1.0)
    else:
        df['Delta_TS'] = 0.001

    feature_names = ['Parsed_CAN_ID', 'Delta_TS'] + [f'Feature_DATA_{i}' for i in range(8)]
    
    dlc_col = None
    for cand in ['DLC', 'DATA_LENGTH']:
        if cand in cols:
            dlc_col = cols[cand]
            break
    if dlc_col:
        df['Feature_DLC'] = pd.to_numeric(df[dlc_col], errors='coerce').fillna(8)
        feature_names.append('Feature_DLC')

    X = df[feature_names].copy()
    y = df[label_col].astype(str).str.strip()

    DATASET_STATE['df'] = df
    DATASET_STATE['X'] = X
    DATASET_STATE['y'] = y
    DATASET_STATE['feature_names'] = feature_names
    DATASET_STATE['dataset_name'] = source_name

    return get_dataset_stats_dict()

def get_dataset_stats_dict():
    df = DATASET_STATE['df']
    y = DATASET_STATE['y']
    if df is None or y is None:
        return {'loaded': False}

    class_counts = y.value_counts().to_dict()
    preview_rows = df.head(50).to_dict(orient='records')
    
    return {
        'loaded': True,
        'dataset_name': DATASET_STATE['dataset_name'],
        'total_rows': len(df),
        'unique_can_ids': int(df['Parsed_CAN_ID'].nunique()),
        'class_distribution': class_counts,
        'preview': preview_rows,
        'columns': list(df.columns)
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/load-sample', methods=['POST', 'GET'])
def load_sample():
    from generate_sample import generate_ciciov2024_sample
    sample_file = "ciciov2024_sample.csv"
    if not os.path.exists(sample_file):
        generate_ciciov2024_sample(sample_file, num_samples=5000)
    
    df_sample = pd.read_csv(sample_file)
    stats = process_dataframe([df_sample], source_name="CICIoV2024 Benchmark Dataset (5,000 CAN Packets)")
    return jsonify({'status': 'success', 'stats': stats})

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    filename = file.filename
    temp_dir = tempfile.mkdtemp()
    filepath = os.path.join(temp_dir, filename)
    file.save(filepath)

    dfs = []
    if filename.endswith('.zip'):
        csv_files = extract_zip(filepath, temp_dir)
        for cf in csv_files:
            try:
                d = pd.read_csv(cf)
                dfs.append(d)
            except Exception as e:
                print("CSV load error:", e)
    elif filename.endswith('.csv'):
        dfs.append(pd.read_csv(filepath))
    else:
        return jsonify({'error': 'File must be .zip or .csv'}), 400

    if not dfs:
        return jsonify({'error': 'No valid CSV files found in uploaded file.'}), 400

    stats = process_dataframe(dfs, source_name=filename)
    return jsonify({'status': 'success', 'stats': stats})

@app.route('/api/train', methods=['POST'])
def train_model():
    if DATASET_STATE['X'] is None or DATASET_STATE['y'] is None:
        return jsonify({'error': 'No dataset loaded. Please upload a dataset or click Load Benchmark.'}), 400

    data = request.json or {}
    algo = data.get('algorithm', 'Random Forest Classifier')
    n_estimators = int(data.get('n_estimators', 100))
    max_depth = int(data.get('max_depth', 15))

    X = DATASET_STATE['X']
    y = DATASET_STATE['y']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )

    if algo == 'Extra Trees Classifier':
        model = ExtraTreesClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)
    elif algo == 'Decision Tree Classifier':
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    classes = list(model.classes_)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=classes).tolist()

    importances = []
    if hasattr(model, 'feature_importances_'):
        feat_names = DATASET_STATE['feature_names']
        for fn, imp in zip(feat_names, model.feature_importances_):
            importances.append({'feature': fn, 'importance': round(float(imp) * 100, 2)})
        importances = sorted(importances, key=lambda x: x['importance'], reverse=True)

    DATASET_STATE['model'] = model
    DATASET_STATE['model_name'] = algo
    DATASET_STATE['trained_metrics'] = {
        'algorithm': algo,
        'accuracy': round(float(acc) * 100, 2),
        'classes': classes,
        'confusion_matrix': cm,
        'classification_report': report,
        'feature_importances': importances
    }

    return jsonify({'status': 'success', 'metrics': DATASET_STATE['trained_metrics']})

@app.route('/api/predict-packet', methods=['POST'])
def predict_packet():
    if DATASET_STATE['model'] is None:
        # Auto-train default model if not trained yet
        train_model()

    data = request.json or {}
    can_id_input = data.get('can_id', '0x201')
    try:
        if isinstance(can_id_input, str):
            can_id = int(can_id_input.strip().replace('0x', '').replace('0X', ''), 16)
        else:
            can_id = int(can_id_input)
    except:
        can_id = 0x201

    payload = data.get('data_bytes', [200, 240, 100, 50, 0, 0, 0, 0])
    while len(payload) < 8:
        payload.append(0)

    feature_names = DATASET_STATE['feature_names']
    row = {'Parsed_CAN_ID': can_id, 'Delta_TS': 0.001}
    for i in range(8):
        row[f'Feature_DATA_{i}'] = payload[i]
    if 'Feature_DLC' in feature_names:
        row['Feature_DLC'] = 8

    feat_df = pd.DataFrame([row])[feature_names]

    model = DATASET_STATE['model']
    pred = model.predict(feat_df)[0]
    probs = model.predict_proba(feat_df)[0]
    conf = round(float(np.max(probs)) * 100, 2)

    if pred == 'BENIGN':
        threat = 'BENIGN_TRAFFIC'
        severity = 'normal'
    elif 'SPOOFING' in pred:
        threat = 'CRITICAL_SPOOFING_ATTACK'
        severity = 'critical'
    elif 'DoS' in pred:
        threat = 'HIGH_RISK_DOS_ATTACK'
        severity = 'high'
    else:
        threat = 'SUSPICIOUS_TRAFFIC'
        severity = 'warning'

    return jsonify({
        'status': 'success',
        'can_id_hex': hex(can_id).upper(),
        'predicted_class': pred,
        'threat_level': threat,
        'severity': severity,
        'confidence': conf,
        'probabilities': {cls: round(float(p) * 100, 2) for cls, p in zip(model.classes_, probs)}
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify(get_dataset_stats_dict())

@app.route('/api/export-results', methods=['GET'])
def export_results():
    if DATASET_STATE['df'] is None or DATASET_STATE['model'] is None:
        return jsonify({'error': 'Model not trained or no dataset loaded.'}), 400

    df = DATASET_STATE['df'].copy()
    X = DATASET_STATE['X']
    model = DATASET_STATE['model']

    preds = model.predict(X)
    probs = model.predict_proba(X)
    max_probs = np.max(probs, axis=1)

    df['Predicted_Attack_Type'] = preds
    df['Confidence_Score'] = (max_probs * 100).round(2)
    
    def classify_threat(pred_label):
        if pred_label == 'BENIGN':
            return 'BENIGN_TRAFFIC'
        elif 'SPOOFING' in pred_label:
            return 'CRITICAL_SPOOFING_ATTACK'
        elif 'DoS' in pred_label:
            return 'HIGH_RISK_DOS_ATTACK'
        else:
            return 'SUSPICIOUS_TRAFFIC'

    df['Threat_Level'] = df['Predicted_Attack_Type'].apply(classify_threat)

    export_path = os.path.join(tempfile.gettempdir(), "ciciov2024_detection_results.csv")
    df.to_csv(export_path, index=False)
    return send_file(export_path, as_attachment=True, download_name="ciciov2024_spoofing_detection_report.csv")


if __name__ == '__main__':
    # Auto-load benchmark dataset on startup
    with app.app_context():
        load_sample()
    print("🌐 Starting CICIoV2024 Spoofing Detector Web Application Server...")
    print("👉 Local URL: http://127.0.0.1:5000")
    print("👉 Network URL (Wi-Fi/LAN): http://192.168.1.18:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
