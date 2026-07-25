import os
import sys
import glob
import json
import zipfile

# Ensure UTF-8 output encoding on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd

import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

def extract_zip_if_needed(zip_path, extract_dir="extracted_dataset"):
    """
    Extracts all CSV files from a ZIP archive.
    """
    os.makedirs(extract_dir, exist_ok=True)
    csv_files = []
    print(f"📦 Extracting dataset archive: {zip_path} ...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    
    for root, _, files in os.walk(extract_dir):
        for file in files:
            if file.endswith(".csv"):
                csv_files.append(os.path.join(root, file))
    print(f"✅ Found {len(csv_files)} CSV dataset file(s) inside archive.")
    return csv_files

def load_and_preprocess_ciciov2024(data_source):
    """
    Loads CICIoV2024 CSV/ZIP dataset, detects schemas, and builds feature matrix X and target y.
    """
    csv_files = []
    
    if os.path.isdir(data_source):
        csv_files = glob.glob(os.path.join(data_source, "**/*.csv"), recursive=True)
    elif data_source.endswith(".zip"):
        csv_files = extract_zip_if_needed(data_source)
    elif data_source.endswith(".csv"):
        csv_files = [data_source]
    else:
        raise ValueError(f"Unsupported file format: {data_source}")

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_source}")

    dfs = []
    for f in csv_files:
        try:
            print(f"📄 Loading CSV dataset: {f} ...")
            df_temp = pd.read_csv(f)
            # Infer label from filename if missing from columns
            fname_upper = os.path.basename(f).upper()
            if 'Label' not in df_temp.columns and 'Attack_Type' not in df_temp.columns:
                if 'GAS' in fname_upper:
                    df_temp['Attack_Type'] = 'GAS_SPOOFING'
                elif 'RPM' in fname_upper:
                    df_temp['Attack_Type'] = 'RPM_SPOOFING'
                elif 'SPEED' in fname_upper:
                    df_temp['Attack_Type'] = 'SPEED_SPOOFING'
                elif 'STEERING' in fname_upper:
                    df_temp['Attack_Type'] = 'STEERING_WHEEL_SPOOFING'
                elif 'DOS' in fname_upper:
                    df_temp['Attack_Type'] = 'DoS_ATTACK'
                else:
                    df_temp['Attack_Type'] = 'BENIGN'
            dfs.append(df_temp)
        except Exception as e:
            print(f"⚠️ Warning: Could not read {f}: {e}")

    if not dfs:
        raise ValueError("Failed to load any valid CSV data.")

    df = pd.concat(dfs, ignore_index=True)
    print(f"📊 Total raw rows loaded: {len(df)}")

    # Column Mapping & Standardizing
    cols = {c.upper().strip(): c for c in df.columns}
    
    # Identify CAN ID column
    can_id_col = None
    for cand in ['CAN_ID_DEC', 'CAN_ID', 'ARBITRATION_ID', 'ID', 'CAN_ID_DECIMAL']:
        if cand in cols:
            can_id_col = cols[cand]
            break
            
    # Identify Label column
    label_col = None
    for cand in ['ATTACK_TYPE', 'LABEL', 'CLASS', 'CATEGORY', 'ATTACK']:
        if cand in cols:
            label_col = cols[cand]
            break

    if label_col is None:
        # Fallback binary / benign labeling if absent
        df['Attack_Type'] = 'UNKNOWN_TRAFFIC'
        label_col = 'Attack_Type'

    # Convert CAN ID to numeric
    if can_id_col:
        def parse_can_id(val):
            try:
                if isinstance(val, str):
                    val_str = val.strip().replace('0x', '').replace('0X', '')
                    return int(val_str, 16)
                return int(val)
            except:
                return 0
        df['Parsed_CAN_ID'] = df[can_id_col].apply(parse_can_id)
    else:
        df['Parsed_CAN_ID'] = 0

    # Ensure payload data bytes (DATA_0 to DATA_7)
    payload_cols = []
    for i in range(8):
        col_name = f'DATA_{i}'
        found_col = None
        for c in df.columns:
            if c.upper().strip() in [col_name, f'D{i}', f'BYTE_{i}', f'DATA{i}']:
                found_col = c
                break
        if found_col:
            payload_cols.append(found_col)
            df[f'Feature_DATA_{i}'] = pd.to_numeric(df[found_col], errors='coerce').fillna(0)
        else:
            df[f'Feature_DATA_{i}'] = 0

    # Timestamp delta inter-arrival time feature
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

    # Feature List
    feature_names = ['Parsed_CAN_ID', 'Delta_TS'] + [f'Feature_DATA_{i}' for i in range(8)]
    
    # Handle DLC feature if present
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

    return df, X, y, feature_names

def run_spoofing_detection_pipeline(data_path):
    print("=" * 75)
    print("🚀 CICIoV2024 CAN BUS SPOOFING ATTACK DETECTION PIPELINE")
    print("=" * 75)

    df_raw, X, y, feature_names = load_and_preprocess_ciciov2024(data_path)

    print("\n📌 Dataset Class Distribution:")
    class_counts = y.value_counts()
    for cls, count in class_counts.items():
        pct = (count / len(y)) * 100
        print(f"  - {cls:<25}: {count:>7} samples ({pct:5.2f}%)")

    # Train / Test Split
    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X, y, df_raw, test_size=0.3, random_state=42, stratify=y if len(y.unique()) > 1 else None
    )

    print(f"\n🧠 Training ML Models (Train size: {len(X_train)}, Test size: {len(X_test)})...")
    
    models = {
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        "Extra Trees Classifier": ExtraTreesClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=12, random_state=42)
    }

    best_model_name = None
    best_model = None
    best_accuracy = -1.0
    best_report = None
    best_cm = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"  🔹 {name:<26} Accuracy: {acc * 100:.2f}%")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model
            best_report = classification_report(y_test, y_pred, output_dict=True)
            best_cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    print(f"\n🏆 Best Model Selected: {best_model_name} (Accuracy: {best_accuracy * 100:.2f}%)")

    # Classification Report Summary
    print("\n📈 Detailed Performance Metrics (Classification Report):")
    print(f"{'Class / Attack Type':<26} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 72)
    for label, metrics in best_report.items():
        if isinstance(metrics, dict):
            p = metrics['precision'] * 100
            r = metrics['recall'] * 100
            f1 = metrics['f1-score'] * 100
            sup = metrics['support']
            print(f"{label:<26} {p:>9.2f}%   {r:>9.2f}%   {f1:>9.2f}%   {sup:>9}")

    # Confusion Matrix
    print("\n🧩 Confusion Matrix:")
    labels_list = list(best_model.classes_)
    print("Labels: ", labels_list)
    print(best_cm)

    # Feature Importance Breakdown
    if hasattr(best_model, 'feature_importances_'):
        print("\n🔍 Feature Importance Breakdown (Key Attack Indicators):")
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        for idx in indices:
            fname = feature_names[idx]
            imp = importances[idx] * 100
            print(f"  - {fname:<20}: {imp:6.2f}%")

    # Predict on entire dataset & Export Results
    print("\n⚡ Running Full Spoofing Threat Inference on Dataset...")
    full_preds = best_model.predict(X)
    full_probs = best_model.predict_proba(X)
    max_probs = np.max(full_probs, axis=1)

    df_results = df_raw.copy()
    df_results['Predicted_Attack_Type'] = full_preds
    df_results['Confidence_Score'] = (max_probs * 100).round(2)
    
    def classify_threat(pred_label):
        if pred_label == 'BENIGN':
            return 'BENIGN_TRAFFIC'
        elif 'SPOOFING' in pred_label:
            return 'CRITICAL_SPOOFING_ATTACK'
        elif 'DoS' in pred_label:
            return 'HIGH_RISK_DOS_ATTACK'
        else:
            return 'SUSPICIOUS_TRAFFIC'

    df_results['Threat_Level'] = df_results['Predicted_Attack_Type'].apply(classify_threat)

    output_csv = "spoofing_detection_results.csv"
    df_results.to_csv(output_csv, index=False)
    print(f"💾 Full detection predictions saved to: {os.path.abspath(output_csv)}")

    # Save summary json report
    summary = {
        'total_packets_analyzed': len(df_results),
        'best_model': best_model_name,
        'accuracy_percentage': round(best_accuracy * 100, 2),
        'detected_threats_summary': df_results['Threat_Level'].value_counts().to_dict(),
        'attack_class_breakdown': df_results['Predicted_Attack_Type'].value_counts().to_dict()
    }
    
    with open("detection_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n✅ DETECT SPOOFING ATTACK COMPLETE!")
    print(f"📊 Total CAN Packets Analyzed: {len(df_results)}")
    print(f"🚨 Spoofing & Malicious Packets Identified: {len(df_results[df_results['Threat_Level'] != 'BENIGN_TRAFFIC'])}")
    print(f"🛡️ Normal / Benign Packets: {len(df_results[df_results['Threat_Level'] == 'BENIGN_TRAFFIC'])}")
    print("=" * 75)

    return summary

if __name__ == "__main__":
    target_path = None
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    else:
        # Check for zip or csv in directory
        zips = glob.glob("*.zip")
        csvs = [c for c in glob.glob("*.csv") if c != "spoofing_detection_results.csv"]
        if zips:
            target_path = zips[0]
            print(f"Found local ZIP archive: {target_path}")
        elif csvs:
            target_path = csvs[0]
            print(f"Found local CSV dataset: {target_path}")
        else:
            print("ℹ️ No local dataset file found. Generating benchmark CICIoV2024 dataset for immediate testing...")
            from generate_sample import generate_ciciov2024_sample
            generate_ciciov2024_sample("ciciov2024_sample.csv")
            target_path = "ciciov2024_sample.csv"

    run_spoofing_detection_pipeline(target_path)
