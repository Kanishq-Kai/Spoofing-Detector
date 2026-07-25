import os
import random
import pandas as pd
import numpy as np

def generate_ciciov2024_sample(output_path="ciciov2024_sample.csv", num_samples=5000):
    """
    Generates a realistic sample dataset matching the CICIoV2024 CAN Bus intrusion detection dataset schema.
    Includes Benign traffic and Spoofing attacks (GAS, RPM, SPEED, STEERING_WHEEL spoofing).
    """
    np.random.seed(42)
    random.seed(42)

    # Standard CAN IDs for Ford 2019 vehicle CAN network
    BENIGN_CAN_IDS = [0x120, 0x130, 0x180, 0x220, 0x240, 0x260, 0x316, 0x329, 0x350, 0x440, 0x450, 0x500]
    SPOOFING_PROFILES = {
        'GAS_SPOOFING': {'can_id': 0x201, 'target_bytes': [1, 2], 'val_range': (200, 255)},
        'RPM_SPOOFING': {'can_id': 0x1DC, 'target_bytes': [0, 1], 'val_range': (220, 255)},
        'SPEED_SPOOFING': {'can_id': 0x1D0, 'target_bytes': [2, 3], 'val_range': (230, 255)},
        'STEERING_WHEEL_SPOOFING': {'can_id': 0x086, 'target_bytes': [0, 1, 2], 'val_range': (180, 250)},
        'DoS_ATTACK': {'can_id': 0x000, 'target_bytes': [0, 1, 2, 3, 4, 5, 6, 7], 'val_range': (255, 255)}
    }

    records = []
    current_time = 1710000000.0

    for i in range(num_samples):
        current_time += random.uniform(0.0001, 0.005) # ~100-500 Hz CAN bus frequency
        
        # 65% Benign, 35% Malicious / Spoofing
        is_malicious = random.random() < 0.35
        
        if not is_malicious:
            can_id = random.choice(BENIGN_CAN_IDS)
            label = "BENIGN"
            attack_type = "BENIGN"
            dlc = 8
            data = [random.randint(0, 120) for _ in range(8)]
        else:
            attack_type = random.choice(list(SPOOFING_PROFILES.keys()))
            label = "SPOOFING" if "SPOOFING" in attack_type else "DoS"
            profile = SPOOFING_PROFILES[attack_type]
            can_id = profile['can_id']
            dlc = 8
            data = [random.randint(0, 100) for _ in range(8)]
            for tb in profile['target_bytes']:
                data[tb] = random.randint(*profile['val_range'])

        record = {
            'Timestamp': round(current_time, 6),
            'CAN_ID': hex(can_id).upper().replace('0X', ''),
            'CAN_ID_Dec': can_id,
            'DLC': dlc,
            'DATA_0': data[0],
            'DATA_1': data[1],
            'DATA_2': data[2],
            'DATA_3': data[3],
            'DATA_4': data[4],
            'DATA_5': data[5],
            'DATA_6': data[6],
            'DATA_7': data[7],
            'Label': label,
            'Attack_Type': attack_type
        }
        records.append(record)

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"Generated benchmark CICIoV2024 dataset with {len(df)} records at: {os.path.abspath(output_path)}")
    return df

if __name__ == "__main__":
    generate_ciciov2024_sample()
