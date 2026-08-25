"""
Generates a synthetic CSV shaped like CICIDS2017 flow data, so the training
pipeline can be demoed end-to-end without downloading the real ~6GB dataset.

This is ONLY a stand-in. For a real, defensible model, download the actual
CICIDS2017 CSVs (see backend/data/README.md) and drop them in backend/data/ -
train_model.py will use those automatically instead of this synthetic set.

The synthetic generator draws benign flows and attack flows from different
distributions that mimic real CICIDS2017 tendencies (attacks: many small
packets, tiny inter-arrival times, high packets/sec, near-zero backward
traffic for DoS/PortScan-style floods) so the resulting demo model behaves
sensibly, but it is NOT a substitute for training on real traffic captures.
"""
import numpy as np
import pandas as pd
from pathlib import Path

from features import FEATURE_ORDER, BENIGN_LABEL

RNG = np.random.default_rng(42)
OUT_PATH = Path(__file__).parent / "data" / "sample_cicids2017.csv"


def _benign_rows(n):
    return {
        "Flow Duration": RNG.normal(1_000_000, 300_000, n).clip(1000),
        "Total Fwd Packets": RNG.poisson(14, n) + 1,
        "Total Backward Packets": RNG.poisson(12, n) + 1,
        "Total Length of Fwd Packets": RNG.normal(1600, 500, n).clip(40),
        "Total Length of Bwd Packets": RNG.normal(1500, 500, n).clip(0),
        "Fwd Packet Length Max": RNG.normal(520, 120, n).clip(20),
        "Fwd Packet Length Mean": RNG.normal(210, 60, n).clip(20),
        "Bwd Packet Length Max": RNG.normal(520, 120, n).clip(0),
        "Bwd Packet Length Mean": RNG.normal(190, 60, n).clip(0),
        "Flow Bytes/s": RNG.normal(3000, 1500, n).clip(1),
        "Flow Packets/s": RNG.normal(20, 8, n).clip(0.1),
        "Flow IAT Mean": RNG.normal(90_000, 30_000, n).clip(1),
        "Flow IAT Std": RNG.normal(38_000, 15_000, n).clip(0),
        "Fwd IAT Mean": RNG.normal(95_000, 30_000, n).clip(0),
        "Bwd IAT Mean": RNG.normal(100_000, 30_000, n).clip(0),
        "Fwd PSH Flags": RNG.integers(0, 2, n),
        "SYN Flag Count": RNG.integers(0, 2, n),
        "RST Flag Count": np.zeros(n),
        "PSH Flag Count": RNG.integers(0, 4, n),
        "ACK Flag Count": RNG.integers(2, 12, n),
        "Average Packet Size": RNG.normal(260, 70, n).clip(20),
        "Down/Up Ratio": RNG.normal(1.0, 0.3, n).clip(0),
        "Fwd Header Length": RNG.normal(240, 60, n).clip(20),
        "Bwd Header Length": RNG.normal(200, 60, n).clip(0),
        "Subflow Fwd Bytes": RNG.normal(1600, 500, n).clip(40),
    }


def _attack_rows(n):
    # Mimics a mix of DoS/DDoS + PortScan style floods: bursts of small
    # packets, near-zero inter-arrival time, lopsided fwd/bwd ratio.
    return {
        "Flow Duration": RNG.normal(500, 400, n).clip(1),
        "Total Fwd Packets": RNG.poisson(900, n) + 50,
        "Total Backward Packets": RNG.poisson(2, n),
        "Total Length of Fwd Packets": RNG.normal(80_000, 40_000, n).clip(100),
        "Total Length of Bwd Packets": RNG.normal(50, 80, n).clip(0),
        "Fwd Packet Length Max": RNG.normal(60, 25, n).clip(1),
        "Fwd Packet Length Mean": RNG.normal(55, 20, n).clip(1),
        "Bwd Packet Length Max": RNG.normal(10, 15, n).clip(0),
        "Bwd Packet Length Mean": RNG.normal(5, 8, n).clip(0),
        "Flow Bytes/s": RNG.normal(700_000, 300_000, n).clip(1),
        "Flow Packets/s": RNG.normal(35_000, 15_000, n).clip(1),
        "Flow IAT Mean": RNG.normal(3, 5, n).clip(0),
        "Flow IAT Std": RNG.normal(2, 3, n).clip(0),
        "Fwd IAT Mean": RNG.normal(2, 3, n).clip(0),
        "Bwd IAT Mean": RNG.normal(1, 2, n).clip(0),
        "Fwd PSH Flags": RNG.integers(0, 2, n),
        "SYN Flag Count": RNG.integers(0, 2, n),
        "RST Flag Count": RNG.integers(0, 2, n),
        "PSH Flag Count": RNG.integers(0, 2, n),
        "ACK Flag Count": RNG.integers(0, 3, n),
        "Average Packet Size": RNG.normal(58, 20, n).clip(1),
        "Down/Up Ratio": RNG.normal(0.05, 0.05, n).clip(0),
        "Fwd Header Length": RNG.normal(35_000, 15_000, n).clip(20),
        "Bwd Header Length": RNG.normal(30, 40, n).clip(0),
        "Subflow Fwd Bytes": RNG.normal(80_000, 40_000, n).clip(100),
    }


def generate(n_benign=9000, n_attack=4000):
    benign = pd.DataFrame(_benign_rows(n_benign))
    benign["Label"] = BENIGN_LABEL

    attack = pd.DataFrame(_attack_rows(n_attack))
    labels = RNG.choice(
        ["DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "Bot"], size=n_attack
    )
    attack["Label"] = labels

    df = pd.concat([benign, attack], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df = df[FEATURE_ORDER + ["Label"]]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote synthetic dataset: {OUT_PATH} ({len(df)} rows)")
    return OUT_PATH


if __name__ == "__main__":
    generate()
