"""Offline red/blue replay lab with bounded attack-pattern memory.
It only processes labelled CSV rows: no scanning, packets, exploits, or real controls.

Example: python red_blue_multiagent_lab_v3.py --csv UNSW_NB15_training-set.csv --events 60
"""
from __future__ import annotations
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

LABEL_NAMES = ("label", " Label", "Label", "class")
ATTACK_NAMES = ("attack_cat", "Attack", "attack", "Category")

@dataclass
class Event:
    row_id: int
    category: str
    values: np.ndarray

@dataclass
class Detection:
    row_id: int
    category: str
    confidence: float
    reason: str

@dataclass
class Controls:
    blocked: set[str] = field(default_factory=set)
    audit: list[str] = field(default_factory=list)

def find_column(df, names):
    cols = {str(c).strip().lower(): c for c in df.columns}
    return next((cols.get(n.strip().lower()) for n in names if n.strip().lower() in cols), None)

def load(path: Path, max_rows: int):
    df = pd.read_csv(path, nrows=max_rows, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    label = find_column(df, LABEL_NAMES)
    if label is None:
        raise ValueError(f"No label column found; expected one of {LABEL_NAMES}")
    attack = find_column(df, ATTACK_NAMES)
    text = df[label].fillna(0).astype(str).str.strip().str.lower()
    df["_attack"] = text.isin({"1", "attack", "malicious", "anomaly"})
    if attack:
        category = df[attack].fillna("Benign").astype(str).str.strip()
        df.loc[category.str.lower().isin({"normal", "benign", "0", ""}), "_attack"] = False
        df["_category"] = category
    else:
        df["_category"] = np.where(df["_attack"], "attack", "Benign")
    return df, label, attack

def features(df, label, attack):
    # Do not retain the dataset's answer columns as detector features.
    drop = {"_attack", "_category", label}
    if attack: drop.add(attack)
    x = df.drop(columns=list(drop), errors="ignore").apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all").fillna(0.0)
    if x.empty: raise ValueError("No usable numeric features.")
    return x

class RedTeam:
    def choose(self, df, x, count):
        attacks = df[df["_attack"]]
        if attacks.empty: raise ValueError("Replay split contains no labelled attacks.")
        # Balanced categories prevent easy classes from hiding misses in rare categories.
        pools = [g.sample(frac=1, random_state=42+i) for i, (_, g) in enumerate(attacks.groupby("_category"))]
        ids = []
        while len(ids) < count and any(not p.empty for p in pools):
            for pool in pools:
                if len(ids) == count: break
                if not pool.empty:
                    ids.append(pool.index[0]); pool.drop(pool.index[0], inplace=True)
        return [Event(int(i), str(df.at[i, "_category"]), x.loc[i].to_numpy(float)) for i in ids]

class BlueTeam:
    def __init__(self, memory_size=100):
        self.memory = defaultdict(lambda: deque(maxlen=memory_size))

    def fit(self, x, labels, categories):
        benign = x.loc[~labels]
        if benign.empty: raise ValueError("Training partition must contain benign rows.")
        self.center = benign.median().to_numpy(float)
        self.scale = (benign-benign.median()).abs().median().to_numpy(float)
        self.scale = np.where(self.scale < 1e-9, 1.0, self.scale)
        # Per-dataset calibration reduces misses from an unsuitable fixed threshold.
        self.threshold = max(3.5, float(np.quantile(self.scores(benign.to_numpy(float)), .99)))
        # Seed case memory only from historical labelled training attacks.
        for category, group in x.loc[labels].groupby(categories.loc[labels]):
            for row in group.head(100).to_numpy(float): self.remember(str(category), row)

    def norm(self, values): return np.clip((values-self.center)/self.scale, -25, 25)
    def scores(self, matrix):
        z = np.clip(np.abs((matrix-self.center)/self.scale), 0, 25)
        return np.quantile(z, .90, axis=1)

    def remember(self, category, values):
        self.memory[category].append(self.norm(values))

    def memory_match(self, values):
        point, best_category, best = self.norm(values), None, np.inf
        for category, examples in self.memory.items():
            if examples:
                distance = min(float(np.sqrt(np.mean((point-e)**2))) for e in examples)
                if distance < best: best_category, best = category, distance
        return best_category, best

    def investigate(self, event):
        score = float(self.scores(event.values.reshape(1, -1))[0])
        category, distance = self.memory_match(event.values)
        hit = category is not None and distance <= 2.5
        if score < self.threshold and not hit: return None
        confidence = min(1., max(score/(2*self.threshold), 1-distance/5))
        reason = f"memory match={category}, distance={distance:.2f}" if hit else f"anomaly={score:.2f}, threshold={self.threshold:.2f}"
        return Detection(event.row_id, event.category, confidence, reason)

class Orchestrator:
    def run(self, df, x, events):
        split = max(1, int(.70*len(df)))
        train, replay = df.iloc[:split], df.iloc[split:]
        blue = BlueTeam()
        blue.fit(x.iloc[:split], train["_attack"], train["_category"])
        chosen, controls, misses = RedTeam().choose(replay, x.iloc[split:], events), Controls(), 0
        print(f"Training rows: {len(train)} | replay rows: {len(replay)}")
        for n, event in enumerate(chosen, 1):
            detection = blue.investigate(event)
            if detection is None:
                misses += 1; print(f"MISS  #{n} row={event.row_id} category={event.category}")
            else:
                controls.blocked.add(event.category)
                controls.audit.append(f"Simulated alert/block policy for {event.category}")
                print(f"ALERT #{n} row={event.row_id} category={event.category} confidence={detection.confidence:.2f} ({detection.reason})")
            # Analyst-confirmed offline feedback: learn every replayed attack, including misses.
            blue.remember(event.category, event.values)
        total = len(chosen)
        print(f"\nMisses: {misses}/{total} ({misses/total if total else 0:.1%})")
        print("Remembered categories:", sorted(blue.memory))
        print("Simulated controls:", sorted(controls.blocked))

def main():
    parser = argparse.ArgumentParser(description="Offline adaptive red/blue replay lab")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--events", type=int, default=40)
    args = parser.parse_args()
    df, label, attack = load(args.csv, args.max_rows)
    print(f"Loaded label={label!r}, attack_category={attack!r}")
    Orchestrator().run(df, features(df, label, attack), args.events)

if __name__ == "__main__": main()