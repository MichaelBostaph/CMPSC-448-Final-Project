"""Single-agent offline security replay lab.

This has the same detection, bounded-memory, balanced-replay, feedback, and
simulated-control behavior as the red/blue/orchestrator lab, but one class
owns every step. It processes labeled CSV rows only: no scanning, packets,
exploits, or changes to real systems.

Example:
    python single_agent_security_replay_lab.py --csv UNSW_NB15_training-set.csv --events 60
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
class Detection:
    row_id: int
    category: str
    confidence: float
    reason: str


@dataclass
class Controls:
    blocked: set[str] = field(default_factory=set)
    audit: list[str] = field(default_factory=list)


def find_column(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    columns = {str(column).strip().lower(): column for column in df.columns}
    return next((columns.get(name.strip().lower()) for name in names
                 if name.strip().lower() in columns), None)


def load_dataset(path: Path, max_rows: int) -> tuple[pd.DataFrame, str, str | None]:
    df = pd.read_csv(path, nrows=max_rows, low_memory=False)
    df.columns = [str(column).strip() for column in df.columns]

    label_column = find_column(df, LABEL_NAMES)
    if label_column is None:
        raise ValueError(f"No label column found; expected one of {LABEL_NAMES}")

    category_column = find_column(df, ATTACK_NAMES)
    label_text = df[label_column].fillna(0).astype(str).str.strip().str.lower()
    df["_attack"] = label_text.isin({"1", "attack", "malicious", "anomaly"})

    if category_column:
        category = df[category_column].fillna("Benign").astype(str).str.strip()
        df.loc[category.str.lower().isin({"normal", "benign", "0", ""}), "_attack"] = False
        df["_category"] = category
    else:
        df["_category"] = np.where(df["_attack"], "attack", "Benign")

    return df, label_column, category_column


def prepare_features(df: pd.DataFrame, label_column: str, category_column: str | None) -> pd.DataFrame:
    # Remove all ground-truth fields to prevent label leakage.
    excluded = {"_attack", "_category", label_column}
    if category_column:
        excluded.add(category_column)

    features = df.drop(columns=list(excluded), errors="ignore")
    features = features.apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna(axis=1, how="all").fillna(0.0)
    if features.empty:
        raise ValueError("No usable numeric features.")
    return features


class SecurityReplayAgent:
    """One agent that trains, chooses tests, detects, remembers, and responds."""

    def __init__(self, memory_size: int = 100, memory_distance: float = 2.5):
        self.memory_size = memory_size
        self.memory = defaultdict(lambda: deque(maxlen=self.memory_size))
        self.memory_distance = memory_distance
        self.controls = Controls()

    def fit(self, training_features: pd.DataFrame, labels: pd.Series, categories: pd.Series) -> None:
        benign = training_features.loc[~labels]
        if benign.empty:
            raise ValueError("The training partition must contain benign rows.")

        self.center = benign.median().to_numpy(float)
        self.scale = (benign - benign.median()).abs().median().to_numpy(float)
        self.scale = np.where(self.scale < 1e-9, 1.0, self.scale)
        benign_scores = self.anomaly_scores(benign.to_numpy(float))
        self.threshold = max(3.5, float(np.quantile(benign_scores, 0.99)))

        # Historical confirmed attacks initialize the same bounded case memory.
        for category, group in training_features.loc[labels].groupby(categories.loc[labels]):
            for values in group.head(self.memory_size).to_numpy(float):
                self.remember(str(category), values)

    def normalize(self, values: np.ndarray) -> np.ndarray:
        return np.clip((values - self.center) / self.scale, -25, 25)

    def anomaly_scores(self, matrix: np.ndarray) -> np.ndarray:
        deviations = np.clip(np.abs((matrix - self.center) / self.scale), 0, 25)
        return np.quantile(deviations, 0.90, axis=1)

    def remember(self, category: str, values: np.ndarray) -> None:
        self.memory[category].append(self.normalize(values))

    def closest_memory_match(self, values: np.ndarray) -> tuple[str | None, float]:
        point, closest_category, closest_distance = self.normalize(values), None, np.inf
        for category, examples in self.memory.items():
            if examples:
                distance = min(float(np.sqrt(np.mean((point - example) ** 2)))
                               for example in examples)
                if distance < closest_distance:
                    closest_category, closest_distance = category, distance
        return closest_category, closest_distance

    def investigate(self, row_id: int, category: str, values: np.ndarray) -> Detection | None:
        score = float(self.anomaly_scores(values.reshape(1, -1))[0])
        matched_category, distance = self.closest_memory_match(values)
        memory_hit = matched_category is not None and distance <= self.memory_distance

        if score < self.threshold and not memory_hit:
            return None

        confidence = min(1.0, max(score / (2 * self.threshold), 1 - distance / 5))
        if memory_hit:
            reason = f"memory match={matched_category}, distance={distance:.2f}"
        else:
            reason = f"anomaly={score:.2f}, threshold={self.threshold:.2f}"
        return Detection(row_id, category, confidence, reason)

    def balanced_attack_replay(self, replay: pd.DataFrame, features: pd.DataFrame, count: int):
        attacks = replay[replay["_attack"]]
        if attacks.empty:
            raise ValueError("Replay partition contains no labelled attacks.")

        pools = [group.sample(frac=1, random_state=42 + number)
                 for number, (_, group) in enumerate(attacks.groupby("_category"))]
        selected_ids: list[int] = []
        while len(selected_ids) < count and any(not pool.empty for pool in pools):
            for pool in pools:
                if len(selected_ids) == count:
                    break
                if not pool.empty:
                    selected_ids.append(pool.index[0])
                    pool.drop(pool.index[0], inplace=True)

        for row_id in selected_ids:
            yield int(row_id), str(replay.at[row_id, "_category"]), features.loc[row_id].to_numpy(float)

    def run(self, df: pd.DataFrame, features: pd.DataFrame, events: int) -> None:
        split = max(1, int(0.70 * len(df)))
        training, replay = df.iloc[:split], df.iloc[split:]
        self.fit(features.iloc[:split], training["_attack"], training["_category"])

        misses = 0
        chosen_events = list(self.balanced_attack_replay(replay, features.iloc[split:], events))
        print(f"Training rows: {len(training)} | replay rows: {len(replay)}")

        for number, (row_id, category, values) in enumerate(chosen_events, start=1):
            detection = self.investigate(row_id, category, values)
            if detection is None:
                misses += 1
                print(f"MISS  #{number} row={row_id} category={category}")
            else:
                self.controls.blocked.add(category)
                self.controls.audit.append(f"Simulated alert/block policy for {category}")
                print(f"ALERT #{number} row={row_id} category={category} "
                      f"confidence={detection.confidence:.2f} ({detection.reason})")

            # Confirmed offline feedback: retain every replayed attack, including misses.
            self.remember(category, values)

        total = len(chosen_events)
        print(f"\nMisses: {misses}/{total} ({misses / total if total else 0:.1%})")
        print("Remembered categories:", sorted(self.memory))
        print("Simulated controls:", sorted(self.controls.blocked))


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-agent offline security replay lab")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--events", type=int, default=40)
    args = parser.parse_args()

    df, label_column, category_column = load_dataset(args.csv, args.max_rows)
    print(f"Loaded label={label_column!r}, attack_category={category_column!r}")
    SecurityReplayAgent().run(df, prepare_features(df, label_column, category_column), args.events)


if __name__ == "__main__":
    main()