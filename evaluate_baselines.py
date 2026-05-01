import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(array: np.ndarray, path: Path) -> None:
    image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8))
    image.save(path)


def read_transitions(session_dir: Path) -> list[dict]:
    metadata_path = session_dir / "transitions.csv"
    with metadata_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    transitions = []
    for row in rows:
        before = session_dir / row["before_image"]
        after = session_dir / row["after_image"]
        transitions.append(
            {
                "trial": int(row["trial"]),
                "action": row["action"],
                "action_encoding": json.loads(row["action_encoding"]),
                "before": before,
                "after": after,
            }
        )
    return transitions


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def split_data(transitions: list[dict], test_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    shuffled = transitions[:]
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, int(round(len(shuffled) * test_fraction)))
    return shuffled[test_count:], shuffled[:test_count]


def train_action_mean_delta(transitions: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    deltas_by_action = defaultdict(list)
    for item in transitions:
        before = load_image(item["before"])
        after = load_image(item["after"])
        deltas_by_action[item["action"]].append(after - before)

    model = {}
    for action, deltas in deltas_by_action.items():
        stack = np.stack(deltas, axis=0)
        model[action] = {
            "mean_delta": np.mean(stack, axis=0),
            "var_delta": np.var(stack, axis=0),
        }
    return model


def make_montage(before: np.ndarray, no_change: np.ndarray, action_delta: np.ndarray, actual: np.ndarray) -> Image.Image:
    labels = ["before", "no change", "action mean", "actual"]
    images = [
        Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
        for arr in [before, no_change, action_delta, actual]
    ]
    width, height = images[0].size
    label_height = 18
    montage = Image.new("RGB", (width * len(images), height + label_height), "white")
    draw = ImageDraw.Draw(montage)
    for i, (label, image) in enumerate(zip(labels, images)):
        x = i * width
        montage.paste(image, (x, label_height))
        draw.text((x + 4, 3), label, fill=(0, 0, 0))
    return montage


def evaluate(session_dir: Path, test_fraction: float, seed: int) -> dict:
    transitions = read_transitions(session_dir)
    if len(transitions) < 2:
        raise ValueError("Need at least 2 transitions to evaluate a train/test split.")

    train, test = split_data(transitions, test_fraction=test_fraction, seed=seed)
    model = train_action_mean_delta(train)
    global_mean_delta = np.mean(
        [model[action]["mean_delta"] for action in model],
        axis=0,
    )

    rows = []
    per_action = defaultdict(lambda: {"count": 0, "no_change_mse": [], "action_delta_mse": []})
    predictions_dir = session_dir / "baseline_predictions"
    predictions_dir.mkdir(exist_ok=True)

    for item in test:
        before = load_image(item["before"])
        actual = load_image(item["after"])
        action_stats = model.get(item["action"])
        mean_delta = action_stats["mean_delta"] if action_stats else global_mean_delta

        no_change_pred = before
        action_delta_pred = np.clip(before + mean_delta, 0.0, 1.0)

        no_change_mse = mse(no_change_pred, actual)
        action_delta_mse = mse(action_delta_pred, actual)
        rows.append(
            {
                "trial": item["trial"],
                "action": item["action"],
                "no_change_mse": no_change_mse,
                "action_delta_mse": action_delta_mse,
            }
        )

        stats = per_action[item["action"]]
        stats["count"] += 1
        stats["no_change_mse"].append(no_change_mse)
        stats["action_delta_mse"].append(action_delta_mse)

        montage = make_montage(before, no_change_pred, action_delta_pred, actual)
        montage.save(predictions_dir / f"{item['trial']:04d}_{item['action']}.png")

    metrics = {
        "session_dir": str(session_dir),
        "train_count": len(train),
        "test_count": len(test),
        "overall": {
            "no_change_mse": float(np.mean([row["no_change_mse"] for row in rows])),
            "action_delta_mse": float(np.mean([row["action_delta_mse"] for row in rows])),
        },
        "per_action": {
            action: {
                "count": stats["count"],
                "no_change_mse": float(np.mean(stats["no_change_mse"])),
                "action_delta_mse": float(np.mean(stats["action_delta_mse"])),
            }
            for action, stats in sorted(per_action.items())
        },
        "empirical_delta_variance_by_action": {
            action: float(np.mean(stats["var_delta"]))
            for action, stats in sorted(model.items())
        },
    }

    (session_dir / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (session_dir / "baseline_eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["trial", "action", "no_change_mse", "action_delta_mse"])
        writer.writeheader()
        writer.writerows(rows)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate simple action-conditioned image prediction baselines.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate(args.session_dir, test_fraction=args.test_fraction, seed=args.seed)
    print(json.dumps(metrics["overall"], indent=2))
    print(f"Wrote metrics to {args.session_dir / 'baseline_metrics.json'}")
    print(f"Wrote prediction montages to {args.session_dir / 'baseline_predictions'}")


if __name__ == "__main__":
    main()
