import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from train_uncertainty_cnn import ActionConditionedUncertaintyCNN, choose_device, load_image


def connected_components(mask: np.ndarray) -> list[dict]:
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components = []

    for y in range(height):
        for x0 in np.where(mask[y] & ~seen[y])[0]:
            if seen[y, x0] or not mask[y, x0]:
                continue
            stack = [(int(x0), y)]
            seen[y, x0] = True
            xs = []
            ys = []

            while stack:
                x, yy = stack.pop()
                xs.append(x)
                ys.append(yy)
                for nx, ny in ((x + 1, yy), (x - 1, yy), (x, yy + 1), (x, yy - 1)):
                    if 0 <= nx < width and 0 <= ny < height and not seen[ny, nx] and mask[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))

            if len(xs) > 20:
                components.append(
                    {
                        "area": len(xs),
                        "box": (min(xs), min(ys), max(xs) + 1, max(ys) + 1),
                    }
                )

    return components


def boxes_close(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int], margin: int = 16) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 + margin < bx1 or bx2 + margin < ax1 or ay2 + margin < by1 or by2 + margin < ay1)


def find(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def union(parent: list[int], a: int, b: int) -> None:
    root_a = find(parent, a)
    root_b = find(parent, b)
    if root_a != root_b:
        parent[root_b] = root_a


def detect_object(image: Image.Image) -> dict | None:
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = arr.shape
    bright_threshold = max(float(np.percentile(arr, 78)), float(arr.mean() + 0.35 * arr.std()))
    dark_threshold = min(float(np.percentile(arr, 18)), float(arr.mean() - 0.40 * arr.std()))

    pieces = []
    for kind, mask in (("bright", arr > bright_threshold), ("dark", arr < dark_threshold)):
        for component in connected_components(mask):
            x1, y1, x2, y2 = component["box"]
            box_width = x2 - x1
            box_height = y2 - y1
            box_area = box_width * box_height
            if box_width < 8 or box_height < 6 or box_area < 100:
                continue
            if box_area > 0.98 * width * height:
                continue
            aspect = max(box_width / box_height, box_height / box_width)
            if aspect > 8:
                continue
            pieces.append(
                {
                    "kind": kind,
                    "area": component["area"],
                    "box": component["box"],
                }
            )

    if not pieces:
        return None

    parent = list(range(len(pieces)))
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if boxes_close(pieces[i]["box"], pieces[j]["box"]):
                union(parent, i, j)

    groups = {}
    for i, piece in enumerate(pieces):
        groups.setdefault(find(parent, i), []).append(piece)

    candidates = []
    for group in groups.values():
        x1 = min(piece["box"][0] for piece in group)
        y1 = min(piece["box"][1] for piece in group)
        x2 = max(piece["box"][2] for piece in group)
        y2 = max(piece["box"][3] for piece in group)
        box_width = x2 - x1
        box_height = y2 - y1
        box_area = box_width * box_height
        if box_width < 18 or box_height < 18 or box_area < 450:
            continue
        crop = arr[y1:y2, x1:x2]
        contrast = float(crop.std())
        kinds = {piece["kind"] for piece in group}
        piece_area = sum(piece["area"] for piece in group)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        score = (
            0.30 * box_area
            + 0.40 * piece_area
            + 25.0 * contrast
            + 200.0 * len(kinds)
            + 0.80 * y2
            - 0.50 * abs(cx - width / 2.0)
        )
        candidates.append(
            {
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "center": (float(cx), float(cy)),
                "score": float(score),
                "contrast": contrast,
            }
        )

    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate["score"])


def read_rows(session_dir: Path) -> list[dict]:
    with (session_dir / "transitions.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def load_uncertainty_model(model_path: Path, device: torch.device) -> ActionConditionedUncertaintyCNN:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ActionConditionedUncertaintyCNN(action_dim=checkpoint["action_dim"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_mean_image(model: ActionConditionedUncertaintyCNN, session_dir: Path, row: dict, device: torch.device) -> Image.Image:
    before = load_image(session_dir / row["before_image"]).unsqueeze(0).to(device)
    action = torch.tensor(json.loads(row["action_encoding"]), dtype=torch.float32).unsqueeze(0).to(device)
    mean, _ = model(before, action)
    arr = mean[0, 0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def draw_detection(image: Image.Image, detection: dict | None, color: tuple[int, int, int]) -> Image.Image:
    out = image.convert("RGB")
    if detection is None:
        return out
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = detection["box"]
    cx, cy = detection["center"]
    draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=color, width=2)
    return out


def save_overlay(
    before: Image.Image,
    after: Image.Image,
    pred: Image.Image | None,
    before_det: dict | None,
    after_det: dict | None,
    pred_det: dict | None,
    path: Path,
) -> None:
    panels = [
        ("before", draw_detection(before, before_det, (0, 128, 255))),
        ("actual after", draw_detection(after, after_det, (0, 180, 0))),
    ]
    if pred is not None:
        panels.append(("pred after", draw_detection(pred, pred_det, (255, 140, 0))))

    width, height = panels[0][1].size
    label_height = 18
    montage = Image.new("RGB", (width * len(panels), height + label_height), "white")
    draw = ImageDraw.Draw(montage)
    for index, (label, image) in enumerate(panels):
        x = index * width
        draw.text((x + 4, 3), label, fill=(0, 0, 0))
        montage.paste(image, (x, label_height))
    montage.save(path)


def summarize(records: list[dict]) -> dict:
    tracked = [record for record in records if record["tracked"]]
    summary = {
        "transitions": len(records),
        "tracked_transitions": len(tracked),
        "tracking_rate": len(tracked) / len(records) if records else 0.0,
    }

    by_action = {}
    for action in sorted({record["action"] for record in records}):
        action_records = [record for record in tracked if record["action"] == action]
        if not action_records:
            continue
        by_action[action] = {
            "count": len(action_records),
            "mean_actual_displacement_px": float(np.mean([record["actual_displacement_px"] for record in action_records])),
            "median_actual_displacement_px": float(
                np.median([record["actual_displacement_px"] for record in action_records])
            ),
        }
        error_records = [record for record in action_records if record.get("displacement_error_px") is not None]
        if error_records:
            by_action[action]["mean_displacement_error_px"] = float(
                np.mean([record["displacement_error_px"] for record in error_records])
            )
            by_action[action]["median_displacement_error_px"] = float(
                np.median([record["displacement_error_px"] for record in error_records])
            )
    summary["by_action"] = by_action
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track cube/block displacement in a Cozmo transition dataset.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional uncertainty CNN checkpoint for predicted displacement evaluation.",
    )
    parser.add_argument("--max-overlays", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.session_dir)
    out_dir = args.session_dir / "object_tracking"
    overlay_dir = out_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    model = load_uncertainty_model(args.model, device) if args.model else None

    records = []
    for index, row in enumerate(rows):
        before = Image.open(args.session_dir / row["before_image"]).convert("L")
        after = Image.open(args.session_dir / row["after_image"]).convert("L")
        before_det = detect_object(before)
        after_det = detect_object(after)

        pred = None
        pred_det = None
        if model is not None:
            pred = predict_mean_image(model, args.session_dir, row, device)
            pred_det = detect_object(pred)

        record = {
            "trial": int(row["trial"]),
            "action": row["action"],
            "tracked": before_det is not None and after_det is not None,
            "before_cx": None,
            "before_cy": None,
            "after_cx": None,
            "after_cy": None,
            "actual_dx": None,
            "actual_dy": None,
            "actual_displacement_px": None,
            "predicted_cx": None,
            "predicted_cy": None,
            "predicted_dx": None,
            "predicted_dy": None,
            "predicted_displacement_px": None,
            "displacement_error_px": None,
        }

        if before_det is not None and after_det is not None:
            before_center = before_det["center"]
            after_center = after_det["center"]
            actual_dx = after_center[0] - before_center[0]
            actual_dy = after_center[1] - before_center[1]
            record.update(
                {
                    "before_cx": before_center[0],
                    "before_cy": before_center[1],
                    "after_cx": after_center[0],
                    "after_cy": after_center[1],
                    "actual_dx": actual_dx,
                    "actual_dy": actual_dy,
                    "actual_displacement_px": distance(before_center, after_center),
                }
            )

            if pred_det is not None:
                pred_center = pred_det["center"]
                predicted_dx = pred_center[0] - before_center[0]
                predicted_dy = pred_center[1] - before_center[1]
                record.update(
                    {
                        "predicted_cx": pred_center[0],
                        "predicted_cy": pred_center[1],
                        "predicted_dx": predicted_dx,
                        "predicted_dy": predicted_dy,
                        "predicted_displacement_px": distance(before_center, pred_center),
                        "displacement_error_px": distance(pred_center, after_center),
                    }
                )

        records.append(record)

        if index < args.max_overlays:
            save_overlay(
                before,
                after,
                pred,
                before_det,
                after_det,
                pred_det,
                overlay_dir / f"{int(row['trial']):04d}_{row['action']}.png",
            )

    csv_path = out_dir / "object_tracking.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = summarize(records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")
    print(f"Wrote overlays to {overlay_dir}")


if __name__ == "__main__":
    main()
