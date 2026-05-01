import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def image_stats(path: Path) -> dict:
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image, dtype=np.float32)
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    channel_means = arr.mean(axis=(0, 1))
    saturation = np.mean((arr <= 2) | (arr >= 253))
    brightness = float(arr.mean() / 255.0)
    channel_gap = float(channel_means.max() - channel_means.min())
    vertical_diffs_by_column = np.abs(np.diff(gray, axis=0)).mean(axis=0)
    stripe_score = float(np.percentile(vertical_diffs_by_column, 95))
    return {
        "path": path,
        "brightness": brightness,
        "saturation": float(saturation),
        "channel_gap": channel_gap,
        "stripe_score": stripe_score,
        "mean_r": float(channel_means[0]),
        "mean_g": float(channel_means[1]),
        "mean_b": float(channel_means[2]),
    }


def is_suspicious(stats: dict) -> bool:
    return (
        stats["brightness"] > 0.88
        or stats["brightness"] < 0.05
        or stats["saturation"] > 0.35
        or stats["channel_gap"] > 60.0
        or stats["stripe_score"] > 35.0
    )


def make_contact_sheet(files: list[Path], out: Path) -> None:
    if not files:
        return
    images = [Image.open(path).convert("RGB") for path in files]
    width, height = images[0].size
    label_height = 18
    cols = 2
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * (height + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (path, image) in enumerate(zip(files, images)):
        x = (idx % cols) * width
        y = (idx // cols) * (height + label_height)
        draw.text((x + 4, y + 3), path.name, fill=(0, 0, 0))
        sheet.paste(image, (x, y + label_height))
    sheet.save(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check saved Cozmo transition images for obvious quality problems.")
    parser.add_argument("session_dir", type=Path)
    args = parser.parse_args()

    image_dir = args.session_dir / "images"
    files = sorted(image_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"No PNG images found in {image_dir}")

    rows = [image_stats(path) for path in files]
    suspicious = [row for row in rows if is_suspicious(row)]

    report_path = args.session_dir / "image_quality.csv"
    with report_path.open("w", newline="") as f:
        fieldnames = [
            "path",
            "brightness",
            "saturation",
            "channel_gap",
            "stripe_score",
            "mean_r",
            "mean_g",
            "mean_b",
            "suspicious",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = row.copy()
            record["path"] = str(record["path"].relative_to(args.session_dir))
            record["suspicious"] = is_suspicious(row)
            writer.writerow(record)

    make_contact_sheet(files, args.session_dir / "contact_sheet.png")

    print(f"Checked {len(files)} images")
    print(f"Suspicious images: {len(suspicious)}")
    print(f"Wrote {report_path}")
    print(f"Wrote {args.session_dir / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
