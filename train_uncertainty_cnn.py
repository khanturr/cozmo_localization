import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset


class CozmoTransitionDataset(Dataset):
    def __init__(self, session_dir: Path, rows: list[dict]) -> None:
        self.session_dir = session_dir
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        before = load_image(self.session_dir / row["before_image"])
        after = load_image(self.session_dir / row["after_image"])
        action = torch.tensor(json.loads(row["action_encoding"]), dtype=torch.float32)
        return before, action, after


class ActionConditionedUncertaintyCNN(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.action_dim = action_dim
        in_channels = 1 + action_dim
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.mean_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.log_var_head = nn.Conv2d(32, 1, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = image.shape
        action_planes = action.view(batch, self.action_dim, 1, 1).expand(batch, self.action_dim, height, width)
        features = self.shared(torch.cat([image, action_planes], dim=1))
        mean = torch.sigmoid(self.mean_head(features))
        log_var = torch.clamp(self.log_var_head(features), min=-7.0, max=2.0)
        return mean, log_var


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * (log_var + (target - mean) ** 2 / torch.exp(log_var)).mean()


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("L")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().squeeze(0).numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


def variance_to_image(log_var: torch.Tensor) -> Image.Image:
    variance = torch.exp(log_var.detach().cpu())
    arr = variance.squeeze(0).numpy()
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    scaled = (arr - lo) / max(hi - lo, 1e-6)
    scaled = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def error_image(pred: torch.Tensor, actual: torch.Tensor) -> Image.Image:
    error = torch.abs(pred.detach().cpu() - actual.detach().cpu())
    return tensor_to_image(torch.clamp(error * 4.0, 0.0, 1.0))


def read_rows(session_dir: Path) -> list[dict]:
    with (session_dir / "transitions.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def split_rows(rows: list[dict], test_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, int(round(len(shuffled) * test_fraction)))
    return shuffled[test_count:], shuffled[:test_count]


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device) -> dict:
    model.train()
    nlls = []
    mses = []
    variances = []
    for before, action, after in loader:
        before = before.to(device)
        action = action.to(device)
        after = after.to(device)

        optimizer.zero_grad()
        mean, log_var = model(before, action)
        nll = gaussian_nll(mean, log_var, after)
        nll.backward()
        optimizer.step()

        nlls.append(float(nll.detach().cpu()))
        mses.append(float(F.mse_loss(mean, after).detach().cpu()))
        variances.append(float(torch.exp(log_var).mean().detach().cpu()))

    return {
        "nll": float(np.mean(nlls)),
        "mse": float(np.mean(mses)),
        "mean_variance": float(np.mean(variances)),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    nlls = []
    mses = []
    variances = []
    calibration_gaps = []
    for before, action, after in loader:
        before = before.to(device)
        action = action.to(device)
        after = after.to(device)
        mean, log_var = model(before, action)
        variance = torch.exp(log_var)
        squared_error = (after - mean) ** 2

        nlls.append(float(gaussian_nll(mean, log_var, after).detach().cpu()))
        mses.append(float(F.mse_loss(mean, after).detach().cpu()))
        variances.append(float(variance.mean().detach().cpu()))
        calibration_gaps.append(float(torch.abs(variance.mean() - squared_error.mean()).detach().cpu()))

    return {
        "nll": float(np.mean(nlls)),
        "mse": float(np.mean(mses)),
        "mean_variance": float(np.mean(variances)),
        "calibration_gap": float(np.mean(calibration_gaps)),
    }


@torch.no_grad()
def save_prediction_montages(
    model: nn.Module,
    dataset: CozmoTransitionDataset,
    out_dir: Path,
    device: torch.device,
    max_examples: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    for index in range(min(max_examples, len(dataset))):
        before, action, after = dataset[index]
        mean, log_var = model(before.unsqueeze(0).to(device), action.unsqueeze(0).to(device))
        mean = mean[0].cpu()
        log_var = log_var[0].cpu()

        panels = [
            ("before", tensor_to_image(before)),
            ("mean pred", tensor_to_image(mean)),
            ("actual", tensor_to_image(after)),
            ("uncertainty", variance_to_image(log_var)),
            ("abs error", error_image(mean, after)),
        ]
        width, height = panels[0][1].size
        label_height = 18
        montage = Image.new("RGB", (width * len(panels), height + label_height), "white")
        draw = ImageDraw.Draw(montage)
        for panel_index, (label, image) in enumerate(panels):
            x = panel_index * width
            draw.text((x + 4, 3), label, fill=(0, 0, 0))
            montage.paste(image, (x, label_height))

        trial = dataset.rows[index]["trial"]
        action_name = dataset.rows[index]["action"]
        montage.save(out_dir / f"{int(trial):04d}_{action_name}.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an uncertainty-aware CNN for Cozmo image prediction.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--max-preview", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rows = read_rows(args.session_dir)
    if len(rows) < 2:
        raise SystemExit("Need at least 2 transitions to train/test.")

    train_rows, test_rows = split_rows(rows, test_fraction=args.test_fraction, seed=args.seed)
    action_dim = len(json.loads(rows[0]["action_encoding"]))
    train_dataset = CozmoTransitionDataset(args.session_dir, train_rows)
    test_dataset = CozmoTransitionDataset(args.session_dir, test_rows)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    device = choose_device()
    model = ActionConditionedUncertaintyCNN(action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        test_metrics = evaluate(model, test_loader, device)
        record = {
            "epoch": epoch,
            "train_nll": train_metrics["nll"],
            "train_mse": train_metrics["mse"],
            "train_mean_variance": train_metrics["mean_variance"],
            "test_nll": test_metrics["nll"],
            "test_mse": test_metrics["mse"],
            "test_mean_variance": test_metrics["mean_variance"],
            "test_calibration_gap": test_metrics["calibration_gap"],
        }
        history.append(record)
        print(
            f"epoch {epoch:03d}: "
            f"train_nll={record['train_nll']:.6f} "
            f"test_nll={record['test_nll']:.6f} "
            f"test_mse={record['test_mse']:.6f} "
            f"test_var={record['test_mean_variance']:.6f}"
        )

    out_dir = args.session_dir / "uncertainty_cnn_model"
    out_dir.mkdir(exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "action_dim": action_dim,
            "image_size": list(load_image(args.session_dir / rows[0]["before_image"]).shape[-2:]),
            "args": vars(args),
        },
        out_dir / "model.pt",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "train_count": len(train_dataset),
                "test_count": len(test_dataset),
                "device": str(device),
                "final": history[-1],
                "history": history,
            },
            indent=2,
        )
    )

    with (out_dir / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    save_prediction_montages(
        model,
        test_dataset,
        out_dir / "predictions",
        device=device,
        max_examples=args.max_preview,
    )

    print(f"Wrote model and metrics to {out_dir}")
    print(f"Wrote prediction montages to {out_dir / 'predictions'}")


if __name__ == "__main__":
    main()
