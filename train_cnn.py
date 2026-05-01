import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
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


class ActionConditionedCNN(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()
        self.action_dim = action_dim
        in_channels = 1 + action_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = image.shape
        action_planes = action.view(batch, self.action_dim, 1, 1).expand(batch, self.action_dim, height, width)
        return self.net(torch.cat([image, action_planes], dim=1))


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("L")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().squeeze(0).numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L").convert("RGB")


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


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses = []
    for before, action, after in loader:
        before = before.to(device)
        action = action.to(device)
        after = after.to(device)

        optimizer.zero_grad()
        pred = model(before, action)
        loss = loss_fn(pred, after)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    losses = []
    for before, action, after in loader:
        before = before.to(device)
        action = action.to(device)
        after = after.to(device)
        pred = model(before, action)
        losses.append(float(loss_fn(pred, after).detach().cpu()))
    return float(np.mean(losses))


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
        pred = model(before.unsqueeze(0).to(device), action.unsqueeze(0).to(device))[0]

        panels = [
            ("before", tensor_to_image(before)),
            ("cnn pred", tensor_to_image(pred)),
            ("actual", tensor_to_image(after)),
            ("abs error", error_image(pred.cpu(), after)),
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


def error_image(pred: torch.Tensor, actual: torch.Tensor) -> Image.Image:
    error = torch.abs(pred.detach().cpu() - actual.detach().cpu())
    return tensor_to_image(torch.clamp(error * 4.0, 0.0, 1.0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an action-conditioned CNN for Cozmo image prediction.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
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
    model = ActionConditionedCNN(action_dim=action_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        train_mse = train_epoch(model, train_loader, optimizer, loss_fn, device)
        test_mse = evaluate(model, test_loader, loss_fn, device)
        record = {"epoch": epoch, "train_mse": train_mse, "test_mse": test_mse}
        history.append(record)
        print(f"epoch {epoch:03d}: train_mse={train_mse:.6f} test_mse={test_mse:.6f}")

    out_dir = args.session_dir / "cnn_model"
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
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_mse", "test_mse"])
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
