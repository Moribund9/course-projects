from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .data_utils import get_mnist, make_loader
from .utils import count_parameters, get_device, prepare_output_dirs, save_grid, save_history, set_seed, sync_device


class MaskedLinear(nn.Linear):
    def set_mask(self, mask):
        self.register_buffer("mask", mask.float())

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """A neural autoregressive model: every output pixel depends only on earlier pixels."""

    def __init__(self, n_pixels=784, hidden=256, seed=5494):
        super().__init__(); self.n_pixels = n_pixels
        g = torch.Generator().manual_seed(seed)
        hidden_degrees = torch.randint(0, n_pixels - 1, (hidden,), generator=g)
        in_degrees = torch.arange(n_pixels)
        out_degrees = torch.arange(n_pixels)
        self.fc1 = MaskedLinear(n_pixels, hidden)
        self.fc2 = MaskedLinear(hidden, hidden)
        self.fc3 = MaskedLinear(hidden, n_pixels)
        self.fc1.set_mask((hidden_degrees[:, None] >= in_degrees[None, :]).float())
        self.fc2.set_mask((hidden_degrees[:, None] >= hidden_degrees[None, :]).float())
        self.fc3.set_mask((out_degrees[:, None] > hidden_degrees[None, :]).float())

    def forward(self, x):
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(x)))))

    @torch.no_grad()
    def sample(self, n, device, temperature=1.0):
        x = torch.zeros(n, self.n_pixels, device=device)
        for i in range(self.n_pixels):
            logits = self.forward(x)[:, i] / max(temperature, 1e-4)
            x[:, i] = torch.bernoulli(torch.sigmoid(logits))
        return x


def train(args):
    set_seed(args.seed); device = get_device(args.device); dirs = prepare_output_dirs()
    dataset = get_mnist(args.data_root, binarized=True, max_samples=args.max_samples, seed=args.seed)
    loader = make_loader(dataset, args.batch_size, shuffle=True)
    model = MADE(hidden=args.hidden, seed=args.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = {"train_bce": [], "epoch_seconds": []}; start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); total = 0.0; epoch_start = time.perf_counter()
        for images, _ in loader:
            x = images.flatten(1).to(device)
            loss = F.binary_cross_entropy_with_logits(model(x), x)
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total += loss.item() * x.size(0)
        avg = total / len(dataset); history["train_bce"].append(avg); history["epoch_seconds"].append(time.perf_counter()-epoch_start)
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"[MADE] epoch {epoch:03d}/{args.epochs} bce={avg:.5f}")
    sync_device(device); train_seconds = time.perf_counter() - start
    model.eval(); sample_start = time.perf_counter(); samples = model.sample(args.n_samples, device, args.temperature); sync_device(device)
    inference_seconds = time.perf_counter() - sample_start
    out = dirs["samples"] / "autoregressive"; out.mkdir(parents=True, exist_ok=True)
    save_grid(samples.view(-1, 1, 28, 28), out / "final_grid.png", nrow=5)
    torch.save(model.state_dict(), dirs["checkpoints"] / "autoregressive_made.pt")
    history.update({"model": "MADE", "device": str(device), "parameters": count_parameters(model), "train_seconds": train_seconds,
                    "inference_seconds": inference_seconds, "dataset_size": len(dataset), "epochs": args.epochs,
                    "batch_size": args.batch_size, "learning_rate": args.lr, "hidden": args.hidden,
                    "temperature": args.temperature, "seed": args.seed})
    save_history(history, dirs["histories"] / "autoregressive.json")
    print(f"[MADE] device={device} train={train_seconds:.2f}s inference={inference_seconds:.2f}s")


def main():
    p = argparse.ArgumentParser(description="Train a MADE neural autoregressive model on binarized MNIST.")
    p.add_argument("--data-root", default="./data"); p.add_argument("--max-samples", type=int, default=10000)
    p.add_argument("--epochs", type=int, default=50); p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=512); p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature; lower values reduce isolated pixel noise.")
    p.add_argument("--n-samples", type=int, default=20); p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=5494); p.add_argument("--log-every", type=int, default=1)
    train(p.parse_args())


if __name__ == "__main__":
    main()

