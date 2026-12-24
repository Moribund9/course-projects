from __future__ import annotations

import argparse
import time

import torch
from torch import nn

from .data_utils import get_mnist, make_loader
from .utils import count_parameters, get_device, prepare_output_dirs, save_grid, save_history, set_seed, sync_device


class MLPGenerator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__(); self.net = nn.Sequential(
            nn.Linear(z_dim, 256), nn.BatchNorm1d(256), nn.ReLU(True),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(True),
            nn.Linear(512, 784), nn.Tanh())
    def forward(self, z): return self.net(z)


class MLPDiscriminator(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(
            nn.Linear(784, 512), nn.LeakyReLU(0.2, True), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2, True), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(self, x): return self.net(x)


class Generator(nn.Module):
    """DCGAN-style generator for 28x28 grayscale images."""
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 128, 7, 1, 0, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(z.size(0), z.size(1), 1, 1))


class Discriminator(nn.Module):
    """DCGAN-style discriminator returning logits."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x): return self.net(x)


def train(args):
    set_seed(args.seed); device = get_device(args.device); dirs = prepare_output_dirs()
    dataset = get_mnist(args.data_root, binarized=False, max_samples=args.max_samples, seed=args.seed)
    loader = make_loader(dataset, args.batch_size, shuffle=True)
    if args.architecture == "mlp":
        G, D = MLPGenerator(args.z_dim).to(device), MLPDiscriminator().to(device)
    else:
        G, D = Generator(args.z_dim).to(device), Discriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    criterion = nn.BCEWithLogitsLoss(); fixed_z = torch.randn(args.n_samples, args.z_dim, device=device)
    history = {"g_loss": [], "d_loss": [], "d_real": [], "d_fake": [], "epoch_seconds": []}; start = time.perf_counter()
    sample_dir = dirs["samples"] / "gan"; sample_dir.mkdir(parents=True, exist_ok=True)
    # Avoid mixing progress images from a previous architecture/run in the report montage.
    for old_sample in sample_dir.glob("epoch_*.png"):
        old_sample.unlink()
    for epoch in range(1, args.epochs + 1):
        G.train(); D.train(); g_sum = d_sum = real_sum = fake_sum = 0.0; epoch_start = time.perf_counter()
        for real, _ in loader:
            real = (real * 2.0 - 1.0).to(device)
            if args.architecture == "mlp":
                real = real.flatten(1)
            b = real.size(0); ones = torch.ones(b, 1, device=device); zeros = torch.zeros(b, 1, device=device)
            z = torch.randn(b, args.z_dim, device=device); fake = G(z).detach()
            d_loss = criterion(D(real), ones) + criterion(D(fake), zeros)
            opt_d.zero_grad(); d_loss.backward(); opt_d.step()
            z = torch.randn(b, args.z_dim, device=device); fake = G(z)
            g_loss = criterion(D(fake), ones)
            opt_g.zero_grad(); g_loss.backward(); opt_g.step()
            d_sum += d_loss.item() * b; g_sum += g_loss.item() * b
            real_sum += torch.sigmoid(D(real)).mean().item(); fake_sum += torch.sigmoid(D(fake.detach())).mean().item()
        n = len(dataset); history["g_loss"].append(g_sum/n); history["d_loss"].append(d_sum/n)
        history["d_real"].append(real_sum/len(loader)); history["d_fake"].append(fake_sum/len(loader)); history["epoch_seconds"].append(time.perf_counter()-epoch_start)
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            G.eval()
            with torch.no_grad(): sample = (G(fixed_z) + 1.0).div(2.0).view(-1,1,28,28)
            save_grid(sample, sample_dir / f"epoch_{epoch:04d}.png", nrow=5)
            print(f"[GAN] epoch {epoch:03d}/{args.epochs} g={g_sum/n:.5f} d={d_sum/n:.5f} D(real)={history['d_real'][-1]:.3f} D(fake)={history['d_fake'][-1]:.3f}")
    sync_device(device); train_seconds = time.perf_counter()-start
    G.eval(); infer_start=time.perf_counter()
    with torch.no_grad(): final = (G(torch.randn(args.n_samples,args.z_dim,device=device)) + 1.0).div(2.0).view(-1,1,28,28)
    sync_device(device); infer_seconds=time.perf_counter()-infer_start
    save_grid(final, sample_dir / "final_grid.png", nrow=5); torch.save(G.state_dict(), dirs["checkpoints"] / "gan_generator.pt"); torch.save(D.state_dict(), dirs["checkpoints"] / "gan_discriminator.pt")
    history.update({"model": "DCGAN" if args.architecture == "dcgan" else "MLP-GAN", "architecture": args.architecture,
                    "device":str(device), "dataset_size":len(dataset), "parameters_generator":count_parameters(G),
                    "parameters_discriminator":count_parameters(D), "train_seconds":train_seconds,
                    "inference_seconds":infer_seconds, "epochs": args.epochs, "batch_size": args.batch_size,
                    "learning_rate": args.lr, "z_dim": args.z_dim, "beta1": args.beta1, "seed": args.seed})
    save_history(history, dirs["histories"] / "gan.json")
    print(f"[GAN] device={device} train={train_seconds:.2f}s inference={infer_seconds:.2f}s")


def main():
    p=argparse.ArgumentParser(description="Train a GAN on original (non-binarized) MNIST.")
    p.add_argument("--data-root", default="./data"); p.add_argument("--max-samples", type=int, default=20000); p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--architecture", choices=["dcgan", "mlp"], default="dcgan")
    p.add_argument("--batch-size", type=int, default=128); p.add_argument("--z-dim", type=int, default=100); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--n-samples", type=int, default=20); p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto"); p.add_argument("--seed", type=int, default=5494); p.add_argument("--log-every", type=int, default=1)
    train(p.parse_args())


if __name__ == "__main__": main()

