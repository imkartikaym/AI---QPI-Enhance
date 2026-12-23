"""Small residual CNN trained on synthetic data (phase + gradient + physics loss)."""
import argparse, json
import numpy as np, torch
from torch import nn
from src.pipeline import CFG, ROOT, synth, run

MODEL = ROOT / "models/dncnn.pt"

class Net(nn.Module):
    def __init__(self, c=16):
        super().__init__()
        layers = [nn.Conv2d(1, c, 3, padding=1), nn.ReLU()]
        for d in (2, 4, 2): layers += [nn.Conv2d(c, c, 3, padding=d, dilation=d), nn.ReLU()]
        self.body = nn.Sequential(*layers, nn.Conv2d(c, 1, 3, padding=1))
    def forward(self, x): return x - self.body(x)

def forward_model(phi, z, cfg=CFG):
    f = torch.fft.fftfreq(phi.shape[-1], cfg["pixel_m"]); f2 = f[None]**2 + f[:, None]**2
    u = torch.fft.fft2(torch.exp(1j*phi))
    return torch.cat([torch.fft.ifft2(u*torch.exp(-1j*np.pi*cfg["wavelength_m"]*d*f2)).abs()**2 for d in z], 1)

def loss_fn(pred, target, measured, z):
    e = pred - target
    grad = e.diff(dim=-1).abs().mean() + e.diff(dim=-2).abs().mean()
    return e.abs().mean() + grad + 0.5*(forward_model(pred, z) - measured).abs().mean()

def dataset(seeds):
    xs, ys, ms = [], [], []
    for s in seeds:
        noise = np.random.default_rng(s).uniform(.001, .004)
        stack, z, phi = synth(s, noise=noise)
        x = run(stack, z)["maps"]["TIE"]
        for a, v in ((xs, x), (ys, phi - phi.mean()), (ms, stack)):
            a.append(torch.tensor(v, dtype=torch.float32))
    return torch.stack(xs)[:, None], torch.stack(ys)[:, None], torch.stack(ms), z

def apply(path, phi):
    net = Net(); net.load_state_dict(torch.load(path, weights_only=True)); net.eval()
    with torch.no_grad():
        return net(torch.tensor(phi, dtype=torch.float32)[None, None])[0, 0].numpy().astype(float)

def train(epochs=25, n=64):
    torch.manual_seed(CFG["seed"]); net = Net()
    x, y, m, z = dataset(range(n)); vx, vy, vm, _ = dataset(range(1000, 1016))
    opt = torch.optim.Adam(net.parameters(), 2e-3); best, hist = 1e9, []
    MODEL.parent.mkdir(exist_ok=True)
    for ep in range(epochs):
        for i in torch.randperm(n).split(8):
            opt.zero_grad(); loss_fn(net(x[i]), y[i], m[i], z).backward(); opt.step()
        with torch.no_grad(): v = loss_fn(net(vx), vy, vm, z).item()
        hist.append(v)
        if v < best: best = v; torch.save(net.state_dict(), MODEL)
    (MODEL.parent / "training_log.json").write_text(json.dumps({"epochs": epochs, "train_scenes": n, "val_loss": hist}))

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--epochs", type=int, default=25)
    train(a.parse_args().epochs)
