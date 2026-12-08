# expert_hessians before (main) vs after (in-place blend), CPU fp32: bit-equality and max relative difference
import sys, torch
sys.path.insert(0, '.')
from fitq.convert.capture import expert_hessians as new, shrink_alpha
def old(eres, pos, down, eps, N, device, mode="blend"):
    R = (eres["Rd"] if down else eres["R"])[pos].to(device)
    A = eres["Ad"][pos].to(device) if down else eres["Hall"].to(device).expand(len(pos), -1, -1)
    gbar = eres["gbar"][pos].to(device).view(-1, 1, 1)
    Rg = torch.where(gbar > 0, R / gbar.clamp_min(1e-30), torch.zeros_like(R))
    alpha = (shrink_alpha(eres["n"][pos], N).to(device).view(-1, 1, 1) if mode == "blend"
             else torch.full((len(pos), 1, 1), 1.0 if mode == "routed" else 0.0, device=device))
    return alpha * Rg + (1 - alpha + eps) * A, R
g = torch.Generator().manual_seed(0)
C, D, I = 16, 256, 128
def psd(*s):
    x = torch.randn(*s, generator=g); return x @ x.transpose(-1, -2) / s[-1]
eres = {"Hall": psd(D, D), "R": psd(C, D, D), "Rd": psd(C, I, I), "Ad": psd(C, I, I),
        "gbar": torch.rand(C, generator=g) * (torch.arange(C) % 5 != 0), "n": torch.randint(0, 40000, (C,), generator=g)}
eres["gbar"][3] = float("nan")   # NaN gbar: torch.where gives 0 there; the in-place form must too
for mode in ("blend", "routed", "all"):
    for down in (False, True):
        a, _ = old(eres, list(range(C)), down, 1e-2, 16384, "cpu", mode)
        b, _ = new(eres, list(range(C)), down, 1e-2, 16384, "cpu", mode)
        rel = ((a - b).abs() / a.abs().clamp_min(1e-30)).max().item()
        print(f"mode={mode:6s} down={down!s:5s} bit-equal={torch.equal(a, b)} elements-differing={(a != b).sum().item()}/{a.numel()} max-rel-diff={rel:.3e}")
