# records of round_experts (plain8, CPU) -> sha256 over every record's bytes, for before/after comparison
import hashlib, sys, torch
sys.path.insert(0, '.')
from tests.test_expert_offload import _SyntheticExperts, _make_routing
from fitq.convert.arch import grouped_experts_forward
from fitq.convert.capture import ExpertRecorder
from fitq.convert.layer import LayerCtx, round_experts
from fitq.format.hadamard import Rotations
import fitq.convert.layer as L
h = hashlib.sha256()
for together in (True, False):
    L.ROUND_KINDS_TOGETHER = together
    E, D, I, T, K = 48, 64, 64, 96, 4
    ex = _SyntheticExperts(E, D, I, dtype=torch.float32, device=torch.device('cpu'), seed=11)
    ex.forward = grouped_experts_forward.__get__(ex)
    rec = ExpertRecorder(ex); g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for _ in range(3):
            x = torch.randn(T, D, generator=g) * 0.4
            idx, w = _make_routing(T, E, K, device=torch.device('cpu'), dtype=torch.float32, seed=int(torch.randint(0, 9999, (1,), generator=g)))
            ex(x, idx, w)
    rec.remove()
    ctx = LayerCtx(choice="plain8", rots=Rotations(0, "cpu"), device="cpu", expert_chunk=16)
    recs, stats, _ = round_experts(ex, 0, "model.layers.0.", "L0", "", rec.calls, None, ctx, lambda _m: None, tap_chunk=16)
    for r in recs:
        for k, v in sorted(vars(r).items()):
            if isinstance(v, torch.Tensor):
                h.update(k.encode()); h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
    for k in sorted(stats):
        h.update(repr(sorted((a, b) for a, b in stats[k].items() if a != 'sec')).encode())
    print(f"together={together}: {len(recs)} records")
print("sha256", h.hexdigest())
