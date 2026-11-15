"""
CPU sanity tests for the novelty code. Run from the repo root:
    python tests/test_sogclr_fn.py
Needs only torch + numpy (no GPU, no data).
"""
import math
import os
import sys
import types

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bimodal_exps'))

# The original SogCLR_Loss hard-codes .cuda(); make that a no-op so we can compare on CPU.
torch.Tensor.cuda = lambda self, *a, **k: self

from models.losses import SogCLR_Loss, SogCLR_FN_Loss  # noqa: E402

N, B, D = 1000, 16, 32
torch.manual_seed(0)


def rand_batch(seed):
    g = torch.Generator().manual_seed(seed)
    img = F.normalize(torch.randn(B, D, generator=g), dim=-1)
    txt = F.normalize(img + 0.8 * torch.randn(B, D, generator=g), dim=-1)  # paired but noisy
    ids = torch.randperm(N, generator=g)[:B]
    return img, txt, ids


def run(loss_fn, steps=4):
    """A few steps across epochs 0..steps-1 so the moving average s is exercised. Returns losses and grads."""
    out = []
    for step in range(steps):
        img, txt, ids = rand_batch(step % 2)          # revisit the same ids so s gets reused
        img = img.clone().requires_grad_()
        txt = txt.clone().requires_grad_()
        loss, _, _ = loss_fn(img, txt, ids, ids, epoch=step)
        loss.backward()
        out.append((loss.item(), img.grad.clone(), txt.grad.clone()))
    return out


def close(a, b, tol=1e-5):
    return all(abs(x[0] - y[0]) < tol and torch.allclose(x[1], y[1], atol=tol) and torch.allclose(x[2], y[2], atol=tol)
               for x, y in zip(a, b))


def test_reduces_to_sogclr_when_off():
    ref = run(SogCLR_Loss(N=N, gamma=0.8, temperature=0.05, world_size=1, bsz=B))
    new = run(SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.05, bsz=B, fn_threshold=2.0, device='cpu'))
    assert close(ref, new), "threshold > 1 should give exactly SogCLR"
    print("PASS  fn_threshold > 1 matches SogCLR (losses and gradients)")


def test_reduces_to_sogclr_when_alpha_one():
    ref = run(SogCLR_Loss(N=N, gamma=0.8, temperature=0.05, world_size=1, bsz=B))
    new = run(SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.05, bsz=B, fn_threshold=-1.0, fn_alpha=1.0,
                             fn_start_epoch=0, device='cpu'))
    assert close(ref, new), "alpha = 1 flags everything but keeps full weight, should equal SogCLR"
    print("PASS  fn_alpha = 1 matches SogCLR")


def test_flags_duplicate_captions():
    loss_fn = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.05, bsz=B, fn_threshold=0.95, fn_alpha=0.0,
                             fn_start_epoch=0, device='cpu')
    img, txt, ids = rand_batch(0)
    # make samples 0 and 1 near-duplicates in both modalities (a classic false negative)
    img = img.clone(); txt = txt.clone()
    img[1] = F.normalize(img[0] + 0.01 * torch.randn(D), dim=-1)
    txt[1] = F.normalize(txt[0] + 0.01 * torch.randn(D), dim=-1)
    img.requires_grad_(); txt.requires_grad_()
    loss, _, _ = loss_fn(img, txt, ids, ids, epoch=0)
    loss.backward()
    expected = 4 / (2 * B * (B - 1))   # pairs (0,1) and (1,0), in both directions
    assert torch.isfinite(loss) and torch.isfinite(img.grad).all() and torch.isfinite(txt.grad).all()
    assert loss_fn.last_fn_frac >= expected - 1e-9, loss_fn.last_fn_frac
    print(f"PASS  duplicate pair flagged (fn_frac = {loss_fn.last_fn_frac:.4f}), loss/grad finite")


def test_dropping_equals_removing():
    """alpha = 0 on a flagged negative should equal SogCLR computed as if that negative were absent.
    Check on the batch estimate g for image anchor 0 (epoch 0, so s = g)."""
    img, txt, ids = rand_batch(0)
    txt = txt.clone()
    txt[1] = F.normalize(txt[0] + 0.01 * torch.randn(D), dim=-1)   # t_1 is a near-copy of t_0
    tau = 0.05
    loss_fn = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=tau, bsz=B, fn_threshold=0.95, fn_alpha=0.0,
                             fn_start_epoch=0, device='cpu')
    loss_fn(img, txt, ids, ids, epoch=0)
    # manual: image anchor 0, negatives = all j except 0 and 1 (and any other flagged ones)
    sim = img @ txt.t()
    tt = txt @ txt.t()
    keep = [j for j in range(B) if j != 0 and tt[0, j] < 0.95]
    assert 1 not in keep
    d = (sim[0, keep] - sim[0, 0]) / tau
    b = loss_fn.b_I[ids[0]]
    g_manual = torch.exp(d - b).mean()
    assert torch.allclose(loss_fn.s_I[ids[0]], g_manual, atol=1e-6), (loss_fn.s_I[ids[0]], g_manual)
    print("PASS  dropping a flagged negative == averaging over the remaining negatives only")


def test_topk_cap_prevents_collapse():
    """If every pair looks similar (collapsed embeddings), the cap keeps most negatives alive."""
    k = 2
    loss_fn = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.05, bsz=B, fn_threshold=-1.0, fn_alpha=0.0,
                             fn_start_epoch=0, fn_topk=k, device='cpu')
    img, txt, ids = rand_batch(0)
    img.requires_grad_(); txt.requires_grad_()
    loss, _, _ = loss_fn(img, txt, ids, ids, epoch=0)
    loss.backward()
    assert abs(loss_fn.last_fn_frac - k / (B - 1)) < 1e-9, loss_fn.last_fn_frac
    assert loss.abs().item() > 0 and img.grad.abs().sum() > 0
    print(f"PASS  top-{k} cap: worst case flags {loss_fn.last_fn_frac:.3f} of negatives, gradients still flow")


def test_amp_half_inputs():
    loss_fn = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.01, bsz=B, fn_threshold=0.9, fn_start_epoch=0, device='cpu')
    img, txt, ids = rand_batch(0)
    loss, _, _ = loss_fn(img.half(), txt.half(), ids, ids, epoch=0)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    print("PASS  fp16 inputs (AMP) give a finite float32 loss at tau = 0.01")


def test_temperature_schedule():
    import ast
    args = types.SimpleNamespace(temp_sched='cosine', temp_min=0.01, temp_max=0.05, temp_period=10.0, temp=0.01)
    # pull the real scheduled_temperature out of clip.py without importing timm/transformers
    path = os.path.join(os.path.dirname(__file__), '..', 'bimodal_exps', 'clip.py')
    tree = ast.parse(open(path, encoding='utf-8').read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'scheduled_temperature')
    ns = {'math': math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, 'exec'), ns)
    f = lambda p: ns['scheduled_temperature'](args, p)
    assert ns['scheduled_temperature'](types.SimpleNamespace(temp_sched='none', temp=0.01), 3.0) == 0.01
    assert abs(f(0) - 0.05) < 1e-12 and abs(f(5) - 0.01) < 1e-12 and abs(f(10) - 0.05) < 1e-12
    print(f"PASS  cosine tau schedule: epoch 0 -> {f(0):.3f}, 2.5 -> {f(2.5):.3f}, 5 -> {f(5):.3f}, 10 -> {f(10):.3f}")


def _feats(N=512, D=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = F.normalize(torch.randn(N, D, generator=g), dim=-1)
    T = F.normalize(X + 0.8 * torch.randn(N, D, generator=g), dim=-1)
    return X, T


def test_tau_consistent_equals_sogclr_at_constant_tau():
    N, B = 512, 64
    X, T = _feats(N)
    ref = SogCLR_Loss(N=N, gamma=0.8, temperature=0.01, world_size=1, bsz=B)
    tc = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.01, bsz=B, fn_threshold=2.0, device='cpu', tau_consistent=True)
    ref.eps = tc.eps = 1e-30   # SogCLR's eps=1e-8 floors tiny s values; remove it to compare the math exactly
    worst = 0.0
    torch.manual_seed(1)
    for ep in range(3):
        perm = torch.randperm(N)
        for k in range(N // B):
            ids = perm[k * B:(k + 1) * B]
            xa = X[ids].clone().requires_grad_(); xb = X[ids].clone().requires_grad_()
            la = ref(xa, T[ids], ids, ids, ep)[0]; ga = torch.autograd.grad(la, xa)[0]
            lb = tc(xb, T[ids], ids, ids, ep)[0]; gb = torch.autograd.grad(lb, xb)[0]
            worst = max(worst, (la - lb).abs().item(), (ga - gb).abs().max().item())
    assert worst < 1e-5, worst
    print(f"PASS  tau-consistent SogCLR equals SogCLR when tau is constant (max diff {worst:.1e})")


def test_tau_consistent_keeps_weight_scale_after_tau_jump():
    N, B = 512, 64
    X, T = _feats(N)
    res = {}
    for tc in (False, True):
        loss_fn = SogCLR_FN_Loss(N=N, gamma=0.8, temperature=0.01, bsz=B, fn_threshold=2.0, device='cpu', tau_consistent=tc)
        torch.manual_seed(2)
        for ep in range(5):
            loss_fn.temperature = 0.01 if ep < 3 else 0.05
            perm, w = torch.randperm(N), []
            for k in range(N // B):
                ids = perm[k * B:(k + 1) * B]
                loss_fn(X[ids], T[ids], ids, ids, ep)
                w.append(loss_fn.last_wmean)
        res[tc] = sum(w) / len(w)
    assert res[True] > 3 * res[False], res
    print(f"PASS  after tau 0.01 -> 0.05, mean negative weight: stale SogCLR {res[False]:.2f}, tau-consistent {res[True]:.2f}")


if __name__ == '__main__':
    test_reduces_to_sogclr_when_off()
    test_reduces_to_sogclr_when_alpha_one()
    test_flags_duplicate_captions()
    test_dropping_equals_removing()
    test_topk_cap_prevents_collapse()
    test_amp_half_inputs()
    test_temperature_schedule()
    test_tau_consistent_equals_sogclr_at_constant_tau()
    test_tau_consistent_keeps_weight_scale_after_tau_jump()
    print("All tests passed.")
