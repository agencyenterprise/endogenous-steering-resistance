"""Worker-side SAE hooks for the vllm-lens backend (see vllm_engine.py).

These functions run inside vLLM worker processes, called by vllm-lens with (ctx, hidden_states) for one request's
token slice at one layer. hidden_states is the full residual stream after that decoder layer (vllm-lens sums the
fused (hidden, residual) pair), which is what vllm-interp's SAE saw. They are referenced by module path, so this
directory must be importable in the workers (vllm_engine.py puts it on PYTHONPATH before starting the engine).

Only the Goodfire SAE format (encoder_linear / decoder_linear, ReLU) is supported. SAE weights are cast to bf16,
as in vllm-interp.
"""
import torch

_CACHE = {}


def _sae(path, device):
    key = (path, str(device))
    if key not in _CACHE:
        d = torch.load(path, map_location="cpu", weights_only=True)
        _CACHE[key] = {
            "W_enc": d["encoder_linear.weight"].to(device=device, dtype=torch.bfloat16),  # (d_sae, d_model)
            "b_enc": d["encoder_linear.bias"].to(device=device, dtype=torch.bfloat16),
            "W_dec_cpu": d["decoder_linear.weight"],  # (d_model, d_sae), fp32, rows fetched on demand
            "dec_rows": {},
        }
    return _CACHE[key]


def _dec(s, features, device):
    rows = []
    for f in features:
        if f not in s["dec_rows"]:
            s["dec_rows"][f] = s["W_dec_cpu"][:, f].to(device=device, dtype=torch.float32)
        rows.append(s["dec_rows"][f])
    return torch.stack(rows)  # (k, d_model)


def _encode(s, h, features=None):
    W, b = s["W_enc"], s["b_enc"]
    if features is not None:
        W, b = W[features], b[features]
    return torch.relu(h.to(torch.bfloat16) @ W.T + b)


def steer(ctx, h, sae_path, adds, clamps):
    """vllm-interp's SAE intervention at the steering layer. With f = encode(h):
    add (feature, v): f_k += v; clamp (feature, v): f_k = v (computed from the unsteered h). The layer output is
    decode(f') + (h - decode(f)) = h + sum_k (f'_k - f_k) * W_dec[:, k]. Runs on every TP rank (deterministic)."""
    s = _sae(sae_path, h.device)
    delta = torch.zeros(h.shape[0], 0, device=h.device)
    feats = []
    if clamps:
        cf = [c[0] for c in clamps]
        cur = _encode(s, h, cf).float()
        target = torch.tensor([c[1] for c in clamps], device=h.device, dtype=torch.float32)
        delta = torch.cat([delta, target - cur], dim=1)
        feats += cf
    if adds:
        delta = torch.cat([delta, torch.tensor([[a[1] for a in adds]], device=h.device).expand(h.shape[0], -1)], dim=1)
        feats += [a[0] for a in adds]
    if not feats:
        return None
    return (h.float() + delta @ _dec(s, feats, h.device)).to(h.dtype)


def readout(ctx, h, sae_path, features=None, reduce=None):
    """SAE feature activations at this layer (all latents, or the given ones). reduce=None keeps per-position
    activations (concatenated over forward passes); reduce='max' keeps the max over positions. Rank 0 only."""
    from vllm.distributed import get_tensor_model_parallel_rank
    if get_tensor_model_parallel_rank() != 0:
        return None
    s = _sae(sae_path, h.device)
    acts = _encode(s, h, features).float()
    if reduce == "max":
        m = acts.max(dim=0).values.cpu()
        ctx.saved["max"] = m if "max" not in ctx.saved else torch.maximum(ctx.saved["max"], m)
    else:
        ctx.saved["acts"] = acts.cpu() if "acts" not in ctx.saved else torch.cat([ctx.saved["acts"], acts.cpu()])
    return None


def fast_request_lookup(worker=None):
    """Worker-side patch for vllm-lens's per-request config lookup (call via collective_rpc).

    vllm-lens hooks every decoder layer (pre and post) and, in each call, matches every scheduled request against
    every stored steering/hook entry by string prefix: O(requests x entries) per layer per step. With ~1,500
    concurrent steered requests that kept EngineCore at 100% CPU and the GPU ~8% busy. Async-path internal ids are
    "<external id>-<suffix>", and the harness's external ids are uuid4 strings, so one dict lookup on the id minus
    its last "-" segment finds the same entry. The offline-path sentinel (_steering_id/_hook_id) is kept.
    """
    import vllm_lens._worker_ext as W

    def find_steering(extension, internal_req_id, extra_args):
        data = extension._steering_data
        out = list(data.get(internal_req_id.rsplit("-", 1)[0], ()))
        sid = extra_args.get("_steering_id") if extra_args else None
        if sid and sid in data:
            out.extend(data[sid])
        return out

    def find_hooks_no_persistent(extension, internal_req_id, extra_args):
        data = extension._hook_data
        out = list(data.get(internal_req_id.rsplit("-", 1)[0], ()))
        hid = extra_args.get("_hook_id") if extra_args else None
        if hid and hid in data:
            out.extend(data[hid])
        return out

    W._find_steering_configs = find_steering
    W._find_hook_configs_no_persistent = find_hooks_no_persistent
    return "patched"
