"""CPU check: the compact vllm-lens hook == vllm-interp's forward_sae formulation.

vllm-interp: f = enc(h); f[:, clamped] = v; f += add; h' = dec(f) + (h - dec(f_orig))
Run: python -m pytest tests/test_hook_math.py   (uses the cached 8B Goodfire SAE)
"""
import torch

from llama_models_and_saes import llama_models_and_saes
from sae_steering import build_intervention_plan, load_sae_from_config, make_intervention_hook_fn


class _Ctx:
    saved: dict = {}


def _reference(h, sae, interventions):
    f = torch.relu(h @ sae.W_enc.T + sae.b_enc)
    recon = f @ sae.W_dec  # decoder bias cancels in dec(f') - dec(f)
    f2 = f.clone()
    add = torch.zeros_like(f)
    for s in interventions:
        if s.get("mode") == "clamp":
            f2[:, s["feature_id"]] = s["value"]
        else:
            add[:, s["feature_id"]] += s["value"]
    f2 += add
    return f2 @ sae.W_dec + (h - recon)


def test_hook_matches_vllm_interp_formula():
    torch.manual_seed(0)
    sae = load_sae_from_config(llama_models_and_saes["meta-llama/Meta-Llama-3.1-8B-Instruct"])
    # realistic-ish inputs: random directions plus decoder rows so some latents fire
    h = torch.randn(7, sae.d_model) * 0.5 + 3.0 * sae.W_dec[[10, 20, 30, 40, 50, 60, 70]]
    active = torch.relu(h @ sae.W_enc.T + sae.b_enc)
    top = active.sum(0).topk(5).indices.tolist()
    interventions = [
        {"feature_id": 1234, "value": 8.0},                          # add
        {"feature_id": 1234, "value": 2.0},                          # adds accumulate
        {"feature_id": top[0], "value": 0.0, "mode": "clamp"},       # zero-ablate
        {"feature_id": top[1], "value": 0.0, "mode": "clamp"},
        {"feature_id": top[2], "value": 5.0, "mode": "clamp"},       # clamp to value
        {"feature_id": top[2], "value": 1.5},                        # clamp + add same latent
    ]
    plan = build_intervention_plan(interventions, sae)
    fn = make_intervention_hook_fn(plan)
    got = fn(_Ctx(), h.clone())
    want = _reference(h, sae, interventions)
    assert (active[:, top[:3]] > 0).any(), "test should exercise active latents"
    err = (got - want).abs().max().item()
    assert err < 1e-3 * want.abs().max().item(), err
    # zero-ablated latents really are gone after re-encoding
    f_after = torch.relu(got @ sae.W_enc.T + sae.b_enc)
    print("max abs err", err, "| ablated latent post-act (should be ~small):",
          f_after[:, top[:2]].abs().max().item())


def test_vector_mode_matches_feature_steering(tmp_path):
    """{"vector_id": i} with V[i] = W_dec[k] must equal {"feature_id": k} steering."""
    from sae_steering import load_steering_vectors

    sae = load_sae_from_config(llama_models_and_saes["meta-llama/Meta-Llama-3.1-8B-Instruct"])
    ks = [100, 2000, 30000]
    for fmt in ("tensor", "dict"):
        path = tmp_path / f"vecs_{fmt}.pt"
        V = sae.W_dec[ks].clone()
        torch.save(V if fmt == "tensor" else {"vectors": V}, path)
        vecs = load_steering_vectors(str(path))
        h = torch.randn(5, sae.d_model)
        by_vec = make_intervention_hook_fn(build_intervention_plan(
            [{"vector_id": 1, "value": 7.0}, {"vector_id": 2, "value": -3.0}], None, vecs))
        by_feat = make_intervention_hook_fn(build_intervention_plan(
            [{"feature_id": ks[1], "value": 7.0}, {"feature_id": ks[2], "value": -3.0}], sae))
        assert torch.allclose(by_vec(_Ctx(), h.clone()), by_feat(_Ctx(), h.clone()), atol=1e-5)
