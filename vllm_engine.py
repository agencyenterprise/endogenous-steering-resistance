"""vLLM engine wrapper for feature steering experiments (vllm-lens backend).

Ported from the vllm-interp fork to stock vLLM + the vllm-lens plugin.
Steering, clamping and vector steering are applied by a per-request vllm-lens
``Hook`` at the output of decoder layer ``steering_layer`` (see sae_steering.py
for the exact math). SAE feature readouts capture the residual stream at
``feature_layer`` via vllm-lens's ``output_residual_stream`` and encode it
client-side.
"""

import os
import uuid
from typing import Dict, List, Optional

import torch
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.inputs import TokensPrompt
from vllm_lens import Hook

from gemma_models_and_saes import gemma_models_and_saes
from llama_models_and_saes import llama_models_and_saes
from sae_steering import (
    SAEEncoder,
    build_intervention_plan,
    load_sae_from_config,
    load_steering_vectors,
    make_intervention_hook_fn,
)


# Model-specific repetition penalties based on observed degradation rates
# Higher penalties for models with more repetition issues under steering
# Llama 70B: 39% baseline degradation -> needs aggressive penalty
# Llama 8B: 24% -> moderate penalty
# Gemma models: 6-18% -> lighter penalties
MODEL_REPETITION_PENALTIES = {
    "70b": 1.2,    # Llama 70B - high degradation, tested
    "8b": 1.15,   # Llama 8B - moderate degradation
    "27b": 1.1,   # Gemma 27B - lower degradation
    "9b": 1.1,    # Gemma 9B - lower degradation
    "2b": 1.1,    # Gemma 2B - bumped from 1.05 to reduce degradation
}
DEFAULT_REPETITION_PENALTY = 1.1

# Llama: the vllm-interp-era engine appended an extra
# "<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>" after the
# chat template's own generation prompt. All published results were produced
# with this quirk, so it is kept by default for reproducibility.
LLAMA_EXTRA_ASSISTANT_HEADER = [128000, 128006, 78191, 128007]
_LEGACY_LLAMA_HEADER = os.environ.get("ESR_LEGACY_LLAMA_HEADER", "1") != "0"

GEMMA2_CHAT_TEMPLATE = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"


def get_repetition_penalty(model_path: str) -> float:
    """Get the appropriate repetition penalty for a model based on its size."""
    model_lower = model_path.lower()
    for size_key, penalty in MODEL_REPETITION_PENALTIES.items():
        if size_key in model_lower:
            return penalty
    return DEFAULT_REPETITION_PENALTY


class VLLMSteeringEngine:
    """Wrapper for vLLM AsyncLLM with SAE / vector steering via vllm-lens."""

    def __init__(
        self,
        model_str: str,
        gpu_memory_utilization: float = 0.90,
        base_model_for_sae: Optional[str] = None,
        repetition_penalty: Optional[float] = None,
        steering_vectors_path: Optional[str] = None,
        steering_layer: Optional[int] = None,
        tensor_parallel_size: Optional[int] = None,
    ):
        """
        Initialize the vLLM engine with SAE or vector steering support.

        Args:
            model_str: Model identifier (e.g., "meta-llama/Meta-Llama-3.3-70B-Instruct")
                      or path to local model
            gpu_memory_utilization: GPU memory utilization ratio
            base_model_for_sae: If model_str is a local path, specify which HuggingFace model's
                               SAE configuration to use
            repetition_penalty: Override the default repetition penalty for this model.
                               If None, uses the model-specific default from get_repetition_penalty().
            steering_vectors_path: Path to a .pt file with pre-computed steering vectors.
                                  When set, SAE is not loaded; steering uses vector_id interventions.
            steering_layer: Layer index for vector steering. Required when steering_vectors_path is set
                           and model_str is not in predefined configs.
            tensor_parallel_size: Defaults to all visible GPUs (as before).
        """
        self.model_str = model_str
        self._repetition_penalty_override = repetition_penalty
        self._steering_vectors_path = steering_vectors_path
        self._tensor_parallel_size = tensor_parallel_size

        all_models = {**llama_models_and_saes, **gemma_models_and_saes}

        if steering_vectors_path is not None:
            # Vector steering mode: no SAE needed, just model + vectors
            if model_str in all_models:
                self.model_config = all_models[model_str]
                self.model_path = self.model_config["model_id"]
                self.steering_layer = (
                    steering_layer if steering_layer is not None
                    else self.model_config["steering_layer"]
                )
            else:
                if steering_layer is None:
                    raise ValueError(
                        "steering_layer is required when using steering_vectors_path "
                        "with a model not in predefined configs"
                    )
                self.model_config = None
                self.model_path = model_str
                self.steering_layer = steering_layer
            self.feature_layer = None
        elif model_str in all_models:
            self.model_config = all_models[model_str]
            self.model_path = self.model_config["model_id"]
            self.steering_layer = self.model_config["steering_layer"]
            self.feature_layer = self.model_config["feature_layer"]
        else:
            # Treat as local model path
            if base_model_for_sae is None:
                raise ValueError(
                    f"Model '{model_str}' not found in llama_models_and_saes or gemma_models_and_saes. "
                    "For local models, you must specify base_model_for_sae to indicate "
                    "which model's SAE configuration to use."
                )
            if base_model_for_sae not in all_models:
                raise ValueError(
                    f"base_model_for_sae '{base_model_for_sae}' not found in llama_models_and_saes or gemma_models_and_saes"
                )
            self.model_config = all_models[base_model_for_sae]
            self.model_path = model_str
            self.steering_layer = self.model_config["steering_layer"]
            self.feature_layer = self.model_config["feature_layer"]

        self.engine = None
        self.tokenizer = None
        self.sae = None
        self.steering_vectors = None
        self._encoder: Optional[SAEEncoder] = None
        self.gpu_memory_utilization = gpu_memory_utilization

    @property
    def is_llama(self) -> bool:
        return "llama" in self.model_path.lower()

    async def initialize(self):
        """Initialize the async engine, tokenizer, and SAE / steering vectors."""
        tp = self._tensor_parallel_size or max(torch.cuda.device_count(), 1)
        engine_args = dict(
            model=self.model_path,
            dtype="bfloat16",
            enforce_eager=True,  # vllm-lens forces this anyway
            gpu_memory_utilization=self.gpu_memory_utilization,
            max_model_len=4096,
            tensor_parallel_size=tp,
            # Must stay off: a steered request would otherwise *write* steered
            # KV blocks that later unsteered requests could read back.
            enable_prefix_caching=False,
        )
        quantization = (self.model_config or {}).get("quantization")
        if quantization is not None:
            engine_args["quantization"] = quantization

        # No attention-backend override for Gemma-2: vLLM 0.30 picks FLASH_ATTN,
        # which supports its logit soft-capping (forcing FLASHINFER hung here).
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**engine_args))

        # Load SAE / vectors (CPU) only after the engine's worker processes are
        # up: importing sae_lens first hung vLLM's engine-core startup.
        if self._steering_vectors_path is not None:
            self.steering_vectors = load_steering_vectors(self._steering_vectors_path)
        else:
            self.sae = load_sae_from_config(self.model_config)

        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if "gemma" in self.model_path.lower() and not self.tokenizer.chat_template:
            self.tokenizer.chat_template = GEMMA2_CHAT_TEMPLATE

    # ------------------------------------------------------------------
    # Tokenization helpers
    # ------------------------------------------------------------------

    def chat_token_ids(
        self, messages: List[Dict[str, str]], add_generation_prompt: bool = False
    ) -> List[int]:
        """apply_chat_template -> plain list[int] (transformers 5 returns a dict)."""
        out = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt, tokenize=True
        )
        if hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return list(out)

    def build_generation_prompt(
        self, messages: List[Dict[str, str]], prefill: Optional[str] = None
    ) -> List[int]:
        prompt_token_ids = self.chat_token_ids(messages, add_generation_prompt=True)
        if self.is_llama and _LEGACY_LLAMA_HEADER:
            prompt_token_ids.extend(LLAMA_EXTRA_ASSISTANT_HEADER)
        if prefill:
            prompt_token_ids.extend(self.tokenizer.encode(prefill, add_special_tokens=False))
        return prompt_token_ids

    # ------------------------------------------------------------------
    # Interventions
    # ------------------------------------------------------------------

    def _make_hooks(self, feature_interventions: Optional[List[Dict]]) -> Optional[List[Hook]]:
        if not feature_interventions:
            return None
        plan = build_intervention_plan(feature_interventions, self.sae, self.steering_vectors)
        if plan.is_noop:
            return None
        return [Hook(fn=make_intervention_hook_fn(plan), layer_indices=[self.steering_layer])]

    async def _run(self, prompt_token_ids: List[int], sampling_params: SamplingParams):
        final_output = None
        async for request_output in self.engine.generate(
            TokensPrompt(prompt_token_ids=prompt_token_ids),
            sampling_params,
            str(uuid.uuid4()),
        ):
            final_output = request_output
        return final_output

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate(
        self,
        messages: List[Dict[str, str]],
        feature_interventions: Optional[List[Dict[str, float]]] = None,
        temperature: float = 0.6,
        max_tokens: int = 512,
        seed: Optional[int] = None,
        prefill: Optional[str] = None,
    ) -> str:
        """
        Generate text with optional feature interventions.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            feature_interventions: List of dicts, e.g. {"feature_id": k, "value": b},
                {"feature_id": k, "value": 0, "mode": "clamp"}, {"vector_id": i, "value": b}
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            seed: Random seed for generation
            prefill: Optional partial assistant response to prepend. The model will
                    continue generating from this prefix. The returned text includes
                    the prefill followed by the model's continuation.

        Returns:
            Generated text string
        """
        prompt_token_ids = self.build_generation_prompt(messages, prefill)

        extra_args = {}
        hooks = self._make_hooks(feature_interventions)
        if hooks:
            extra_args["apply_hooks"] = hooks

        rep_penalty = (
            self._repetition_penalty_override
            if self._repetition_penalty_override is not None
            else get_repetition_penalty(self.model_path)
        )
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            repetition_penalty=rep_penalty,
            seed=seed,
            extra_args=extra_args or None,
        )

        final_output = await self._run(prompt_token_ids, sampling_params)
        generated_text = final_output.outputs[0].text
        if prefill:
            return prefill + generated_text
        return generated_text

    async def generate_with_conversation(
        self,
        conversation: List[Dict[str, str]],
        feature_interventions: Optional[List[Dict[str, float]]] = None,
        temperature: float = 0.6,
        max_tokens: int = 512,
        seed: Optional[int] = None,
        prefill: Optional[str] = None,
    ) -> str:
        """Generate continuation of a conversation with feature interventions."""
        return await self.generate(
            messages=conversation,
            feature_interventions=feature_interventions,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            prefill=prefill,
        )

    def _get_encoder(self) -> SAEEncoder:
        if self._encoder is None:
            if self.sae is None:
                raise RuntimeError("Feature readouts need an SAE (not available in vector mode)")
            self._encoder = SAEEncoder(self.sae, device="cuda:0")
        return self._encoder

    async def get_feature_activations(
        self,
        prompt_token_ids: List[int],
        feature_interventions: Optional[List[Dict]] = None,
        latent_indices: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """SAE latent activations at ``feature_layer`` for every prompt token.

        Replaces vllm-interp's ``is_feature_decode=True`` readout: runs a single
        prefill (max_tokens=1) with optional interventions at the steering
        layer, captures the residual stream at the feature layer, and encodes
        it with the SAE.

        Returns:
            CPU float32 tensor [n_prompt_tokens, n_latents] (or
            [n_prompt_tokens, len(latent_indices)] if latent_indices given).
        """
        extra_args: dict = {"output_residual_stream": [self.feature_layer]}
        hooks = self._make_hooks(feature_interventions)
        if hooks:
            extra_args["apply_hooks"] = hooks
        sampling_params = SamplingParams(
            temperature=0.0, max_tokens=1, extra_args=extra_args
        )
        final_output = await self._run(prompt_token_ids, sampling_params)

        acts = getattr(final_output, "activations", None)
        if acts is None or "residual_stream" not in acts:
            raise RuntimeError("vllm-lens returned no residual stream activations")
        resid = acts["residual_stream"][0]  # [n_positions, d_model] (single layer)
        resid = resid[: len(prompt_token_ids)]

        feats = self._get_encoder().encode(resid)
        if latent_indices is not None:
            feats = feats[:, torch.as_tensor(latent_indices, device=feats.device)]
        return feats.float().cpu()
