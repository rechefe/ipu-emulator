"""Write the zoo's graph files: ``python export.py [NAME ...]``.

Run this where the models' packages are installed (``timm``,
``transformers``), never in CI: it is the one place that imports them. The
compiler reads the ``.pt2`` files it writes (:mod:`ipu_compiler.archive`)
with nothing but torch.

Each recipe builds the real upstream model from a config object (no weight
download, no network), with random weights: an archive drops them anyway.
Models are built on the CPU, not on ``meta``, because model code often makes
tensors without a device, and non-persistent buffers (RoPE ``inv_freq``,
masks) built on ``meta`` have no values to keep.

The torch that writes an archive should be the compiler's pinned one: an
archive is only guaranteed to load in the torch that wrote it.

The ``review/`` recipes write held-out models (``review/README.md``): no test
pins their plans and the compiler is not tuned on them; reviewers use them to
find what the zoo does not show. The ``decode/`` recipes write decode steps
with a KV cache (``test/test_decode.py`` runs them over many positions).
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from ipu_compiler import archive

HERE = Path(__file__).parent

Recipe = Callable[[], tuple[torch.nn.Module, tuple[torch.Tensor, ...], dict[str, Any]]]
RECIPES: dict[str, Recipe] = {}
#: The recipes whose archives go to ``review/``.
REVIEW = {"efficientnet_b0", "gpt2_2layer"}
#: The recipes whose archives go to ``decode/``.
DECODE = {"llama_decode"}


def recipe(name: str) -> Callable[[Recipe], Recipe]:
    def register(build: Recipe) -> Recipe:
        RECIPES[name] = build
        return build

    return register


def _timm(name: str, size: int) -> tuple[torch.nn.Module, tuple[torch.Tensor, ...], dict[str, Any]]:
    import timm

    model = timm.create_model(name, pretrained=False)
    return (
        model,
        (torch.randn(1, 3, size, size),),
        {
            "package": f"timm=={version('timm')}",
            "model": f"timm.create_model({name!r}, pretrained=False)",
            "inputs": f"image [1, 3, {size}, {size}]",
        },
    )


@recipe("resnet18")
def _resnet18():
    return _timm("resnet18", 224)


@recipe("vit_tiny")
def _vit_tiny():
    return _timm("vit_tiny_patch16_224", 224)


@recipe("mobilevit_s")
def _mobilevit_s():
    return _timm("mobilevit_s", 256)


@recipe("llama_layer")
def _llama_layer():
    """One LLaMA decoder layer (GQA 8/4 heads, SwiGLU, RoPE), 16 tokens, no
    KV cache: the rotary embedding computed in the graph from positions."""
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

    config = LlamaConfig(
        hidden_size=256,
        intermediate_size=704,
        num_attention_heads=8,
        num_key_value_heads=4,
        num_hidden_layers=1,
        max_position_embeddings=512,
    )
    config._attn_implementation = "sdpa"

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = LlamaDecoderLayer(config, 0)
            self.rotary = LlamaRotaryEmbedding(config)

        def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
            out = self.layer(
                x,
                attention_mask=None,
                position_ids=positions,
                position_embeddings=self.rotary(x, positions),
            )
            return out[0] if isinstance(out, tuple) else out

    return (
        Layer(),
        (torch.randn(1, 16, 256), torch.arange(16).unsqueeze(0)),
        {
            "package": f"transformers=={version('transformers')}",
            "model": "LlamaDecoderLayer(hidden 256, ffn 704, heads 8, kv heads 4) + LlamaRotaryEmbedding",
            "inputs": "hidden [1, 16, 256], positions [1, 16]",
        },
    )


@recipe("llama_decode")
def _llama_decode():
    """One decode step of a 1-layer LLaMA (hidden 128, 4 heads, 2 KV heads,
    max length 100) with a ``StaticCache``: one token and its position in, the
    cache's K and V as buffers the module writes."""
    from transformers import LlamaConfig, LlamaModel, StaticCache

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        max_position_embeddings=100,
    )
    config._attn_implementation = "sdpa"

    class Step(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = LlamaModel(config).eval()
            self.cache = StaticCache(config, 1, 100, "cpu")
            # The cache's tensors as buffers, so that export sees them written.
            self.register_buffer("k_cache", self.cache.key_cache)
            self.register_buffer("v_cache", self.cache.value_cache)
            self.model.layers[0].self_attn.past_key_value = self.cache

        def forward(self, x: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
            self.cache.key_cache, self.cache.value_cache = self.k_cache, self.v_cache
            return self.model(
                inputs_embeds=x,
                position_ids=position[None],
                cache_position=position,
                past_key_values=self.cache,
                use_cache=True,
                return_dict=False,
            )[0]

    return (
        Step(),
        (torch.randn(1, 1, 128), torch.tensor([3])),
        {
            "package": f"transformers=={version('transformers')}",
            "model": "LlamaModel(layers 1, hidden 128, ffn 256, heads 4, kv heads 2) + StaticCache(100)",
            "inputs": "hidden [1, 1, 128], position [1]",
        },
    )


@recipe("dp3_unet")
def _dp3_unet():
    """DP3's ConditionalUnet1D denoising step (the compiler's own copy)."""
    from ipu_compiler.models import dp3

    return (
        dp3.ConditionalUnet1D(dp3.DP3),
        tuple(dp3.example_inputs(dp3.DP3)),
        {
            "package": "ipu_compiler.models.dp3 (structure of 3D-Diffusion-Policy)",
            "model": f"ConditionalUnet1D({dp3.DP3})",
            "inputs": "sample [1, 16, 26], timestep [1], global_cond [1, 256]",
        },
    )


@recipe("efficientnet_b0")
def _efficientnet_b0():
    return _timm("efficientnet_b0", 224)


@recipe("gpt2_2layer")
def _gpt2_2layer():
    """GPT-2 with 2 layers (hidden 256, 4 heads), 32 tokens: token ids in,
    logits out (the embeddings, the causal mask and the tied LM head in the
    graph), no KV cache."""
    from transformers import GPT2Config, GPT2LMHeadModel

    config = GPT2Config(n_layer=2, n_embd=256, n_head=4, n_positions=128, vocab_size=1024,
                        use_cache=False)  # fmt: skip
    config._attn_implementation = "eager"

    class LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = GPT2LMHeadModel(config).eval()

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.model(input_ids=ids, use_cache=False, return_dict=False)[0]

    return (
        LM(),
        (torch.randint(0, 1024, (1, 32)),),
        {
            "package": f"transformers=={version('transformers')}",
            "model": "GPT2LMHeadModel(layers 2, hidden 256, heads 4, vocab 1024)",
            "inputs": "token ids [1, 32]",
        },
    )


def main(names: list[str]) -> int:
    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    for name in names or sorted(RECIPES):
        module, inputs, provenance = RECIPES[name]()
        folder = "review" if name in REVIEW else "decode" if name in DECODE else ""
        path = HERE / folder / f"{name}.pt2"
        path.parent.mkdir(exist_ok=True)
        with torch.no_grad():
            archive.save(module, inputs, path, provenance={"name": name, **provenance})
        print(f"{name}: {path.stat().st_size / 1024:.0f} KiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
