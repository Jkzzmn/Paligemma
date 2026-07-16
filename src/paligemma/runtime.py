"""PaliGemma inference CLI with Apple-Silicon-native quantization."""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration


DEFAULT_MODEL = "google/paligemma-3b-mix-224"
QUALITY_MODULES = ["model.vision_tower", "model.multi_modal_projector", "lm_head"]


@dataclass
class LoadInfo:
    model: str
    precision: str
    device: str
    dtype: str
    group_size: int | None
    excluded_modules: list[str]
    parameter_storage_gib: float


def select_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def model_storage_bytes(model: torch.nn.Module) -> int:
    """Count unique parameter/buffer storage (tied weights only once)."""
    seen: set[int] = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        pointer = tensor.untyped_storage().data_ptr()
        if pointer not in seen:
            seen.add(pointer)
            total += tensor.untyped_storage().nbytes()
    return total


def load_model(
    model_id_or_path: str,
    precision: str = "metal8-mixed",
    device: str = "auto",
    group_size: int = 64,
    preserve_modules: list[str] | None = None,
) -> tuple[PaliGemmaForConditionalGeneration, Any, LoadInfo]:
    """Load BF16 or fused Metal weight-only quantized PaliGemma.

    ``metal4-mixed`` preserves the vision tower, multimodal projector and LM
    head in BF16. Only the decoder's large Linear layers are quantized.
    """
    target = select_device(device)
    quantization_config = None
    excluded: list[str] = []

    if precision.startswith("metal"):
        if target != "mps":
            raise RuntimeError(
                "Metal quantization requires an MPS device. Run this command in a "
                "normal macOS Terminal; MPS can be hidden inside sandboxed runners."
            )
        try:
            from transformers import MetalConfig
        except ImportError as exc:
            raise RuntimeError(
                "MetalConfig is unavailable. Install requirements.txt in Python 3.11."
            ) from exc

        bits = 4 if precision.startswith("metal4") else 8
        if preserve_modules is not None:
            excluded = list(dict.fromkeys([*QUALITY_MODULES, *preserve_modules]))
        else:
            excluded = QUALITY_MODULES if precision.endswith("-mixed") else ["lm_head"]
        quantization_config = MetalConfig(
            bits=bits,
            group_size=group_size,
            modules_to_not_convert=excluded,
        )

    dtype = torch.bfloat16 if target == "mps" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id_or_path)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id_or_path,
        dtype=dtype,
        device_map=target,
        low_cpu_mem_usage=True,
        quantization_config=quantization_config,
    ).eval()

    info = LoadInfo(
        model=model_id_or_path,
        precision=precision,
        device=target,
        dtype=str(dtype).removeprefix("torch."),
        group_size=group_size if quantization_config is not None else None,
        excluded_modules=excluded,
        parameter_storage_gib=model_storage_bytes(model) / 1024**3,
    )
    return model, processor, info


def synchronize(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def prepare_inputs(processor: Any, image: Image.Image, prompt: str, model: torch.nn.Module, device: str) -> dict[str, torch.Tensor]:
    """Move integer inputs and cast floating image inputs to model compute dtype."""
    image_token = getattr(processor, "image_token", "<image>")
    formatted_prompt = prompt if prompt.startswith(image_token) else f"{image_token}{prompt}"
    inputs = processor(images=image, text=formatted_prompt, return_tensors="pt")
    # Recent Transformers versions may emit an all-ignore ``labels`` tensor
    # for prompt-only PaliGemma inputs. Labels are training-only and can make a
    # short-logit inference forward attempt to compute an invalid loss.
    inputs.pop("labels", None)
    compute_dtype = next(parameter.dtype for parameter in model.parameters() if parameter.is_floating_point())
    return {
        key: value.to(device=device, dtype=compute_dtype) if value.is_floating_point() else value.to(device)
        for key, value in inputs.items()
    }


@torch.inference_mode()
def generate(
    model: PaliGemmaForConditionalGeneration,
    processor: Any,
    image_path: str | Path,
    prompt: str,
    device: str,
    max_new_tokens: int = 64,
) -> tuple[str, dict[str, float | int]]:
    image = Image.open(image_path).convert("RGB")
    inputs = prepare_inputs(processor, image, prompt, model, device)
    synchronize(device)
    started = time.perf_counter()
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        cache_implementation="static",
    )
    synchronize(device)
    elapsed = time.perf_counter() - started
    prompt_tokens = inputs["input_ids"].shape[-1]
    new_ids = output_ids[:, prompt_tokens:]
    text = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()
    generated = new_ids.shape[-1]
    return text, {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "generation_seconds": round(elapsed, 4),
        "tokens_per_second": round(generated / elapsed, 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--image", default="data/samples/sample.jpg")
    parser.add_argument("--prompt", default="caption en")
    parser.add_argument(
        "--precision",
        choices=["bf16", "metal8-mixed", "metal4-mixed", "metal4-all"],
        default="metal8-mixed",
    )
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, processor, info = load_model(
        args.model, args.precision, args.device, args.group_size
    )
    text, timing = generate(
        model,
        processor,
        args.image,
        args.prompt,
        info.device,
        args.max_new_tokens,
    )
    result = {
        "environment": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "mps_available": torch.backends.mps.is_available(),
        },
        "load": asdict(info),
        "input": {"image": str(args.image), "prompt": args.prompt},
        "output": text,
        "timing": timing,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
