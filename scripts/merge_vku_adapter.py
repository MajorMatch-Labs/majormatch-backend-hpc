"""Merge the local VKU LoRA adapter into its matching unquantized Qwen snapshot."""

import argparse
import json
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (config["peft_type"] != "LORA" or config["bias"] != "none" or any(
        config.get(key) for key in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save")
    )):
        raise ValueError("Unsupported LoRA configuration")
    index = args.base / "model.safetensors.index.json"
    weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    adapter = load_file(args.adapter / "adapter_model.safetensors")
    pairs = {}
    for name, a in adapter.items():
        if not name.endswith(".lora_A.weight"):
            continue
        layer = name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        target = f"{layer}.weight"
        b = adapter[name.replace(".lora_A.weight", ".lora_B.weight")]
        if target not in weights or a.shape[0] != config["r"] or b.shape[1] != config["r"]:
            raise ValueError(f"Adapter is incompatible with {target}")
        pairs[target] = a, b
    if not pairs or len(adapter) != len(pairs) * 2:
        raise ValueError("Adapter contains unhandled weights")

    args.output.mkdir()
    scale = config["lora_alpha"] / config["r"]
    for shard in sorted(set(weights.values())):
        tensors = load_file(args.base / shard)
        for name in tensors.keys() & pairs.keys():
            a, b = pairs[name]
            merged = tensors[name].float().addmm_(b.float(), a.float(), alpha=scale)
            tensors[name] = merged.to(tensors[name].dtype)
        save_file(tensors, args.output / shard, metadata={"format": "pt"})
        del tensors
        print(f"Merged {shard}", flush=True)
    for name in ("config.json", "generation_config.json", index.name):
        shutil.copyfile(args.base / name, args.output / name)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "special_tokens_map.json"):
        if (args.adapter / name).is_file():
            shutil.copyfile(args.adapter / name, args.output / name)


if __name__ == "__main__":
    main()
