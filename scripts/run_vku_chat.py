"""Run one local QLoRA chat request and emit Ollama-compatible JSON lines."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextStreamer
from transformers import modeling_utils


class TensorSlice:
    """Read one verified safetensors weight without mapping an entire shard."""

    def __init__(self, path: Path, data_start: int, metadata: dict[str, Any]) -> None:
        self.path = path
        self.data_start = data_start
        self.metadata = metadata

    def get_dtype(self) -> str:
        return self.metadata["dtype"]

    def __getitem__(self, index: Any) -> torch.Tensor:
        start, end = self.metadata["data_offsets"]
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[self.get_dtype()]
        size = end - start
        if size > 256 * 1024**2:
            # Embeddings and the language-model head remain unquantized.
            # Stage them in small blocks to bound the host-memory peak.
            element_size = torch.empty((), dtype=dtype).element_size()
            result = torch.empty(size // element_size, dtype=dtype, device="cuda")
            with self.path.open("rb") as handle:
                handle.seek(self.data_start + start)
                while start < end:
                    chunk = bytearray(min(end - start, 32 * 1024**2))
                    if handle.readinto(chunk) != len(chunk):
                        raise OSError(f"Incomplete tensor in {self.path.name}")
                    block = torch.frombuffer(chunk, dtype=dtype)
                    offset = result.numel() - (end - start) // element_size
                    result[offset:offset + block.numel()].copy_(block)
                    start += len(chunk)
            return result.reshape(self.metadata["shape"])[index]

        data = bytearray(size)
        with self.path.open("rb") as handle:
            handle.seek(self.data_start + start)
            if handle.readinto(data) != len(data):
                raise OSError(f"Incomplete tensor in {self.path.name}")
        return torch.frombuffer(data, dtype=dtype).reshape(self.metadata["shape"])[index]


class ShardReader:
    def __init__(self, filename: str, **_kwargs: Any) -> None:
        self.path = Path(filename)
        with self.path.open("rb") as handle:
            header_size = int.from_bytes(handle.read(8), "little")
            self.header = json.loads(handle.read(header_size))
        self.data_start = header_size + 8
        self.header.pop("__metadata__", None)

    def keys(self) -> list[str]:
        return list(self.header)

    def get_slice(self, name: str) -> TensorSlice:
        return TensorSlice(self.path, self.data_start, self.header[name])

    def __exit__(self, *_args: Any) -> None:
        # Files are closed immediately after each read.
        return None


def send_event(*, text: str = "", done: bool = False, error: str | None = None) -> None:
    event = {"message": {"content": text}, "done": done}
    if error:
        event["error"] = error
    print(json.dumps(event, ensure_ascii=True), flush=True)


class JsonStreamer(TextStreamer):
    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if text:
            send_event(text=text)


def load_base(base_path: Path) -> Any:
    config = json.loads((base_path / "config.json").read_text(encoding="utf-8"))
    quantization = {} if "quantization_config" in config else {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        ),
    }
    if not quantization:
        return AutoModelForCausalLM.from_pretrained(
            base_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        )
    # Read one tensor at a time to stay below the Windows paging limit.
    with patch.object(modeling_utils, "safe_open", ShardReader):
        return AutoModelForCausalLM.from_pretrained(
            base_path, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": 0}, **quantization,
        )


def respond(model: Any, tokenizer: Any, request: dict[str, Any]) -> None:
    inputs = tokenizer.apply_chat_template(
        request["messages"], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    if inputs["input_ids"].shape[-1] > 4096:
        send_event(error="Ngữ cảnh vượt quá 4.096 token. Hãy hỏi về một nội dung cụ thể hơn.")
        return
    inputs = inputs.to("cuda")
    if request.get("task") == "choose_tool":
        options = {
            token_ids[0]: option
            for option in ("A", "B", "C")
            for prefix in ("", " ")
            if len(token_ids := tokenizer.encode(prefix + option, add_special_tokens=False)) == 1
        }
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
            tokens = list(options)
            selected = int(logits[tokens].argmax().item())
        print(json.dumps({"action": options[tokens[selected]]}), flush=True)
        return
    print(json.dumps({"phase": "generating"}), flush=True)
    with torch.inference_mode():
        model.generate(
            **inputs,
            streamer=JsonStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
            max_new_tokens=min(int(request["options"]["num_predict"]), 320),
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    send_event(done=True)


def run(base_path: Path, adapter_path: Path, interactive: bool) -> None:
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5.5 * 1024**3:
        send_event(error="Qwen fine-tune cần ít nhất 5,5 GiB VRAM trống. Hãy đóng ứng dụng đang dùng GPU rồi thử lại.")
        return

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, local_files_only=True)
    base = load_base(base_path)
    model = PeftModel.from_pretrained(
        base, adapter_path, adapter_name="vku-qlora", local_files_only=True,
    ).eval()
    if interactive:
        print(json.dumps({"phase": "model_ready"}), flush=True)
        for line in sys.stdin:
            respond(model, tokenizer, json.loads(line))
    else:
        respond(model, tokenizer, json.load(sys.stdin))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--prepare-nf4", type=Path)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    if args.prepare_nf4:
        load_base(args.base).save_pretrained(args.prepare_nf4, max_shard_size=512 * 1024**2)
    else:
        try:
            prepared = args.base.with_name(args.base.name.replace("base-", "base-nf4-", 1))
            ready = (prepared / "model.safetensors.index.json").is_file()
            run(prepared if ready else args.base, args.adapter, args.interactive)
        except torch.OutOfMemoryError:
            send_event(error="GPU chưa đủ bộ nhớ cho bản fine-tune. Hãy đóng ứng dụng đang dùng GPU rồi thử lại.")
