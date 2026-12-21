"""Offline Fast-RUA generation in an isolated Transformers interpreter."""

import argparse
import base64
import io
import json
import os
import re
import socket
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path


def _call(text):
    """Accept one complete Qwen XML call. Plain answers only trigger a retry."""
    prefix, marker, call = text.partition("<tool_call>")
    if not marker:
        return text, None
    match = re.fullmatch(
        r"\s*<function=(python|finish)>\s*(.*?)\s*</function>\s*</tool_call>\s*", call, re.S
    )
    if match is None or "<tool_call>" in call:
        raise ValueError("Expected a single complete Fast-RUA tool call")
    name, body = match.groups()
    args = {}
    while body:
        parameter = re.match(r"<parameter=(\w+)>\n?(.*?)\n?</parameter>\s*", body, re.S)
        if parameter is None or parameter[1] in args:
            raise ValueError("Malformed or duplicate Fast-RUA parameter")
        args[parameter[1]] = parameter[2]
        body = body[parameter.end() :]
    if name == "python":
        if set(args) != {"code"} or not args["code"].strip():
            raise ValueError("Expected python(code)")
    elif set(args) != {"status", "summary"}:
        raise ValueError("Expected finish(status, summary)")
    return prefix.strip(), {"function": {"name": name, "arguments": args}}


def _reply(text):
    from rua_harness.runtime.llm import Reply

    parts = text.split("<tool_call>")
    calls = []
    for part in parts[1:]:
        _, call = _call("<tool_call>" + part)
        calls.append(call)
    return Reply(
        text=parts[0].strip(),
        calls=calls,
        finish_reason="tool_calls" if calls else "stop",
        usage={},
    )


def _inputs(processor, messages, tools):
    """Expand inline pictures in conversation order with the SFT chat template."""
    from PIL import Image

    images = []
    history = []
    for message in messages:
        item = dict(message)
        if isinstance(item.get("content"), list):
            parts = []
            for part in item["content"]:
                if part["type"] == "text":
                    parts.append(part)
                    continue
                if part["type"] != "image_url":
                    raise ValueError("Fast-RUA expects text and inline images")
                header, _, data = part["image_url"]["url"].partition(",")
                if header not in ("data:image/jpeg;base64", "data:image/png;base64"):
                    raise ValueError("Expected inline JPEG or PNG data")
                with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
                    images.append(image.convert("RGB"))
                parts.append({"type": "image"})
            item["content"] = parts
        if item.get("tool_calls"):
            calls = []
            for call in item["tool_calls"]:
                function = dict(call["function"])
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
                calls.append({**call, "function": function})
            item["tool_calls"] = calls
        history.append(item)
    text = processor.apply_chat_template(
        history, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return processor(text=[text], images=images or None, return_tensors="pt", padding=False)


def _load(path, device, quantized):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    target = torch.device(device)
    if target.type == "cuda":
        torch.cuda.set_device(target.index or 0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif target.type == "cpu" and not quantized:
        dtype = torch.float32
    else:
        raise ValueError("Use CPU or CUDA for Fast-RUA. 4-bit inference requires CUDA")
    kwargs = {}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["model.visual", "lm_head"],
        )
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": target},
        dtype=dtype,
        **kwargs,
    )
    return processor, model.eval()


def _generate(
    processor, model, messages, tools, *, vision_on_cpu=False, temperature=1.0, top_p=0.95
):
    import torch

    batch = _inputs(processor, messages, tools)
    with torch.inference_mode():
        if vision_on_cpu:
            features = None
            if "pixel_values" in batch:
                features = model.get_image_features(
                    batch.pop("pixel_values"), batch["image_grid_thw"], return_dict=True
                )
            batch = batch.to(model.get_input_embeddings().weight.device)
            if features is not None:
                batch["mm_encoder_outputs"] = {"image": features}
        else:
            batch = batch.to(model.device)
        sampling = dict(temperature=temperature, top_p=top_p, top_k=0) if temperature else {}
        limit = 8192
        tokens = model.generate(
            **batch, max_new_tokens=limit, do_sample=bool(temperature), use_cache=True, **sampling
        )
    answer = tokens[0, batch["input_ids"].shape[1] :]
    text = processor.decode(answer, skip_special_tokens=False)
    if len(answer) >= limit and not text.endswith(("<|im_end|>", "<|endoftext|>")):
        raise ValueError("Incomplete Fast-RUA generation at token limit")
    return text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")


def _serve():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--vision-on-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stream = sys.stdout

    def reply(**message):
        print(json.dumps(message, allow_nan=False), file=stream, flush=True)

    with redirect_stdout(sys.stderr):
        try:
            if args.lora and args.load_in_4bit:
                raise ValueError("Fast-RUA adapters require an unquantized base model")
            import torch

            torch.manual_seed(args.seed)
            processor, model = _load(args.model, args.device, args.load_in_4bit)
            if args.lora:
                from .lora import load_lora

                model = load_lora(model, args.lora, base_model=args.model)
            if args.vision_on_cpu:
                # Generation places continuation tokens on the first parameter's
                # device. Register the CPU encoder after the CUDA text modules.
                visual = model.model.visual.to("cpu")
                del model.model.visual
                model.model.visual = visual
                if model.device != model.get_input_embeddings().weight.device:
                    raise RuntimeError("Generation and language embeddings must share a device")
                torch.cuda.empty_cache()
            reply(ready=True)
            for line in sys.stdin:
                request = json.loads(line)
                answer = _generate(
                    processor,
                    model,
                    request["messages"],
                    request["tools"],
                    vision_on_cpu=args.vision_on_cpu,
                    **request.get("sampling", {}),
                )
                reply(answer=answer)
        except Exception as exc:
            reply(error=f"{type(exc).__name__}: {exc}")
            return 1
    return 0


class LocalFastRua:
    """One persistent local model process, connected only through stdin/stdout."""

    def __init__(
        self,
        model: Path,
        *,
        python: Path,
        device: str,
        load_in_4bit: bool,
        vision_on_cpu=False,
        lora: Path | None = None,
        sampling: dict,
        seed: int,
    ):
        self.sampling = sampling
        path = Path(model).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Expected a local Fast-RUA model directory: {path}")
        command = [
            str(Path(python).expanduser().absolute()),
            "-I",
            "-m",
            "alohamini.agents.fast_rua.local",
            "--model",
            str(path),
            "--device",
            device,
            "--seed",
            str(seed),
        ]
        if lora:
            from .lora import read_adapter_config

            if load_in_4bit:
                raise ValueError("Fast-RUA adapters require an unquantized base model")
            adapter = lora.expanduser().resolve(strict=True)
            # The SFT schema only has python. Inference must also expose finish.
            read_adapter_config(adapter)
            command.extend(["--lora", str(adapter)])
        if load_in_4bit:
            command.append("--load-in-4bit")
        if vision_on_cpu:
            command.append("--vision-on-cpu")
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        if load_in_4bit and "PYTORCH_CUDA_ALLOC_CONF" not in env:
            env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        self.socket, child = socket.socketpair()
        self.reader = self.socket.makefile("rb")
        self.worker = None
        try:
            with child:
                self.worker = subprocess.Popen(command, stdin=child, stdout=child, env=env)
            if self._receive(300).get("ready") is not True:
                raise RuntimeError("Local Fast-RUA worker did not become ready")
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        self.socket.settimeout(timeout)
        line = self.reader.readline(1 << 20)
        if not line.endswith(b"\n"):
            raise RuntimeError("Local Fast-RUA worker stopped or exceeded the response limit")
        message = json.loads(line)
        if "error" in message:
            raise RuntimeError(f"Local Fast-RUA worker failed: {message['error']}")
        return message

    def settings(self):
        return {"transport": "transformers", "max_tokens": 8192, **self.sampling}

    def ask(self, messages, tools, *, deadline, stop):
        import time

        from rua_harness.runtime.llm import GatewayError

        if stop() or time.monotonic() >= deadline:
            raise GatewayError("Episode ended before generation", "stopped")
        request = json.dumps(
            {
                "messages": messages,
                "tools": tools,
                "sampling": self.sampling,
            },
            allow_nan=False,
        )
        self.socket.settimeout(30)
        self.socket.sendall((request + "\n").encode())
        reply = _reply(self._receive(max(1, deadline - time.monotonic()))["answer"])
        if time.monotonic() >= deadline:
            raise GatewayError("Local generation exceeded its deadline", "time")
        return reply

    def close(self):
        self.reader.close()
        self.socket.close()
        if self.worker is not None:
            try:
                self.worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()


if __name__ == "__main__":
    raise SystemExit(_serve())
