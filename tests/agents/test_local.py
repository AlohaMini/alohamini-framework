import base64
import io
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from alohamini.agents import cells, cli, session
from alohamini.agents.fast_rua import local

CALL = """<tool_call>
<function=python>
<parameter=code>
x = 1
if x < 2:
    robot.look()
</parameter>
</function>
</tool_call>"""


def test_local_decodes_only_complete_xml_calls():
    assert local._call("robot.look()") == ("robot.look()", None)
    text, call = local._call("Inspect the scene.\n" + CALL)
    assert call["function"]["arguments"]["code"] == "x = 1\nif x < 2:\n    robot.look()"
    assert text == "Inspect the scene."
    for malformed in (
        CALL.replace("python", "shell"),
        CALL.replace("<parameter=code>", "<parameter=script>"),
        CALL.removesuffix("</tool_call>"),
        CALL + "robot.home()",
    ):
        with pytest.raises(ValueError):
            local._call(malformed)
    _, finish = local._call(
        "<tool_call><function=finish><parameter=status>stuck</parameter>"
        "<parameter=summary>Occluded</parameter></function></tool_call>"
    )
    assert finish["function"]["arguments"] == {"status": "stuck", "summary": "Occluded"}


def test_inline_images_and_previous_calls_use_training_template():
    image = io.BytesIO()
    Image.new("RGB", (4, 6), "blue").save(image, "PNG")
    data = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
    picture = {"type": "image_url", "image_url": {"url": data}}
    function = {"name": "python", "arguments": '{"code":"robot.look()"}'}
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Look"}, picture]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": function}]},
        {"role": "tool", "content": "ok"},
    ]

    class Processor:
        def apply_chat_template(self, history, **options):
            assert history[0]["content"][1] == {"type": "image"}
            assert history[1]["tool_calls"][0]["function"]["arguments"] == {"code": "robot.look()"}
            assert options == {
                "tools": ["tool-schema"],
                "enable_thinking": False,
                "add_generation_prompt": True,
                "tokenize": False,
            }
            return "template"

        def __call__(self, **inputs):
            assert inputs["text"] == ["template"]
            return inputs["images"]

    (image,) = local._inputs(Processor(), messages, ["tool-schema"])
    assert image.size == (4, 6) and image.getpixel((0, 0)) == (0, 0, 255)
    assert isinstance(function["arguments"], str)
    picture["image_url"]["url"] = "https://example.invalid/image.jpg"
    with pytest.raises(ValueError, match="inline"):
        local._inputs(Processor(), messages, [])


def test_local_model_presets_and_explicit_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    parser = cli._parser()

    def resolve(value):
        return parser.parse_args(["run", "--task", "reach", "--local-model", value]).local_model

    for size in ("4B", "9B", "27B"):
        expected = tmp_path / "pretrained" / f"Fast-RUA-{size}-SFT"
        assert resolve(size) == resolve(f"{size}-SFT") == expected
    for variant in ("27B-RL", "27B-Real"):
        assert resolve(variant) == tmp_path / "pretrained" / f"Fast-RUA-{variant}"
    assert resolve("./9B").resolve() == tmp_path / "9B"
    assert not (tmp_path / "pretrained").exists()
    with pytest.raises(SystemExit):
        cli.main(
            ["run", "--task", "reach", "--local-model", "9B", "--device", "cpu", "--load-in-4bit"]
        )
    for mode in (["--program", "demo.py"], ["--local-model", "4B", "--load-in-4bit"]):
        with pytest.raises(SystemExit):
            cli.main(["run", "--task", "reach", "--lora", "adapter", *mode])


@pytest.mark.parametrize("with_lora", [False, True], ids=["base", "lora"])
def test_local_cli_spawns_offline_worker_and_releases_it(tmp_path, monkeypatch, with_lora):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    variant = "4B-SFT" if with_lora else "27B-RL"
    checkpoint = tmp_path / "pretrained" / f"Fast-RUA-{variant}"
    harness = pytest.importorskip("rua_harness")
    from rua_harness.runtime.episode import TOOLS

    source = Path(harness.__file__).resolve().parents[3]

    if with_lora:
        from alohamini.agents.fast_rua import lora

        adapter = tmp_path / "adapter"
        adapter.mkdir()
        config = {"format": lora._FORMAT, "targets": lora._TARGETS, "tools": lora.SFT_TOOLS}
        (adapter / "adapter_config.json").write_text(json.dumps(config))

    def inspect_result():
        assert processes[0].returncode == 0
        events.append("inspect")

    events = []

    def simulator(*, viewer, **kwargs):
        assert viewer
        return nullcontext(SimpleNamespace(state=dict, wait_for_viewer_close=inspect_result))

    monkeypatch.setitem(
        sys.modules, "alohamini_embodichain.agent", SimpleNamespace(Backend=simulator)
    )
    monkeypatch.setattr(cells, "Cells", lambda *args: nullcontext())
    monkeypatch.setattr(
        session, "record_episode", lambda *args: nullcontext((SimpleNamespace(observe=None), {}))
    )
    popen = subprocess.Popen
    processes = []

    def start(command, **kwargs):
        assert command[1:4] == ["-I", "-m", "alohamini.agents.fast_rua.local"]
        assert command[command.index("--model") + 1] == str(checkpoint)
        if with_lora:
            assert command[command.index("--lora") + 1] == str(adapter)
        else:
            assert "--lora" not in command
            assert "--load-in-4bit" in command
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        script = f"""
import json, sys
print(json.dumps(dict(ready=True)), flush=True)
for line in sys.stdin:
    assert json.loads(line) == dict(
        messages=['picture'], tools={TOOLS!r}, sampling=dict(temperature=1.0,top_p=0.95)
    )
    print(json.dumps(dict(answer={CALL!r})), flush=True)
"""
        worker = popen([sys.executable, "-I", "-c", script], **kwargs)
        processes.append(worker)
        return worker

    def run(episode):
        import time

        assert episode._settings_record()["sent"] == {
            "transport": "transformers",
            "max_tokens": 8192,
            "temperature": 1.0,
            "top_p": 0.95,
        }
        response = episode.transport.ask(
            ["picture"], TOOLS, deadline=time.monotonic() + 30, stop=lambda: False
        )
        assert response.calls[0]["function"]["arguments"]["code"].endswith("robot.look()")
        episode.end = "episode_over"
        episode.rec.write_json("result.json", dict(success=True, end="episode_over", errors=[]))
        episode.rec.close()

    monkeypatch.setattr(subprocess, "Popen", start)
    monkeypatch.setattr("alohamini.agents.fast_rua.episode.RobotEpisode.run", run)
    args = [
        "run",
        "--task",
        "check",
        "--local-model",
        variant,
        "--viewer",
        "--source",
        str(source),
    ]
    if with_lora:
        args.extend(["--lora", str(adapter)])
    else:
        args.append("--load-in-4bit")
    with pytest.raises(FileNotFoundError, match=checkpoint.name):
        cli.main(args, in_simulator=True)
    assert not processes
    checkpoint.mkdir(parents=True)
    assert cli.main(args, in_simulator=True) == 0
    assert events == ["inspect"]
    assert len(processes) == 1 and processes[0].returncode == 0


def test_4bit_keeps_vision_and_output_in_the_compute_dtype(monkeypatch):
    import torch
    from transformers.quantizers.quantizers_utils import should_convert_module

    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    processor = SimpleNamespace(from_pretrained=lambda *args, **kwargs: None)
    model = SimpleNamespace(
        from_pretrained=lambda path, **kwargs: SimpleNamespace(eval=lambda: kwargs)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=processor,
            Qwen3_5ForConditionalGeneration=model,
            BitsAndBytesConfig=SimpleNamespace,
        ),
    )
    _, options = local._load("fixture", "cuda", quantized=True)
    skip = options["quantization_config"].llm_int8_skip_modules
    assert not should_convert_module("model.visual.blocks.0.attn.qkv", skip)
    assert not should_convert_module("lm_head", skip)
    assert should_convert_module("model.language_model.layers.0.mlp.down_proj", skip)


def test_worker_uses_adapter_before_generation(tmp_path, monkeypatch, capsys):
    from alohamini.agents.fast_rua import lora

    model, adapter = tmp_path / "base", tmp_path / "adapter"
    argv = ["local", "--model", str(model), "--lora", str(adapter), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"messages":[],"tools":[]}\n'))
    monkeypatch.setattr(local, "_load", lambda *args: ("processor", "frozen"))

    def load(base, directory, *, base_model):
        assert base == "frozen" and base_model == model and directory == adapter
        return "adapted"

    def generate(processor, loaded, *args, **kwargs):
        assert loaded == "adapted"
        return CALL

    monkeypatch.setattr(lora, "load_lora", load)
    monkeypatch.setattr(local, "_generate", generate)
    assert local._serve() == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"ready": True},
        {"answer": CALL},
    ]
    argv.append("--load-in-4bit")
    assert local._serve() == 1
    assert "unquantized" in json.loads(capsys.readouterr().out)["error"]


def test_worker_reports_load_failure(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["local", "--model", "fixture", "--device", "cpu"])

    def load(*args):
        raise ValueError("Invalid checkpoint")

    monkeypatch.setattr(local, "_load", load)
    assert local._serve() == 1
    assert json.loads(capsys.readouterr().out)["error"] == "ValueError: Invalid checkpoint"


@pytest.mark.parametrize("offload", [False, True])
def test_worker_generates_only_the_new_tokens(monkeypatch, capsys, offload):
    import torch

    class Inputs(dict):
        def to(self, device):
            assert device.type == "cpu"
            return self

    class Processor:
        @classmethod
        def from_pretrained(cls, path, *, local_files_only):
            assert local_files_only
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            return Inputs(
                input_ids=torch.tensor([[1, 2]]),
                pixel_values=torch.tensor([5]),
                image_grid_thw=torch.tensor([[1, 2, 2]]),
            )

        def decode(self, tokens, *, skip_special_tokens):
            assert not skip_special_tokens and tokens.tolist() == [3, 4]
            return CALL + "<|im_end|>"

    class Model:
        @classmethod
        def from_pretrained(cls, path, *, local_files_only, use_safetensors, device_map, dtype):
            assert local_files_only and use_safetensors and dtype == torch.float32
            model = cls()
            model.device = device_map[""]
            model.model = SimpleNamespace(visual=torch.nn.Identity())
            return model

        def get_image_features(self, pixels, grid, *, return_dict):
            assert pixels.device.type == "cpu" and return_dict
            return pixels.item()

        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.empty(1))

        def eval(self):
            return self

        def generate(self, *, use_cache, do_sample, **kwargs):
            assert use_cache and do_sample
            assert (kwargs["temperature"], kwargs["top_p"], kwargs["max_new_tokens"]) == (
                1,
                0.95,
                8192,
            )
            if offload:
                assert kwargs["mm_encoder_outputs"] == {"image": 5}
                assert "pixel_values" not in kwargs
            else:
                assert "pixel_values" in kwargs
            return torch.tensor([[1, 2, 3, 4]])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=Processor, Qwen3_5ForConditionalGeneration=Model, BitsAndBytesConfig=None
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["local", "--model", "fixture", "--device", "cpu"]
        + (["--vision-on-cpu"] if offload else []),
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"messages":[],"tools":[]}\n'))
    assert local._serve() == 0
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"ready": True},
        {"answer": CALL},
    ]
    model = Model()
    model.device = torch.device("cpu")
    model.generate = lambda **kwargs: torch.ones(
        (1, kwargs["max_new_tokens"] + 2), dtype=torch.long
    )
    monkeypatch.setattr(Processor, "decode", lambda *args, **kwargs: CALL)
    with pytest.raises(ValueError, match="Incomplete Fast-RUA"):
        local._generate(Processor(), model, [], [])
