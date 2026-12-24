"""Task-specific fixed axes: metadata, physical means and simulated preparation."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

from alohamini.apps.evaluation import run_evaluation
from alohamini.apps.recording import RecordingKeyboard
from alohamini.cli import main
from alohamini.datasets.record import LocalDataset, StateSelection, state_names
from alohamini.fixed import (
    FixedGuard,
    capture,
    dataset_info,
    dimensions,
    recording_config,
    restore,
    validate,
)
from alohamini.learning.action_fields import (
    ActionFields,
    additional_fixed_fields,
    configure_action_fields,
)
from alohamini.learning.data import AlohaMiniDataset
from alohamini.learning.fixed import configure, dataset_summary, summarize
from alohamini.learning.policy import NativePolicy, save_checkpoint
from alohamini.policies.registry import ALGORITHMS, algorithm
from tests.inference.test_replay import Client, Clock
from tests.recording.test_recording_storage import add_episode, metadata, rows
from tests.training.test_native_learning import model_options
from tests.training.test_native_learning import recording as recording

MODEL = "alohamini2pro"
JOINT = "arm_right_shoulder_pan.pos"


def config(**targets):
    return dict(version=1, targets=targets, source="test")


def test_named_dimensions_and_strict_saved_targets():
    selected = dimensions(["arm_right", "lift_axis", JOINT], MODEL)
    assert len(selected) == 8 and JOINT in selected
    assert dimensions("base", MODEL) == ["x.vel", "y.vel", "theta.vel"]
    for invalid in (config(arm_right=0), config(**{"x.vel": 1}), config(**{JOINT: float("nan")})):
        with pytest.raises(ValueError):
            validate(invalid, MODEL)
    with pytest.raises(ValueError):
        dimensions(["camera"], MODEL)


def test_record_capture_resume_and_v3_preserve_raw_feedback(tmp_path):
    client = Client(Clock())
    client.state.payload[JOINT] = 17.0
    client.state.payload["x.vel"] = 0.1
    fixed = capture(client.state, dimensions([JOINT, "base"], MODEL))
    assert fixed["targets"]["x.vel"] == 0
    assert fixed["targets"][JOINT] == 17
    root = tmp_path / "fixed"
    with_dataset = LocalDataset(
        root, fps=30, task="pick", robot_metadata=metadata(), fixed_dimensions=fixed
    )
    add_episode(with_dataset)
    with_dataset.save_episode()
    with_dataset.close()
    info = dataset_info(root)
    assert info["fixed_dimensions"] == fixed
    inherited = recording_config(tmp_path / "new", None, MODEL, resume=False, reference_info=info)
    assert inherited == (fixed, list(fixed["targets"]))
    with pytest.raises(ValueError, match="no saved fixed targets"):
        recording_config(
            root, None, MODEL, resume=False, reference_info={**info, "fixed_dimensions": None}
        )
    with pytest.raises(ValueError, match="retain.*fixed targets"):
        recording_config(
            root,
            None,
            MODEL,
            resume=True,
            reference_info={**info, "fixed_dimensions": config(**{JOINT: 1})},
        )
    assert len(rows(root)[0]["observation.state"]) == 18
    assert recording_config(root, None, MODEL, resume=True) == (fixed, list(fixed["targets"]))
    with pytest.raises(ValueError, match="retain"):
        recording_config(root, ["arm_left"], MODEL, resume=True)
    resumed = LocalDataset(
        root, fps=30, task="pick", robot_metadata=metadata(), resume=True, fixed_dimensions=fixed
    )
    assert resumed.num_episodes == 1
    resumed.close()
    assert len(StateSelection(info).feature["names"]) == 18
    selected = StateSelection(info, exclude_fixed=True)
    assert len(selected.feature["names"]) == 14
    assert JOINT not in selected.feature["names"]
    learning = AlohaMiniDataset(root, episodes=[0], chunk_size=1, image_size=(32, 32))
    assert learning.info["fixed_dimensions"] == fixed
    assert JOINT not in learning.selection.feature["names"]
    assert learning.output_features["action"].shape == (18,)


def test_recorded_action_selection_roundtrip_and_resume(tmp_path):
    from alohamini.apps.replay import load_episode

    root = tmp_path / "left"
    names = state_names(MODEL)
    active = {"version": 1, "active": names[:7]}
    _, omitted = recording_config(root, None, MODEL, resume=False, action="arm_left")
    assert omitted == names[7:]
    fixed = capture(Client(Clock()).state, omitted)
    assert all(fixed["targets"][n] == 0 for n in names[14:17])
    dataset = LocalDataset(
        root, fps=30, task="pick", robot_metadata=metadata(),
        fixed_dimensions=fixed, action_fields=active,
    )
    add_episode(dataset)
    dataset.save_episode()
    dataset.close()
    info = dataset_info(root)
    assert info["action_fields"] == active
    assert load_episode(root).actions.shape == (3, 18)
    assert recording_config(root, None, MODEL, resume=True, action="arm_left")[0] == fixed
    with pytest.raises(ValueError, match="retain"):
        recording_config(root, None, MODEL, resume=True, action="all")
    with pytest.raises(ValueError, match="either"):
        recording_config(root, ["base"], MODEL, resume=False, action="arm_left")
    with pytest.raises(ValueError, match="Overlapping"):
        recording_config(root, None, MODEL, resume=False, action="arm_right," + JOINT)
    resumed = LocalDataset(
        root, fps=30, task="pick", robot_metadata=metadata(), resume=True, fixed_dimensions=fixed,
    )
    resumed.close()
    data = AlohaMiniDataset(root, episodes=[0], chunk_size=1, image_size=(32, 32),
                            state="arm_left,lift_axis")
    configure_action_fields(data, algorithm("act"), {}, {"action": "auto"})
    assert data.selection.feature["names"] == names[:7] + [names[-1]]
    assert data.action_fields.active == tuple(range(7))
    assert data.action_fields.targets == fixed["targets"]
    with pytest.raises(ValueError, match="active recorded"):
        configure_action_fields(data, algorithm("act"), {}, {"action": "arm_right"})
    with pytest.raises(ValueError, match="native"):
        configure_action_fields(data, algorithm("pi0_fast"), {}, {})
    with pytest.raises(ValueError, match="Overlapping"):
        StateSelection(info, "arm_left,joint_position")
    with pytest.raises(ValueError, match="conflict"):
        recording_config(root, None, MODEL, resume=False,
                         reference_info={**info, "action_fields": {"version": 1, "active": names}})


def test_record_cli_restores_reference_targets_instead_of_recapturing(tmp_path, monkeypatch):
    monkeypatch.setenv("ALOHAMINI_WORKSPACE", str(tmp_path))
    state = Client(Clock()).state
    selected = dimensions(["arm_right", "lift_axis"], MODEL)
    fixed = capture(state, selected)
    fixed["targets"]["lift_axis.height_mm"] = state.payload["lift_axis.height_mm"] + 10
    meta = tmp_path / "datasets" / "previous" / "meta"
    meta.mkdir(parents=True)
    info = {"fixed_dimensions": fixed, "robot_metadata": state.payload["_robot_metadata"]}
    (meta / "info.json").write_text(json.dumps(info))

    host = MagicMock()
    client = host.return_value.__enter__.return_value
    client.client_id = "client"
    client.connect_control.return_value = state
    leader = MagicMock()
    keys = MagicMock()
    keys.return_value.__enter__.return_value = RecordingKeyboard()
    writer = Mock(num_episodes=0, submitted=1)
    writer.save_episode.side_effect = lambda: setattr(writer, "num_episodes", 1)
    create = Mock(return_value=writer)
    loop = Mock()
    monkeypatch.setattr("alohamini.apps.recording.HostClient", host)
    monkeypatch.setattr("alohamini.apps.recording.BimanualLeader", leader)
    monkeypatch.setattr("alohamini.apps.recording.RecordingKeyboard", keys)
    monkeypatch.setattr("alohamini.datasets.record.LocalDataset", create)
    monkeypatch.setattr("alohamini.apps.recording.record_loop", loop)
    args = [
        "record",
        "--host",
        "pi",
        "--robot_model",
        MODEL,
        "--task",
        "pick",
        "--dataset",
        "new",
        "--action", "base,arm_left",
        "--fixed-dataset",
        "previous",
        "--reset_time",
        "0",
    ]
    assert main(args) == 0
    assert leader.call_args.kwargs["active_sides"] == ("left",)
    assert create.call_args.args == (tmp_path / "datasets" / "new",)
    assert create.call_args.kwargs["fixed_dimensions"] == fixed
    assert create.call_args.kwargs["action_fields"] == {
        "version": 1, "active": dimensions(["arm_left", "base"], MODEL),
    }
    assert loop.call_args.kwargs["fixed_dimensions"] == fixed
    assert loop.call_args.kwargs["lift_entry"] is None
    keys.assert_called_once_with(None)

    state.payload["_robot_metadata"]["motors"]["arm_right_shoulder_pan"]["homing_offset"] += 1
    assert main(args) != 0
    create.assert_called_once()
    loop.assert_called_once()


@pytest.fixture
def hardware(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("time.monotonic", lambda: clock.now)
    monkeypatch.setattr("time.sleep", clock.sleep)
    client = Client(clock)
    stop = Mock()
    monkeypatch.setattr("alohamini.apps.teleoperation.stop_owned_robot", stop)
    return clock, client, stop


def test_restore_ramps_holds_other_axes_and_waits_for_measured_arrival(hardware):
    clock, client, stop = hardware
    baseline = copy.deepcopy(client.state.payload)

    def follow(c):
        if c.sent:
            c.state.payload.update(c.sent[-1][1])

    client.on_read = follow
    lease = restore(client, MODEL, config(**{JOINT: 10, "lift_axis.height_mm": 110}))
    assert lease == client.sent[-1][2]
    assert clock.now >= 1.5  # 1 s ramp plus 0.5 s settled feedback.
    for (_, previous, _), (_, action, _) in zip(client.sent, client.sent[1:], strict=False):
        assert action[JOINT] >= previous[JOINT]
        assert action[JOINT] - previous[JOINT] <= 10 * 0.022 + 1e-6
        assert action["arm_left_shoulder_pan.pos"] == baseline["arm_left_shoulder_pan.pos"]
        assert action["x.vel"] == 0
    assert client.sent[-1][1][JOINT] == 10
    stop.assert_not_called()


@pytest.mark.parametrize("failure", ["stale", "context", "metadata", "timeout", "cancel", "range"])
def test_restore_failures_stop_without_continuing(hardware, failure):
    clock, client, stop = hardware
    opts = {"timeout_s": 0.2}
    fixed = config(**{JOINT: 10})
    if failure == "stale":
        read = client.read

        def stale():
            result = read()
            result.request_started_s -= 2
            return result

        client.read = stale
    elif failure == "context":

        def change(c):
            if c.sent:
                c.state.payload["_safety"]["control_epoch"] += 1

        client.on_read = change
    elif failure == "metadata":
        opts["expected_metadata"] = {}
    elif failure == "cancel":
        opts["cancelled"] = lambda: True
    elif failure == "range":
        fixed = config(**{JOINT: 10000})
    with pytest.raises((RuntimeError, ValueError, TimeoutError, InterruptedError)):
        restore(client, MODEL, fixed, **opts)
    stop.assert_called_once()
    if failure in ("stale", "metadata", "cancel", "range"):
        assert not client.sent


def test_guard_uses_actual_feedback_without_rewriting_it(hardware):
    clock, client, _ = hardware
    guard = FixedGuard(config(**{JOINT: 10}), client.state.payload["_robot_metadata"])
    guard.check(client.state)
    clock.sleep(0.51)
    with pytest.raises(RuntimeError, match="no longer held"):
        guard.check(client.state)
    assert client.state.payload[JOINT] == 0


@pytest.mark.parametrize("version", [0, 1, 2])
def test_new_checkpoint_inherits_fixed_and_contains_physical_summary(recording, tmp_path, version):
    info_path = recording / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fixed_dimensions"] = config(**{JOINT: 5})
    if version == 2:
        info["action_fields"] = {
            "version": 1, "active": [n for n in state_names(MODEL) if n != JOINT],
        }
    info_path.write_text(json.dumps(info))
    samples = AlohaMiniDataset(
        recording, episodes=[0], chunk_size=3, image_size=(32, 32), state=StateSelection.DEFAULT
    )
    assert JOINT not in samples.selection.feature["names"]
    opts = model_options()
    component = algorithm("act")
    previous = {} if version == 0 else None
    if version == 1:
        previous = {"source_info": info, "action_fields": {
            "version": 1, "mode": "compact", "recorded": state_names(MODEL), "extra_fixed": [],
            "active": [n for n in state_names(MODEL) if n != JOINT],
        }}
    configure_action_fields(samples, component, opts, {}, checkpoint=previous)
    width = 18 if version == 0 else 17
    assert opts["output_features"]["action"].shape == (width,)
    assert samples.output_features["action"].shape == (18,)
    from alohamini.learning.statistics import training_statistics

    stats = training_statistics(component, samples, opts, "act")["stats"]
    model = component.build(opts, stats)
    path = tmp_path / "checkpoint"
    save_checkpoint(path, model, stats, samples, training={"train_episodes": [0]})
    policy = NativePolicy(path, device="cpu", fixed_dimensions=["lift_axis"])
    assert policy.fixed_dimensions["targets"][JOINT] == 5
    summary = policy.manifest["physical_action_summary"]
    j = policy.names.index("lift_axis.height_mm")
    expected = np.mean([samples.rows[i]["action"][j] for i in samples._used_rows["action"]])
    assert summary["mean"][j] == pytest.approx(expected)
    assert policy.fixed_dimensions["targets"]["lift_axis.height_mm"] == expected
    assert JOINT not in policy.selection.feature["names"]
    raw = torch.as_tensor(summary["mean"])[None, None].expand(1, 3, -1)
    prepared = policy.processor({"action": raw})["action"]
    assert prepared.shape == (1, 3, width)
    assert len(stats["action"]["mean"]) == (17 if version == 2 else 18)
    if version:
        fields = policy.manifest["action_fields"]
        assert fields["version"] == version
        assert fields["active"] == [n for n in policy.names if n != JOINT]
        assert json.loads((path / "preprocessing.json").read_text())["action_fields"] == fields
        assert policy.action_fields == samples.action_fields
        changed = copy.deepcopy(policy.manifest)
        changed["action_fields"]["active"].reverse()
        with pytest.raises(ValueError, match="order"):
            ActionFields.restore(changed, component)
    actual = policy.execution_action(torch.zeros(1, width))
    assert actual.shape == (1, 18)
    assert actual[0, policy.names.index(JOINT)] == 5
    assert actual[0, j] == expected


def test_extra_fixed_fields_training_to_deployment(recording, tmp_path):
    from alohamini.learning.evaluate import checkpoint_dataset
    from alohamini.learning.statistics import sample_arguments, training_statistics
    from alohamini.learning.train_config import parse_training_args

    info_path = recording / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fixed_dimensions"] = config(**{JOINT: 5})
    info_path.write_text(json.dumps(info))
    cfg, _ = parse_training_args([
        "--policy.type=act", f"--dataset.root={recording}", "--run_name=fields",
        "--fixed-dimensions", "base", "arm_right", "lift_axis",
        "--dataset.episodes=[0]", "--dataset.eval_episodes=[1]",
    ])
    cfg["image_size"] = [32, 32]
    recipe = algorithm("act")
    options = model_options()
    args, episodes, _ = sample_arguments(cfg, recipe, options)
    samples = AlohaMiniDataset(**args, episodes=episodes)
    configure_action_fields(samples, recipe, options, cfg)
    assert samples.info["fixed_dimensions"] == info["fixed_dimensions"]
    assert samples.selection.feature["names"] == state_names(MODEL)[:7]
    assert samples.action_fields.targets[JOINT] == 5
    assert samples.action_fields.targets["x.vel"] == 0
    full_state = AlohaMiniDataset(**{**args, "exclude_fixed_state": False}, episodes=episodes)
    assert full_state.selection.feature["names"] == state_names(MODEL)
    assert full_state.extra_fixed == samples.extra_fixed
    vision = AlohaMiniDataset(**{**args, "state": "none"}, episodes=episodes)
    assert vision.selection is None and vision.extra_fixed == samples.extra_fixed
    lift = "lift_axis.height_mm"
    assert samples.action_fields.targets[lift] == pytest.approx(1.5)
    stats = training_statistics(recipe, samples, options, "act")["stats"]
    path = tmp_path / "fixed-checkpoint"
    save_checkpoint(path, recipe.build(options), stats, samples, training={"train_episodes": [0]})
    policy = NativePolicy(path, device="cpu", offline=True)
    assert policy.config.action_feature.shape == (7,)
    assert policy.action_fields == samples.action_fields
    assert policy.fixed_dimensions["targets"][lift] == pytest.approx(1.5)
    full = policy.execution_action(torch.zeros(2, 3, 7))
    assert full.shape == (2, 3, 18)
    assert (full[..., 7] == 5).all() and (full[..., 14:17] == 0).all()
    assert (full[..., 17] == 1.5).all()
    held_out = checkpoint_dataset(policy, recording, [1])
    assert held_out.selection.feature == samples.selection.feature
    restored = {}
    configure_action_fields(samples, recipe, restored, {"resume": True}, checkpoint=policy.manifest)
    assert restored["output_features"]["action"].shape == (7,)
    altered = copy.deepcopy(policy.manifest)
    altered["physical_action_summary"]["mean"][-1] += 1
    with pytest.raises(ValueError, match="differ from checkpoint"):
        configure_action_fields(samples, recipe, {}, {"resume": True}, checkpoint=altered)
    with pytest.raises(ValueError, match="Legacy"):
        configure_action_fields(samples, recipe, {}, cfg, checkpoint={})
    native_recipe = algorithm("pi0_fast")
    native_options = {}
    configure_action_fields(samples, native_recipe, native_options, cfg)
    native = samples.action_fields
    assert native.mode == "native" and native.active == tuple(range(7))
    assert native_options["output_features"]["action"].shape == (18,)
    assert native.targets == policy.action_fields.targets
    manifest = {**policy.manifest, "action_fields": native.manifest()}
    assert ActionFields.restore(manifest, native_recipe) == native
    configure_action_fields(samples, native_recipe, {}, {"resume": True}, checkpoint=manifest)
    changed = AlohaMiniDataset(**{**args, "fixed_dimensions": ["base"]}, episodes=episodes)
    with pytest.raises(ValueError, match="differ from checkpoint"):
        configure_action_fields(changed, recipe, {}, cfg, checkpoint=policy.manifest)


def test_selected_actions_train_and_deploy_with_independent_state(tmp_path):
    from alohamini.learning.statistics import sample_arguments, training_statistics
    from alohamini.learning.train_config import parse_training_args

    snapshot = Client(Clock()).state
    recording = tmp_path / "both"
    dataset = LocalDataset(
        recording, fps=30, task="pick", robot_metadata=snapshot.payload["_robot_metadata"]
    )
    for _ in range(2):
        add_episode(dataset, count=4)
        dataset.save_episode()
    dataset.close()
    cfg, _ = parse_training_args([
        "--policy.type=act", f"--dataset.root={recording}", "--run_name=left",
        "--action=arm_left", "--state=arm_left,lift_axis",
        "--dataset.episodes=[0]", "--dataset.eval_episodes=[1]",
    ])
    cfg["image_size"] = [32, 32]
    recipe, options = algorithm("act"), model_options()
    args, episodes, _ = sample_arguments(cfg, recipe, options)
    samples = AlohaMiniDataset(**args, episodes=episodes)
    configure_action_fields(samples, recipe, options, cfg)
    names = state_names(MODEL)
    assert samples.action_fields.active == tuple(range(7))
    assert samples.selection.feature["names"] == names[:7] + [names[-1]]
    assert samples.action_fields.targets == {}
    assert options["output_features"]["action"].shape == (7,)
    stats = training_statistics(recipe, samples, options, "act")["stats"]
    path = tmp_path / "selected-checkpoint"
    save_checkpoint(path, recipe.build(options), stats, samples, training={"train_episodes": [0]})
    policy = NativePolicy(path, device="cpu", offline=True)
    assert policy.action_fields == samples.action_fields
    assert len(stats["action"]["mean"]) == 7
    assert policy.processor.action(torch.zeros(2, 3, 7)).shape == (2, 3, 7)
    assert policy.predict(samples[0]).shape == (3, 7)
    with pytest.raises(ValueError, match="Unbound"):
        policy.execution_action(torch.zeros(2, 3, 7))
    configure_action_fields(samples, recipe, options, {}, checkpoint=policy.manifest)
    assert samples.action_fields == policy.action_fields
    with pytest.raises(ValueError, match="differ"):
        configure_action_fields(
            samples, recipe, options, {"action": "all"}, checkpoint=policy.manifest
        )
    with pytest.raises(ValueError, match="lift_axis.height_mm"):
        NativePolicy(path, device="cpu", fixed_current=["arm_right", "base"])
    live = NativePolicy(path, device="cpu", fixed_current=["arm_right", "lift_axis"],
                        fixed_dimensions=["base"])
    assert live.fixed_state_references == {}
    with pytest.raises(RuntimeError, match="preparation"):
        live.execution_action(torch.zeros(2, 3, 7))
    snapshot = Client(Clock()).state
    live.bind_fixed_current(snapshot, "client")
    full = live.execution_action(torch.zeros(2, 3, 7))
    assert (full[..., 14:17] == 0).all()
    assert (full[..., -1] == snapshot.payload[names[-1]]).all()

    from tests.datasets.test_dataset import jpeg

    snapshot.images["forward"] = jpeg()
    command = live.select_action(snapshot)
    chunk = live.predict_action_chunk(snapshot)
    assert list(command) == names and chunk.shape == (3, 18)
    for name in names[7:]:
        assert command[name] == pytest.approx(live.fixed_dimensions["targets"][name])
        assert (chunk[:, names.index(name)] == command[name]).all()


def test_external_actions_require_exact_names_and_follow_recorded_order():
    names = ["bend", "twist", "press"]
    source = dict(training_only=True, features={"action": {"names": names, "shape": [3]}})
    data = SimpleNamespace(input_features={}, output_features={}, info=source)
    configure_action_fields(data, algorithm("act"), {}, {"action": "press,bend"})
    assert data.action_fields.active == (0, 2)
    assert data.action_fields.unbound == ("twist",)
    with pytest.raises(ValueError, match="Unknown"):
        configure_action_fields(data, algorithm("act"), {}, {"action": "arm_left"})
    del source["features"]["action"]["names"]
    configure_action_fields(data, algorithm("act"), {}, {})
    assert data.action_fields is None
    with pytest.raises(ValueError, match="unique recorded"):
        configure_action_fields(data, algorithm("act"), {}, {"action": "bend"})


def test_action_fields_follow_declared_names_across_policy_layouts():
    names = state_names(MODEL)
    targets = dict.fromkeys(dimensions(["arm_right", "base", "lift_axis"], MODEL), 0)
    source = dict(
        robot_metadata={"robot_model": MODEL}, features={"action": {"names": names}},
        fixed_dimensions=config(**targets),
    )
    samples = SimpleNamespace(
        input_features={}, output_features={"action": SimpleNamespace(shape=(18,))}, info=source
    )
    for kind in ALGORITHMS:
        options = {}
        component = algorithm(kind)
        configure_action_fields(samples, component, options, {})
        fields = samples.action_fields
        assert fields.active == tuple(range(7))
        expected = 7 if fields.mode == "compact" else 18
        assert options["output_features"]["action"].shape == (expected,)
        assert samples.output_features["action"].shape == (18,)
        saved = dict(source_info=source, action_fields=fields.manifest())
        assert ActionFields.restore(saved, component) == fields
        # Every registration must deliberately choose a representation, including native losses.
        assert fields.mode in {"compact", "mask", "slots", "native"}, kind
        if fields.mode == "native":
            assert getattr(component, "action_field_mode", None) == "native", kind
        if kind in ("act", "diffusion", "intact", "openwam", "jam", "bspline"):
            assert fields.mode == "compact"
        elif kind in ("pi05", "am_act", "smolvla", "lingbot_vla_v2"):
            assert fields.mode == "mask"
        elif kind in ("wall_oss_05", "lingbot_va", "g05"):
            assert fields.mode == "slots"
    with pytest.raises(ValueError, match="must declare"):
        configure_action_fields(samples, SimpleNamespace(), {}, {})
    configure_action_fields(
        samples, algorithm("longwam"), {"reinitialize_embodiment_heads": True}, {}
    )
    assert samples.action_fields.mode == "compact"
    configure_action_fields(samples, algorithm("openwam"), {"action_representation": "alpha80"}, {})
    assert samples.action_fields.mode == "slots"
    configure_action_fields(samples, algorithm("vla_jepa"), {"base_weights_mode": "policy"}, {})
    assert samples.action_fields.mode == "native"
    source.pop("fixed_dimensions")
    for kind, mode in (("act", "compact"), ("smolvla", "mask"), ("g05", "slots")):
        configure_action_fields(samples, algorithm(kind), {}, {"action": "lift_axis,arm_left"})
        assert samples.action_fields.mode == mode
        assert samples.action_fields.active == (*range(7), 17)
        assert samples.action_fields.fixed == tuple(range(7, 17))
    with pytest.raises(ValueError, match="native"):
        configure_action_fields(samples, algorithm("pi0_fast"), {}, {"action": "arm_left"})
    source["fixed_dimensions"] = config(**dict.fromkeys(names, 0))
    with pytest.raises(ValueError, match="non-fixed"):
        configure_action_fields(samples, algorithm("act"), {}, {})


def test_fixed_selection_is_named_and_physical_metrics_ignore_only_declared_fields():
    from alohamini.learning.train import _offline_evaluate_chunks

    names = ["y.vel", JOINT, "x.vel", "lift_axis.height_mm", "theta.vel"]
    info = dict(
        robot_metadata={"robot_model": MODEL}, features={"action": {"names": names}},
        fixed_dimensions=config(**{"x.vel": 0}),
    )
    extra = additional_fixed_fields(info, ["base,y.vel", "base"])
    assert extra == ("y.vel", "theta.vel")
    raw_info = {**info, "fixed_dimensions": None}
    assert additional_fixed_fields(raw_info, [JOINT, "base"]) == (
        "y.vel", JOINT, "x.vel", "theta.vel"
    )
    with pytest.raises(ValueError, match="absent"):
        additional_fixed_fields(info, ["arm_right"])
    with pytest.raises(ValueError, match="metadata"):
        additional_fixed_fields({**info, "training_only": True}, ["base"])
    summary = summarize(np.zeros((2, len(names))), names)
    fields = ActionFields.from_source(info, "compact", extra, summary)
    assert fields.active == (1, 3)
    batch = {
        "action": torch.zeros(1, 2, 5),
        "action_is_pad": torch.tensor([[False, True]]),
    }
    pred = torch.tensor([[[-2., 3.], [1., 1.]]])
    result = _offline_evaluate_chunks(
        SimpleNamespace(delta_indices={"action": [0, 1]}), lambda _: pred, names,
        action_fields=fields, batch_size=1,
        loader=torch.utils.data.DataLoader([batch], batch_size=None),
    )
    assert result["mae_by_action"] == {JOINT: 2.0, "lift_axis.height_mm": 3.0}
    assert result["valid_action_steps"] == 1
    assert result["prediction_std_by_action"] == {JOINT: 0.0, "lift_axis.height_mm": 0.0}
    batch["action_is_pad"].zero_()
    batch["action"][0, 1, 1] = 8
    result = _offline_evaluate_chunks(
        SimpleNamespace(delta_indices={"action": [0, 1]}), lambda _: pred,
        names, action_fields=fields, batch_size=1,
        loader=torch.utils.data.DataLoader([batch], batch_size=None),
    )
    assert result["target_std_by_action"][JOINT] == 4.0
    assert result["prediction_std_by_action"][JOINT] == 1.5


def test_legacy_override_separates_action_and_state_means_and_preserves_input(recording):
    samples = AlohaMiniDataset(
        recording, episodes=[0], chunk_size=3, image_size=(32, 32), state=StateSelection.DEFAULT
    )
    policy = NativePolicy.__new__(NativePolicy)
    policy.robot_metadata = samples.info["robot_metadata"]
    policy.names = state_names(MODEL)
    policy.selection = samples.selection
    policy.manifest = dict(
        source_info=samples.info,
        table_sha256=samples.table_sha256,
        training=dict(dataset=str(recording), train_episodes=[0]),
        stats={"observation.state": {"mean": list(range(18))}},
    )
    configure(policy, [JOINT, "base"])
    index = policy.names.index(JOINT)
    assert policy.fixed_dimensions["targets"][JOINT] == 1.5  # Episode 0 only.
    assert policy.fixed_state_references[index] == index
    assert policy.fixed_dimensions["targets"]["x.vel"] == 0
    raw = {"observation.state": torch.full((18,), 777.0)}
    adjusted = policy.fixed_input(raw)
    assert raw["observation.state"][index] == 777
    assert adjusted["observation.state"][index] == index
    assert adjusted["observation.state"][0] == 777
    with (recording / next(iter(samples.table_sha256))).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        dataset_summary(policy.manifest)


def test_embedded_summary_works_without_original_dataset():
    names = state_names(MODEL)
    summary = summarize(np.full((2, 18), 3.0), names)
    policy = SimpleNamespace(
        robot_metadata={"robot_model": MODEL},
        names=names,
        selection=None,
        manifest={"source_info": {}, "physical_action_summary": summary},
    )
    configure(policy, ["arm_left", "lift_axis", "base"])
    assert policy.fixed_dimensions["targets"]["lift_axis.height_mm"] == 3
    assert policy.fixed_dimensions["targets"]["x.vel"] == 0


def test_record_loop_overrides_leader_and_keyboard_after_preparation(hardware, monkeypatch):
    from alohamini.apps.recording import record_loop

    clock, client, _ = hardware
    monkeypatch.setattr("time.perf_counter", lambda: clock.now)
    monkeypatch.setattr("alohamini.apps.recording.stop_owned_robot", Mock())
    client.state.payload["_robot_metadata"]["cameras"] = []
    client.state.payload["_host_timing"] = {}
    client.set_recording_cameras = Mock()
    client.read_recording = lambda **kwargs: client.read()
    keyboard = Mock(events=dict(exit_early=False, rerecord_episode=False, stop_recording=False))
    keyboard.read.return_value = {"w"}
    leader = Mock()
    leader.read.return_value = {n: 20.0 for n in state_names(MODEL) if n.endswith(".pos")}
    record_loop(
        client,
        MODEL,
        leader,
        keyboard,
        fps=30,
        duration_s=0.1,
        metadata=client.state.payload["_robot_metadata"],
        fixed_dimensions=config(**{JOINT: 0, "x.vel": 0}),
    )
    assert leader.read.call_count > 0
    for _, action, _ in client.sent:
        assert action[JOINT] == 0
        assert action["x.vel"] == 0
    assert client.sent[-1][1]["arm_left_shoulder_pan.pos"] == 20
    assert client.state.payload["arm_left_shoulder_pan.pos"] == 0


def test_evaluator_prepares_before_policy_and_enforces_fixed_targets(hardware, monkeypatch):
    from tests.inference.test_evaluation import EvaluationClient

    clock, _, _ = hardware
    client = EvaluationClient(clock)
    monkeypatch.setattr("alohamini.apps.evaluation.stop_owned_robot", Mock())
    policy = Mock()
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.fixed_dimensions = config(**{JOINT: 0})
    seen = []

    def select(snapshot):
        seen.append(clock.now)
        return {**{n: snapshot.payload[n] for n in state_names(MODEL)}, JOINT: 40}

    policy.select_action.side_effect = select
    assert run_evaluation(client, policy, MODEL, duration_s=0.1) >= 2
    assert seen[0] >= 0.5
    assert all(action[JOINT] == 0 for _, action, _ in client.sent)


@pytest.mark.parametrize(
    "mode", ["ready", "cold", "unconfirmed", "takeover", "moved", "wake", "retry", "missing"]
)
def test_fixed_evaluation_waits_in_idle_until_a_fresh_first_action(hardware, monkeypatch, mode):
    from alohamini.protocol import IDLE_LEASE
    from tests.inference.test_evaluation import EvaluationClient

    clock, _, _ = hardware
    client = EvaluationClient(clock)
    monkeypatch.setattr("alohamini.apps.evaluation.stop_owned_robot", Mock())
    status = client.state.payload["_safety"]
    status.update(supports_idle_lease=True, command_watchdog_timeout_s=2.0)
    if mode in ("wake", "missing"):
        client.state.payload["_robot_metadata"]["cameras"] = ["forward"]
        client.state.images["forward"] = b"frame"
    policy = Mock()
    policy.robot_metadata = copy.deepcopy(client.state.payload["_robot_metadata"])
    policy.fixed_dimensions = config(**{JOINT: 0})
    idle = {IDLE_LEASE: 1}
    selected = []
    confirmations = []
    read = client.read

    def feedback(**kwargs):
        result = read(**kwargs)
        if client.sent and client.sent[-1][1] == idle:
            status = result.payload["_safety"]
            if mode != "unconfirmed":
                status.update(phase="ready", target_source="idle")
            if selected and mode == "takeover":
                status["control_owner"] = "another-client"
            if selected and mode == "moved":
                result.payload[JOINT] = 25
            if selected:
                confirmations.append(clock.now)
                if mode == "missing" or (len(confirmations) == 1 and mode == "wake"):
                    result.images.clear()
                if len(confirmations) == 1 and mode == "retry":
                    from alohamini.errors import ResponseTimeoutError

                    raise ResponseTimeoutError("missing fresh confirmation")
            if mode == "cold" and clock.now - client.sent[-1][0] >= 2:
                status.update(control_owner=None, control_epoch=1, command={})
        return result

    def select(snapshot):
        if not selected:
            assert client.sent[-1][1] == idle
            assert snapshot.payload["_safety"]["phase"] == "ready"
        selected.append(clock.now)
        if len(selected) == 1:
            clock.sleep(2.55 if mode == "cold" else 0.05)
        return {
            **{n: snapshot.payload[n] for n in state_names(MODEL)},
            "arm_left_shoulder_pan.pos": len(selected),
        }

    client.read = feedback
    policy.select_action.side_effect = select
    if mode == "missing":
        with pytest.raises(ValueError, match="Missing policy camera: forward"):
            run_evaluation(client, policy, MODEL, duration_s=2.0)
        assert len(selected) == 1
        assert client.sent[-1][1] == idle
    elif mode in ("unconfirmed", "takeover", "moved"):
        with pytest.raises(
            (RuntimeError, TimeoutError), match="idle|control ownership|Fixed target"
        ):
            run_evaluation(client, policy, MODEL, duration_s=0.25)
        assert len(selected) == (0 if mode == "unconfirmed" else 1)
        assert client.sent[-1][1] == idle
    else:
        count = run_evaluation(client, policy, MODEL, duration_s=2.9 if mode == "cold" else 0.25)
        assert count > 1
        commands = [action for _, action, _ in client.sent]
        first = commands.index(idle) + 1
        expected = 2 if mode in ("cold", "retry") else 1
        assert commands[first]["arm_left_shoulder_pan.pos"] == expected
        if mode == "wake":
            assert client.sent[first][0] == confirmations[1]
        assert len(commands[first:]) == count
        assert client.sent[first][2].control_epoch == (1 if mode == "cold" else 0)


def test_no_leader_connection_when_both_arms_fixed():
    from alohamini.hardware.leader import BimanualLeader

    with BimanualLeader(MODEL, active_sides=()) as leader:
        assert leader.read({}) == {}


def test_cli_fixed_options_reach_checkpoint(tmp_path, monkeypatch):
    from alohamini.cli import main

    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "policy.json").write_text("{}")
    constructor = Mock(return_value=SimpleNamespace(fps=30))
    monkeypatch.setattr("alohamini.learning.policy.NativePolicy", constructor)
    monkeypatch.setattr(
        "alohamini.apps.evaluation.evaluate", lambda **opts: opts["policy_factory"]()
    )
    assert (
        main(
            [
                "evaluate",
                "--host",
                "test-only",
                "--robot_model",
                MODEL,
                "--policy.path",
                str(path),
                "--fixed-dimensions",
                "arm_left",
                "lift_axis",
                "--fixed-dataset",
                str(tmp_path / "dataset"),
            ]
        )
        == 0
    )
    assert constructor.call_args.kwargs["fixed_dimensions"] == ["arm_left", "lift_axis"]
    assert constructor.call_args.kwargs["fixed_dataset"] == str(tmp_path / "dataset")


def test_fixed_capture_and_restore_handle_one_tick_homed_lift_bounce(hardware):
    _, client, _ = hardware
    client.state.payload["lift_axis.height_mm"] = -131.0 / 4096.0
    captured = capture(client.state, ["lift_axis.height_mm"])
    assert captured["targets"]["lift_axis.height_mm"] == 0.0

    # Restoring an unrelated arm joint still works while live lift rests at -1 tick.
    arm_only = config(**{JOINT: client.state.payload[JOINT]})
    restore(client, MODEL, arm_only, timeout_s=5.0)
    assert client.sent[-1][1]["lift_axis.height_mm"] == 0.0

    # Genuine overrun beyond tolerance is still rejected.
    client.state.payload["lift_axis.height_mm"] = -5.0
    with pytest.raises(ValueError, match="lift"):
        capture(client.state, ["lift_axis.height_mm"])
