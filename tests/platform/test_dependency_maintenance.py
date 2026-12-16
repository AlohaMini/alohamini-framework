"""Dependency proposals preserve deployment constraints and executable lock integrity."""

import shutil
from datetime import UTC, datetime, timedelta

import pytest
from packaging.version import Version

from env.dependencies import (
    ROOT,
    check,
    compile_lock,
    declared,
    dependency_group,
    exact_version,
    latest_release,
    pc_input,
    policy,
    propose,
    refresh,
    requirements,
)


@pytest.fixture
def manifests(tmp_path):
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    shutil.copytree(ROOT / "env", tmp_path / "env", ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_nested_extras_cover_native_algorithms_and_keep_host_light():
    pc = declared(ROOT, policy(ROOT)["pc_extras"])
    assert {"torch", "transformers", "timm", "ftfy", "protobuf", "pyyaml"} <= pc.keys()
    depth = declared(ROOT, ["depth"])
    assert {"mmcv", "torch", "timm", "opencv-python-headless"} <= depth.keys()
    assert "mmcv" not in pc and "transformers" not in depth
    assert set(declared(ROOT, ["host"])) == {
        "numpy",
        "opencv-python-headless",
        "pyzmq",
        "pyserial",
        "feetech-servo-sdk",
        "zeroconf",
        "ifaddr",
    }


def test_deployment_manifests_match_their_roles():
    check(ROOT)
    assert (ROOT / "environment.yml").read_text().splitlines()[0] == "name: alohamini"
    assert (ROOT / "env/host.yml").read_text().splitlines()[0] == "name: alohamini_host"
    pc = requirements(ROOT / "env/pc-linux-64.lock")
    assert not {"lerobot", "datasets", "rclpy"} & pc.keys()
    pc_packages = {
        "accelerate", "av", "huggingface-hub", "num2words", "pandas", "pyarrow",
        "pynput", "rerun-sdk", "sentencepiece", "torchcodec", "torchvision",
    }
    assert pc_packages <= pc.keys()
    for arch in ("linux-64", "linux-aarch64"):
        host = requirements(ROOT / f"env/host-{arch}.lock")
        assert host.keys() == declared(ROOT, ["host"]).keys()


def test_embodichain_install_verifies_inputs_and_preserves_physics(tmp_path):
    import tarfile

    import tomllib

    from simulation.embodichain import install

    root = tmp_path / f"EmbodiChain-{install.REVISION}"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\ndependencies=["lerobot[training]==0.6.1", "torch>=2.11,<2.12", '
        '"torchvision>=0.26,<0.27", "torchcodec>=0.11.1,<0.12", "dexsim_engine==0.7.0rc1"]'
    )
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(root, arcname=root.name)
    destination = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA-256"):
        install._download(destination, archive.as_uri(), "0" * 64)
    assert not destination.exists()
    install._download(destination, archive.as_uri(), install.file_sha256(archive))
    source = install._prepare_source(destination, tmp_path / "build")
    dependencies = tomllib.loads((source / "pyproject.toml").read_text())["project"]["dependencies"]
    assert "dexsim_engine==0.7.0rc1" in dependencies
    assert "lerobot[training]==0.7.1" in dependencies
    assert {"torch==2.15.0", "torchvision==0.29.2", "torchcodec==0.17.0"} <= set(dependencies)
    adapter = tomllib.loads((ROOT / "simulation/embodichain/pyproject.toml").read_text())
    version = (source / "VERSION").read_text().strip()
    assert f"embodichain=={version}" in adapter["project"]["dependencies"]


def test_project_pin_change_requires_lock_regeneration(manifests):
    path = manifests / "pyproject.toml"
    old = exact_version(requirements(manifests / "env/pc-linux-64.lock")["transformers"][0])
    version = Version(old)
    new = f"{version.major}.{version.minor + 1}.0"
    path.write_text(path.read_text().replace(f"transformers=={old}", f"transformers=={new}"))
    with pytest.raises(ValueError, match="stale"):
        check(manifests)
    (manifests / "env/pc-linux-64.in").write_text(pc_input(manifests))
    for name, system, machine in (
        ("linux-aarch64", "Linux", "aarch64"),
        ("win-64", "Windows", "AMD64"),
    ):
        (manifests / f"env/pc-{name}.in").write_text(
            pc_input(manifests, system=system, architecture=machine)
        )
    with pytest.raises(ValueError, match="violates project"):
        check(manifests)


def test_pin_cannot_override_project_range(manifests):
    path = manifests / "env/dependencies.toml"
    old = exact_version(requirements(manifests / "env/pc-linux-64.lock")["torch"][0])
    path.write_text(path.read_text().replace(f"torch=={old}", "torch==99999.0.0"))
    with pytest.raises(ValueError, match="violates project"):
        pc_input(manifests)


def test_lock_requires_hashes(manifests):
    path = manifests / "env/hardware.lock"
    path.write_text("pyserial==3.5\nfeetech-servo-sdk==1.0.0\n")
    with pytest.raises(ValueError, match="Missing SHA256"):
        check(manifests)


def test_lock_includes_reject_conflicts_and_cycles(tmp_path):
    child = tmp_path / "child.lock"
    root = tmp_path / "root.lock"
    child.write_text("example==1\n")
    root.write_text("-r child.lock\nexample==2\n")
    with pytest.raises(ValueError, match="Conflicting"):
        requirements(root)
    child.write_text("-r root.lock\n")
    with pytest.raises(ValueError, match="Recursive"):
        requirements(root)


def release(date, **kwargs):
    return [{"upload_time_iso_8601": date.isoformat(), "requires_python": ">=3.10", **kwargs}]


def test_candidate_excludes_yanked_fresh_prerelease_major_and_incompatible_python():
    cutoff = datetime(2026, 10, 25, tzinfo=UTC)
    old = cutoff - timedelta(days=10)
    data = {
        "releases": {
            "5.1.0": release(old),
            "5.2.0": release(old),
            "5.3.0": release(old, yanked=True),
            "5.4.0": release(cutoff + timedelta(days=1)),
            "5.5.0rc1": release(old),
            "6.0.0": release(old),
            "5.6.0": release(old, requires_python=">=3.13"),
            "5.7.0": [],
            "not-a-version": release(old),
        }
    }
    assert latest_release(data, "5.0.0", "3.12.0", cutoff) == "5.2.0"


def test_groups_do_not_move_hardware_or_compute_into_models():
    groups = policy(ROOT)["groups"]
    assert dependency_group("transformers", groups) == "models"
    assert dependency_group("nvidia-cudnn-cu13", groups) == "compute"
    assert dependency_group("numpy", groups) == "host"
    assert dependency_group("pyarrow", groups) == "tools"


def test_proposal_updates_matching_group_only_and_all_shared_declarations(manifests):
    before = (manifests / "pyproject.toml").read_text()
    old = exact_version(
        requirements(manifests / "env/pc-linux-64.lock")["opencv-python-headless"][0]
    )
    version = Version(old)
    new = f"{version.major}.{version.minor + 1}.0.1"

    def fetch(name):
        version = new if name == "opencv-python-headless" else "0.0.0"
        return {"releases": {version: release(datetime(2020, 1, 1, tzinfo=UTC))}}

    changes = propose(manifests, "host", fetch=fetch)
    after = (manifests / "pyproject.toml").read_text()
    assert changes == [{"package": "opencv-python-headless", "old": old, "new": new}]
    assert after == before.replace(
        f"opencv-python-headless=={old}", f"opencv-python-headless=={new}"
    )


def test_failed_resolution_restores_all_dependency_files(manifests, monkeypatch):
    paths = [manifests / "pyproject.toml", *sorted((manifests / "env").glob("*"))]
    before = {p: p.read_bytes() for p in paths if p.is_file()}

    def fail(*args, **kwargs):
        (manifests / "env/pc-linux-64.lock").write_text("incomplete")
        raise RuntimeError("resolver failed")

    monkeypatch.setattr("env.dependencies.compile_lock", fail)
    with pytest.raises(RuntimeError, match="resolver failed"):
        refresh(manifests)
    assert before == {p: p.read_bytes() for p in before}


def test_transitive_candidates_cannot_cross_the_existing_major(manifests, monkeypatch):
    from packaging.requirements import Requirement

    old = Version(
        exact_version(requirements(manifests / "env/pc-linux-64.lock")["huggingface-hub"][0])
    )

    def resolve(command, **kwargs):
        from pathlib import Path

        path = Path(command[command.index("--constraint") + 1])
        bounds = {
            req.name: req.specifier for req in map(Requirement, path.read_text().splitlines())
        }
        assert str(old) in bounds["huggingface-hub"]
        assert f"{old.major + 1}.0.0" not in bounds["huggingface-hub"]
        assert "0.0.1" not in bounds["huggingface-hub"]
        torch_version = exact_version(
            requirements(manifests / "env/pc-linux-64.lock")["torch"][0]
        )
        assert str(bounds["torch"]) == f"=={torch_version}"
        assert command[command.index("--prerelease") + 1] == "disallow"

    monkeypatch.setattr("env.dependencies.subprocess.run", resolve)
    compile_lock(
        manifests,
        manifests / "env/pc-linux-64.in",
        manifests / "env/pc-linux-64.lock",
        group="models",
    )


def pip_formats(path):
    import shlex

    from pip._internal.req.req_file import build_parser

    parser = build_parser()
    values = parser.get_default_values()
    for line in path.read_text().splitlines():
        if line.startswith("--"):
            values, _ = parser.parse_args(shlex.split(line), values=values)
    return values.format_control


def test_lock_generation_preserves_pip_source_exceptions(manifests, monkeypatch):
    output = manifests / "env/pc-linux-64.lock"

    def resolve(*args, **kwargs):
        output.write_text(
            "--no-binary docopt\n--only-binary :all:\n--no-binary docopt\n\n"
            "docopt==0.6.2 --hash=sha256:abc\n"
        )

    monkeypatch.setattr("env.dependencies.subprocess.run", resolve)
    compile_lock(manifests, manifests / "env/pc-linux-64.in", output)
    control = pip_formats(output)
    assert control.get_allowed_formats("docopt") == frozenset({"source"})
    assert control.get_allowed_formats("torch") == frozenset({"binary"})
    assert output.read_text().count("--no-binary docopt") == 1
    assert exact_version(requirements(output)["docopt"][0]) == "0.6.2"


def test_pc_lock_allows_only_declared_source_builds_with_pip():
    control = pip_formats(ROOT / "env/pc-linux-64.lock")
    for name in ("docopt", "evdev", "feetech-servo-sdk"):
        assert control.get_allowed_formats(name) == frozenset({"source"})
    assert control.get_allowed_formats("torch") == frozenset({"binary"})


@pytest.mark.parametrize(
    "selected,processes,error",
    [
        ("0", "", ValueError),
        ("0,0", "", ValueError),
        ("0,2", "", ValueError),
        ("0,1", "GPU-a, 1234\n", RuntimeError),
    ],
)
def test_gpu_validation_rejects_invalid_or_occupied_devices(selected, processes, error):
    from env.gpu_preflight import validate_devices

    with pytest.raises(error):
        validate_devices(selected, "0, GPU-a\n1, GPU-b\n", processes)


def test_gpu_validation_ignores_jobs_on_unselected_devices():
    from env.gpu_preflight import validate_devices

    validate_devices("0,1", "0, GPU-a\n1, GPU-b\n2, GPU-c\n", "GPU-c, 1234\n")


def test_ci_summary_reports_nested_suites_without_double_counting(tmp_path):
    from env.ci_summary import summary

    path = tmp_path / "results.xml"
    path.write_text(
        '<testsuites><testsuite tests="4"><testcase name="pass" />'
        '<testcase classname="model" name="forward"><failure message="bad" /></testcase>'
        '<testcase name="skip"><skipped /></testcase>'
        '<testcase name="error"><error /></testcase></testsuite></testsuites>'
    )
    report = summary(path)
    assert "1 passed, 2 failed, 1 skipped" in report
    assert "model::forward" in report and "::error" in report
    assert "passed" not in summary(tmp_path / "missing.xml")
