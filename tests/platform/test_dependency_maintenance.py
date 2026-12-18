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


def test_embodichain_install_verifies_inputs_and_preserves_physics(tmp_path, monkeypatch):
    import json
    import runpy
    import sys
    import tarfile
    from types import SimpleNamespace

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
    assert (source / "pyproject.toml").read_bytes() == (root / "pyproject.toml").read_bytes()
    assert (source / "VERSION").read_text().strip() == install.SDK_VERSION
    adapter = ROOT / "simulation/embodichain"
    project = tomllib.loads((adapter / "pyproject.toml").read_text())["project"]
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "pc"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(install, "WorkspacePaths", lambda: SimpleNamespace(root=tmp_path / "data"))
    monkeypatch.setattr(
        install, "_download", lambda path, *_: archive if path.suffix == ".gz" else path
    )
    directory = install.sdk_path()
    assert directory.is_relative_to(sys.prefix)
    installed = {}

    def distribution(name):
        if name not in installed:
            raise install.metadata.PackageNotFoundError(name)
        return installed[name]

    def run(command, *, check):
        assert command[0] == sys.executable and "--no-deps" in command and check
        if "-e" in command:
            assert command[-1] == adapter
            origin = {"url": adapter.as_uri(), "dir_info": {"editable": True}}
            installed[project["name"]] = SimpleNamespace(
                version=project["version"], read_text=lambda _: json.dumps(origin)
            )
            return
        target = command[command.index("--target") + 1]
        assert target.is_relative_to(sys.prefix) and command[-1].name == install.ENGINE
        for name, module, version in (
            ("embodichain", "embodichain", install.SDK_VERSION),
            ("dexsim-engine", "dexsim", install.ENGINE_VERSION),
        ):
            (target / module).mkdir(parents=True)
            (target / module / "__init__.py").touch()
            info = target / f"{module}-{version}.dist-info"
            info.mkdir()
            (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")

    monkeypatch.setattr(install.metadata, "distribution", distribution)
    monkeypatch.setattr(install.subprocess, "run", run)
    assert {row["package"] for row in install.missing_components()} == {
        "embodichain",
        "dexsim-engine",
        project["name"],
    }
    install.install()
    assert install.missing_components() == []
    assert str(directory) not in sys.path
    for _ in range(2):
        runpy.run_path(str(adapter / "alohamini_embodichain/__init__.py"))
    assert sys.path.count(str(directory)) == 1
    monkeypatch.setattr(install.subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="Incomplete"):
        install._install_sdk(directory)
    assert install.missing_components() == []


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


def test_simulation_lock_extends_the_pc_without_replacing_shared_packages(manifests, monkeypatch):
    from pathlib import Path

    from env import dependencies

    lock = manifests / "env/pc-simulation-linux-64.lock"
    lock.unlink(missing_ok=True)
    check(manifests)
    manifest = manifests / "simulation/embodichain/pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        '[project]\nname="sim"\ndependencies=["alohamini-platform[simulation]", '
        '"numpy>=2", "sim-driver[viewer]==1", "other; sys_platform == \'win32\'"]\n'
    )
    with pytest.raises(ValueError, match="pc-simulation-linux-64.lock"):
        check(manifests)

    base = manifests / "env/pc-linux-64.lock"
    original = base.read_bytes()
    driver = "sim-driver==1"
    shared = requirements(base)["numpy"][1]

    def resolve(command, **kwargs):
        source = Path(command[3])
        output = Path(command[command.index("--output-file") + 1])
        if output.name != lock.name:
            assert "sim-driver" not in source.read_text()
            if output.name.startswith("linux-"):
                host = requirements(manifests / "env" / f"host-{output.name}")
                output.write_text("\n".join(line for _, line in host.values()) + "\n")
            elif output in (base, manifests / "ci.lock"):
                output.write_bytes(original)
            return
        assert command[command.index("--constraint") + 1] == str(base)
        assert command[command.index("--python-platform") + 1] == "x86_64-manylinux_2_31"
        assert source.read_text().splitlines() == ["numpy>=2", "sim-driver[viewer]==1"]
        if lock.exists():
            assert requirements(output) == requirements(lock)
        output.write_text(f"--only-binary :all:\n{shared}\n{driver}\n")

    monkeypatch.setattr(dependencies.subprocess, "run", resolve)
    root = ["--root", str(manifests)]
    dependencies.main(["ci-lock", *root, "--output", str(manifests / "ci.lock")])
    with pytest.raises(ValueError, match="Missing SHA256"):
        dependencies.main(["refresh", *root])
    assert not lock.exists()
    driver += " --hash=sha256:" + "a" * 64
    dependencies.main(["refresh", *root])
    first = lock.read_bytes()
    dependencies.refresh_simulation(manifests)
    assert lock.read_bytes() == first and base.read_bytes() == original
    assert set(requirements(lock)) == {"sim-driver"}
    dependencies.main(["check", *root])

    lock.write_text(f"{driver}\n{shared}\n")
    with pytest.raises(ValueError, match="duplicate.*numpy"):
        check(manifests)
    lock.write_text(driver)
    manifest.write_text(manifest.read_text().replace("numpy>=2", "numpy>=100"))
    with pytest.raises(ValueError, match="numpy.*violates project"):
        check(manifests)


def test_windows_lock_refresh_resolves_both_backends_before_publication(manifests, monkeypatch):
    from env import dependencies

    outputs = {path: path.read_bytes() for path in (manifests / "env").glob("*win-64*")}
    resolved = []
    fail_cuda = True

    def resolve(root, source, output, *, architecture, torch_backend=None, **kwargs):
        assert architecture == "win-64"
        resolved.append((output.name, torch_backend))
        if torch_backend == "cu132" and fail_cuda:
            raise RuntimeError("CUDA resolution failed")
        # The resolver replaces its version preferences with a fresh lock.
        lines = (
            line for line in output.read_text().splitlines()
            if not line.startswith("--extra-index-url")
        )
        output.write_text("\n".join(lines) + "\n")

    monkeypatch.setattr(dependencies, "compile_lock", resolve)
    with pytest.raises(RuntimeError, match="CUDA resolution failed"):
        dependencies.main(["windows-lock", "--root", str(manifests)])
    assert all(path.read_bytes() == data for path, data in outputs.items())
    resolved.clear()
    fail_cuda = False
    dependencies.main(["windows-lock", "--root", str(manifests)])
    assert resolved == [
        ("pc-win-64.lock", "cpu"),
        ("pc-win-64-cuda.lock", "cu132"),
        ("recording-win-64.lock", None),
    ]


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
