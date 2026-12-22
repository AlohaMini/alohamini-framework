import json
import uuid
from unittest.mock import Mock

import pytest

from alohamini.apps import network
from alohamini.cli import main

MARKER = str(
    uuid.uuid5(
        uuid.NAMESPACE_URL, "https://github.com/AlohaMini/alohamini-framework/alohamini-wired-eth0"
    )
)
DEVICES = "eth0:ethernet:connected\nwlan0:wifi:connected\n"


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(network.sys, "platform", "linux")
    monkeypatch.setattr(network.shutil, "which", lambda name: name)
    command = Mock()
    monkeypatch.setattr(network, "_run", command)
    return command


def test_wired_preview_outputs_local_and_peer_without_writes(run, capsys):
    run.side_effect = [DEVICES, "[]"]
    assert main(["network", "wired", "--role", "pi", "--dry-run"]) == 0
    assert "local 192.168.40.4/24 | peer 192.168.40.6" in capsys.readouterr().out
    assert run.call_count == 2
    assert all(not call.kwargs for call in run.call_args_list)


def test_wired_overlapping_wifi_subnet_never_changes_profiles(run, capsys):
    run.side_effect = [
        DEVICES,
        json.dumps(
            [
                {
                    "ifname": "wlan0",
                    "addr_info": [{"family": "inet", "local": "192.168.40.1", "prefixlen": 24}],
                },
            ]
        ),
    ]
    assert main(["network", "wired", "--role", "pc"]) == 1
    assert "overlaps IPv4 addresses on wlan0" in capsys.readouterr().err
    assert run.call_count == 2


def test_wired_multiple_connected_ethernet_interfaces_require_selection(run, capsys):
    run.side_effect = [DEVICES + "eth1:ethernet:connected\n", "on\n", "on\n"]
    assert main(["network", "wired", "--role", "pc"]) == 1
    assert "--interface: eth0, eth1" in capsys.readouterr().err
    assert run.call_count == 3


def test_wired_applies_only_the_named_profile_and_reuses_it_on_repeat(run):
    argv = [
        "network",
        "wired",
        "--role",
        "pc",
        "--interface",
        "eth0",
        "--subnet",
        "192.168.54.0/24",
    ]
    profile_id = str(uuid.uuid4())
    row = f"{profile_id}:alohamini-wired-eth0\n"
    marker = MARKER
    run.side_effect = [DEVICES, "[]", "on\n", "other:other\n", "", row, marker, "", ""]
    assert main(argv) == 0
    add, activate, persist = [
        call.args for call in run.call_args_list if call.kwargs.get("privileged")
    ]
    assert add[:9] == (
        "nmcli",
        "connection",
        "add",
        "type",
        "ethernet",
        "ifname",
        "eth0",
        "con-name",
        "alohamini-wired-eth0",
    )
    assert "connection.uuid" not in add
    index = add.index("connection.stable-id")
    assert add[index + 1] == marker
    assert add[index + 2 : index + 4] == ("connection.autoconnect", "no")
    assert activate == (
        "nmcli",
        "--wait",
        "15",
        "connection",
        "up",
        "uuid",
        profile_id,
        "ifname",
        "eth0",
    )
    assert persist == (
        "nmcli",
        "connection",
        "modify",
        "uuid",
        profile_id,
        "connection.autoconnect",
        "yes",
    )

    run.reset_mock()
    run.side_effect = [
        DEVICES,
        json.dumps(
            [
                {
                    "ifname": "eth0",
                    "addr_info": [{"family": "inet", "local": "192.168.54.6", "prefixlen": 24}],
                }
            ]
        ),
        "on\n",
        row,
        marker,
        "802-3-ethernet\neth0\nyes\n999\nmanual\n192.168.54.6/24\n\n\n\nyes\ndisabled\n",
        f"{profile_id}:eth0\n",
    ]
    assert main(argv) == 0
    assert all(not call.kwargs for call in run.call_args_list)


def test_failed_activation_does_not_enable_autoconnect(run, capsys):
    run.side_effect = [
        DEVICES,
        "[]",
        "on\n",
        "",
        "",
        "new:alohamini-wired-eth0\n",
        MARKER,
        RuntimeError("activation failed"),
    ]
    assert main(["network", "wired", "--role", "pc"]) == 1
    assert "activation failed" in capsys.readouterr().err
    assert run.call_count == 8


def test_pi_updates_legacy_profile_without_changing_uuid(run):
    run.side_effect = [
        DEVICES,
        "[]",
        "on\n",
        f"{MARKER}:alohamini-wired-eth0\n",
        "802-3-ethernet\neth0\nyes\n999\nmanual\n192.168.54.4/24\n\n\n\nyes\ndisabled\n",
        "",
        "",
    ]
    assert main(["network", "wired", "--role", "pi"]) == 0
    modify, up = [call.args for call in run.call_args_list if call.kwargs.get("privileged")]
    assert modify[2:5] == ("modify", "uuid", MARKER)
    assert "192.168.40.4/24" in modify and "connection.uuid" not in modify
    assert MARKER in up


@pytest.mark.parametrize("rows", [1, 2])
def test_unrelated_or_ambiguous_profile_is_never_modified(run, rows):
    run.side_effect = [
        DEVICES,
        "[]",
        "on\n",
        "".join(f"{i}:alohamini-wired-eth0\n" for i in range(rows)),
        "",
    ]
    assert main(["network", "wired", "--role", "pc"]) == 1
    assert all(not call.kwargs for call in run.call_args_list)
