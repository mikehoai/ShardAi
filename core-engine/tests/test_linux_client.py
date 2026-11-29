"""Comprehensive tests for Linux/Ubuntu headless client support and CLI parity (Issue #32)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
from typing import Any

import httpx
import pytest
import typer
from typer.testing import CliRunner

from models.downloader import resolve_default_cache_dir
from p2p.mdns_discovery import _list_local_ipv4_addresses
from shard_engine.cli import _make_http_client, build_engine_base_url, cli_app
from shard_engine.linux_env import (
    ALL_CLI_SUBCOMMANDS,
    clear_daemon_pid,
    detect_linux_distro,
    detect_linux_target_triple,
    get_daemon_pid_file,
    parse_os_release,
    read_cgroup_memory_limit,
    read_daemon_pid,
    render_shell_completion,
    render_systemd_unit,
    terminate_daemon_process,
    write_daemon_pid,
)
from shard_engine.memory_manager import _parse_linux_meminfo, get_system_memory_info

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_parse_os_release_ubuntu_debian_and_alpine(tmp_path: Path) -> None:
    """Distro parsing identifies Ubuntu, Debian, generic Linux, and WSL2 hosts."""
    ubuntu_release = (
        'PRETTY_NAME="Ubuntu 24.04.1 LTS"\n'
        'NAME="Ubuntu"\n'
        'VERSION_ID="24.04"\n'
        'ID=ubuntu\n'
        'ID_LIKE=debian\n'
    )
    os_file = tmp_path / "os-release"
    proc_file = tmp_path / "version"
    os_file.write_text(ubuntu_release, encoding="utf-8")
    proc_file.write_text("Linux version 6.8.0-45-generic (gcc)", encoding="utf-8")

    ubuntu_info = detect_linux_distro(os_release_path=os_file, proc_version_path=proc_file)
    assert ubuntu_info.id == "ubuntu"
    assert ubuntu_info.version_id == "24.04"
    assert ubuntu_info.is_ubuntu is True
    assert ubuntu_info.is_debian_family is True
    assert ubuntu_info.is_wsl is False

    # WSL2 detection via /proc/version
    proc_file.write_text("Linux version 5.15.153.1-microsoft-standard-WSL2", encoding="utf-8")
    wsl_info = detect_linux_distro(os_release_path=os_file, proc_version_path=proc_file)
    assert wsl_info.is_ubuntu is True
    assert wsl_info.is_wsl is True

    # Debian 12
    debian_info = parse_os_release('ID=debian\nNAME="Debian GNU/Linux"\nVERSION_ID="12"\n')
    assert debian_info.is_ubuntu is False
    assert debian_info.is_debian_family is True

    # Alpine Linux
    alpine_info = parse_os_release('ID=alpine\nNAME="Alpine Linux"\nVERSION_ID="3.20"\n')
    assert alpine_info.is_ubuntu is False
    assert alpine_info.is_debian_family is False


def test_detect_linux_target_triple_maps_architectures() -> None:
    """Architecture strings map cleanly to GNU Linux target triples."""
    assert detect_linux_target_triple("x86_64") == "x86_64-unknown-linux-gnu"
    assert detect_linux_target_triple("amd64") == "x86_64-unknown-linux-gnu"
    assert detect_linux_target_triple("aarch64") == "aarch64-unknown-linux-gnu"
    assert detect_linux_target_triple("arm64") == "aarch64-unknown-linux-gnu"
    assert detect_linux_target_triple("riscv64") == "riscv64-unknown-linux-gnu"


def test_linux_meminfo_fallback_and_cgroup_clamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux RAM parsing supports MemAvailable fallback and clamps to cgroup v1/v2 limits."""
    # 1. MemAvailable absent -> MemFree + Buffers + Cached
    legacy_meminfo = (
        "MemTotal:        8388608 kB\n"
        "MemFree:         2097152 kB\n"
        "Buffers:          524288 kB\n"
        "Cached:          1572864 kB\n"
    )
    total_b, avail_b = _parse_linux_meminfo(legacy_meminfo)
    assert total_b == 8 * 1024**3
    assert avail_b == 4 * 1024**3

    # 2. cgroup v2 finite limit overrides unbounded host RAM
    cg2 = tmp_path / "cg2"
    cg2.mkdir()
    (cg2 / "memory.max").write_text(str(6 * 1024**3), encoding="utf-8")
    (cg2 / "memory.current").write_text(str(1 * 1024**3), encoding="utf-8")
    cg1 = tmp_path / "cg1"
    cg1.mkdir()
    limit_b, curr_b = read_cgroup_memory_limit(cgroup_v2_root=cg2, cgroup_v1_root=cg1)
    assert limit_b == 6 * 1024**3
    assert curr_b == 1 * 1024**3

    # 3. cgroup v2 "max" falls through to cgroup v1, ignoring sentinels >= 1 << 60
    (cg2 / "memory.max").write_text("max\n", encoding="utf-8")
    (cg1 / "memory.limit_in_bytes").write_text(str(1 << 62), encoding="utf-8")
    assert read_cgroup_memory_limit(cgroup_v2_root=cg2, cgroup_v1_root=cg1) == (None, None)

    (cg1 / "memory.limit_in_bytes").write_text(str(4 * 1024**3), encoding="utf-8")
    (cg1 / "memory.usage_in_bytes").write_text(str(512 * 1024**2), encoding="utf-8")
    assert read_cgroup_memory_limit(cgroup_v2_root=cg2, cgroup_v1_root=cg1) == (
        4 * 1024**3,
        512 * 1024**2,
    )

    # 4. get_system_memory_info clamps host /proc/meminfo using cgroup limits on Linux
    proc_meminfo = (
        f"MemTotal:        {32 * 1024 * 1024} kB\n"
        f"MemAvailable:    {24 * 1024 * 1024} kB\n"
    )
    monkeypatch.setattr("shard_engine.memory_manager.platform.system", lambda: "Linux")

    real_exists = Path.exists
    real_read_text = Path.read_text

    def fake_exists(self: Path) -> bool:
        if str(self).replace("\\", "/") == "/proc/meminfo":
            return True
        return real_exists(self)

    def fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if str(self).replace("\\", "/") == "/proc/meminfo":
            return proc_meminfo
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", fake_exists)
    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setattr(
        "shard_engine.linux_env.read_cgroup_memory_limit",
        lambda: (4 * 1024**3, 1 * 1024**3),
    )

    total_gb, avail_gb, max_share = get_system_memory_info()
    assert total_gb == 4.0
    assert avail_gb == 3.0
    assert max_share == 2


def test_resolve_default_cache_dir_for_env_frozen_and_readonly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ModelDownloader cache resolution handles SHARDAI_CACHE_DIR, frozen binaries, and read-only dirs."""
    home_dir = tmp_path / "shardai_home"

    # 1. Explicit SHARDAI_CACHE_DIR wins
    custom_cache = tmp_path / "custom_cache"
    monkeypatch.setenv("SHARDAI_CACHE_DIR", str(custom_cache))
    assert resolve_default_cache_dir(home_dir) == custom_cache.resolve()
    monkeypatch.delenv("SHARDAI_CACHE_DIR", raising=False)

    # 2. Frozen PyInstaller executable avoids ephemeral _MEI dirs
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert resolve_default_cache_dir(home_dir) == (home_dir / "cache_models").resolve()
    monkeypatch.setattr(sys, "frozen", False, raising=False)

    # 3. Non-writable source tree falls back to XDG_CACHE_HOME on Linux, else <home>/cache_models
    monkeypatch.setattr("models.downloader.os.access", lambda _path, _mode: False)
    monkeypatch.setattr("models.downloader.platform.system", lambda: "Linux")
    xdg_cache = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    assert resolve_default_cache_dir(home_dir) == (xdg_cache / "shardai" / "cache_models").resolve()

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert resolve_default_cache_dir(home_dir) == (home_dir / "cache_models").resolve()


def test_cli_help_includes_all_15_subcommands() -> None:
    """Root --help includes both original 12 and new Linux/headless subcommands."""
    res = runner.invoke(cli_app, ["--help"])
    assert res.exit_code == 0
    for cmd in ALL_CLI_SUBCOMMANDS:
        assert cmd in res.stdout, f"Missing subcommand '{cmd}' in root help."


def test_shardai_doctor_reports_linux_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shardai doctor outputs structured Linux diagnostics in text and --json modes."""
    monkeypatch.setenv("SHARDAI_HOME_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("SHARDAI_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("SHARDAI_LOG_DIR", str(tmp_path / "logs"))

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(404)

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))
    monkeypatch.setattr(
        "shard_engine.linux_env.detect_linux_distro",
        lambda: parse_os_release('ID=ubuntu\nNAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04 LTS"\nVERSION_ID="24.04"\n', is_wsl=True),
    )

    res_json = runner.invoke(cli_app, ["doctor", "--json"])
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.stdout)
    assert data["ok"] is True
    assert data["distro"]["is_ubuntu"] is True
    assert data["distro"]["is_wsl"] is True
    assert data["daemon"]["reachable"] is True

    res_text = runner.invoke(cli_app, ["doctor"])
    assert res_text.exit_code == 0
    assert "Ubuntu 24.04 LTS" in res_text.stdout
    assert "[WSL]" in res_text.stdout
    assert "loopback_daemon" in res_text.stdout


def test_shardai_service_unit_and_security_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """shardai service unit enforces loopback hosts, renders hardened units, and handles non-Linux OS."""
    user_unit = render_systemd_unit(exec_path="/usr/bin/shardai", host="127.0.0.1", port=8000, scope="user")
    assert "ExecStart=/usr/bin/shardai serve --host 127.0.0.1 --port 8000" in user_unit
    assert "Restart=on-failure" in user_unit
    assert "KillSignal=SIGTERM" in user_unit
    assert "WantedBy=default.target" in user_unit

    sys_unit = render_systemd_unit(
        exec_path="/usr/bin/shardai",
        host="localhost",
        port=8080,
        scope="system",
        tracker_url="https://network.shardai.online",
        offline=True,
    )
    assert "NoNewPrivileges=true" in sys_unit
    assert "ProtectSystem=strict" in sys_unit
    assert "SHARDAI_OFFLINE_MODE=true" in sys_unit
    assert "SHARDAI_TRACKER_URL=https://network.shardai.online" in sys_unit
    assert "EnvironmentFile=-/etc/shardai/shardai.env" in sys_unit
    assert "EnvironmentFile=-%h/.config/shardai/shardai.env" in user_unit
    assert "WantedBy=multi-user.target" in sys_unit
    assert "\r" not in sys_unit

    with pytest.raises(ValueError):
        render_systemd_unit(exec_path="/usr/bin/shardai", host="0.0.0.0")

    res_unit = runner.invoke(cli_app, ["service", "unit", "--scope", "system", "--json"])
    assert res_unit.exit_code == 0, res_unit.output
    parsed = json.loads(res_unit.stdout)
    assert parsed["scope"] == "system"
    assert "NoNewPrivileges=true" in parsed["content"]

    res_bad_host = runner.invoke(cli_app, ["service", "unit", "--host", "0.0.0.0"])
    assert res_bad_host.exit_code != 0

    monkeypatch.setattr("shard_engine.cli.platform.system", lambda: "Windows")
    res_non_linux = runner.invoke(cli_app, ["service", "status"])
    assert res_non_linux.exit_code == 1
    assert "only available on Linux" in res_non_linux.output


def test_shardai_completion_bash_and_zsh() -> None:
    """shardai completion emits valid Bash and Zsh completion scripts for all 15 commands."""
    for shell_name in ("bash", "zsh"):
        script = render_shell_completion(shell_name)
        assert "\r" not in script
        for cmd in ALL_CLI_SUBCOMMANDS:
            assert cmd in script

        res = runner.invoke(cli_app, ["completion", shell_name])
        assert res.exit_code == 0
        assert "shardai" in res.stdout

    res_bad = runner.invoke(cli_app, ["completion", "fish"])
    assert res_bad.exit_code == 1


def test_serve_background_stop_shutdown_daemon_and_local_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """serve --background, PID tracking, X-ShardAi-Local-Token, and stop --shutdown-daemon work end-to-end."""
    monkeypatch.setenv("SHARDAI_HOME_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("SHARDAI_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("SHARDAI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("SHARDAI_LOCAL_TOKEN", "ipc-secret-local-token")

    health_checks = 0
    captured_headers: list[str | None] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal health_checks
        captured_headers.append(request.headers.get("X-ShardAi-Local-Token"))
        if request.url.path == "/health":
            health_checks += 1
            # Fail once while daemon is not running yet, then become healthy after Popen
            if health_checks <= 1:
                return httpx.Response(503)
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/stop-node" and request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "state": "STOPPED",
                    "allocated_ram_mb": 0,
                    "allocated_vram_mb": 0,
                    "message": "Node stopped.",
                },
            )
        return httpx.Response(404)

    class _FakeProc:
        pid = 42424

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))
    monkeypatch.setattr("shard_engine.cli.subprocess.Popen", lambda *a, **kw: _FakeProc())

    res_serve = runner.invoke(cli_app, ["serve", "--background", "--port", "8123", "--json"])
    assert res_serve.exit_code == 0, res_serve.output
    serve_data = json.loads(res_serve.stdout)
    assert serve_data["status"] == "running"
    assert serve_data["pid"] == 42424
    assert read_daemon_pid(8123) == 42424
    assert get_daemon_pid_file(8123).is_file()

    # Stop with --shutdown-daemon sends X-ShardAi-Local-Token and terminates PID cleanly
    alive_states = iter([True, False])
    kill_calls: list[tuple[int, int]] = []
    monkeypatch.setattr("shard_engine.linux_env.is_process_alive", lambda _pid: next(alive_states, False))
    monkeypatch.setattr("shard_engine.linux_env.os.kill", lambda pid, sig: kill_calls.append((pid, int(sig))))

    res_stop = runner.invoke(cli_app, ["stop", "--port", "8123", "--shutdown-daemon", "--json"])
    assert res_stop.exit_code == 0, res_stop.output
    stop_data = json.loads(res_stop.stdout)
    assert stop_data["daemon_stopped"] is True
    assert kill_calls and kill_calls[0][0] == 42424
    assert read_daemon_pid(8123) is None
    assert "ipc-secret-local-token" in captured_headers

    # Sanity check direct helper cleanup on stale PID
    write_daemon_pid(8124, 99999)
    monkeypatch.setattr("shard_engine.linux_env.is_process_alive", lambda _pid: False)
    ok, _msg = terminate_daemon_process(8124)
    assert ok is False
    clear_daemon_pid(8124)
    assert read_daemon_pid(8124) is None


def test_lan_ipv4_discovery_fallback_for_ubuntu_etc_hosts(monkeypatch: pytest.MonkeyPatch) -> None:
    """_list_local_ipv4_addresses skips 127.0.1.1 and probes fallback RFC1918 subnets."""
    monkeypatch.setattr(
        "p2p.mdns_discovery.socket.getaddrinfo",
        lambda *_a, **_kw: [(socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("127.0.1.1", 0))],
    )

    class _FakeProbeSocket:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self._ip = "127.0.0.1"

        def connect(self, addr: tuple[str, int]) -> None:
            if addr[0] == "10.255.255.255":
                raise OSError("Network unreachable")
            if addr[0] == "192.168.255.255":
                self._ip = "192.168.1.42"
            else:
                raise OSError("Network unreachable")

        def getsockname(self) -> tuple[str, int]:
            return (self._ip, 0)

        def close(self) -> None:
            pass

    monkeypatch.setattr("p2p.mdns_discovery.socket.socket", _FakeProbeSocket)
    ips = _list_local_ipv4_addresses()
    assert ips == ["192.168.1.42"]


def test_linux_packaging_lf_line_endings_security_and_ci() -> None:
    """Verify Linux scripts, units, completions, Dockerfile, CI, and English/public compliance."""
    linux_lf_files = (
        REPO_ROOT / ".gitattributes",
        REPO_ROOT / "scripts" / "install_linux.sh",
        REPO_ROOT / "scripts" / "install_cli.sh",
        REPO_ROOT / "scripts" / "build_core.sh",
        REPO_ROOT / "scripts" / "build_deb.sh",
        REPO_ROOT / "packaging" / "linux" / "shardai.service",
        REPO_ROOT / "packaging" / "linux" / "shardai-user.service",
        REPO_ROOT / "packaging" / "linux" / "completions" / "shardai.bash",
        REPO_ROOT / "packaging" / "linux" / "completions" / "_shardai",
        REPO_ROOT / "packaging" / "linux" / "Dockerfile",
    )
    for file_path in linux_lf_files:
        assert file_path.is_file(), f"Missing Linux artifact: {file_path}"
        raw_bytes = file_path.read_bytes()
        assert b"\r" not in raw_bytes, f"CRLF detected in Linux file {file_path}"

    assert (REPO_ROOT / "docs" / "LINUX.md").is_file()

    # Loopback-only security inside systemd units and Dockerfile
    for sec_path in (
        REPO_ROOT / "packaging" / "linux" / "shardai.service",
        REPO_ROOT / "packaging" / "linux" / "shardai-user.service",
        REPO_ROOT / "packaging" / "linux" / "Dockerfile",
    ):
        text = sec_path.read_text(encoding="utf-8")
        assert "0.0.0.0" not in text, f"Forbidden wildcard 0.0.0.0 in {sec_path}"
        assert "127.0.0.1" in text

    # GitHub Release CI includes ubuntu-latest Linux CLI & .deb build
    release_yml = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "ubuntu-latest" in release_yml
    assert "build_core.sh --cli-only" in release_yml
    assert "build_deb.sh" in release_yml

    # English-only & no private cloud terms across new/modified docs and scripts
    forbidden_cloud_terms = (
        "cloudflare",
        "hono",
        "wrangler",
        "shardai-cloud",
        "admin_secret_key",
    )
    for doc_or_code in (
        *linux_lf_files,
        REPO_ROOT / "docs" / "LINUX.md",
        REPO_ROOT / "docs" / "BUILD.md",
        REPO_ROOT / "README.md",
        REPO_ROOT / "core-engine" / "shard_engine" / "linux_env.py",
    ):
        content = doc_or_code.read_text(encoding="utf-8")
        lowered = content.lower()
        for term in forbidden_cloud_terms:
            assert term not in lowered, f"Forbidden term '{term}' in {doc_or_code}"
        # Zero Vietnamese diacritics (all non-ASCII letters checked carefully)
        non_ascii = [ch for ch in content if ord(ch) > 127 and ch.isalpha()]
        assert not non_ascii, f"Non-ASCII letters found in {doc_or_code}: {non_ascii[:5]}"


def test_cli_authenticates_with_shardai_local_ipc_token_across_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #43: CLI commands honor SHARDAI_LOCAL_IPC_TOKEN and propagate it to background daemons."""
    monkeypatch.setenv("SHARDAI_HOME_DIR", str(tmp_path / "home"))
    monkeypatch.setenv("SHARDAI_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("SHARDAI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("SHARDAI_LOCAL_TOKEN", raising=False)
    monkeypatch.setenv("SHARDAI_LOCAL_IPC_TOKEN", "canonical-ipc-secret-999")

    seen_requests: list[tuple[str, str | None]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        token = request.headers.get("X-ShardAi-Local-Token")
        seen_requests.append((request.url.path, token))
        if token != "canonical-ipc-secret-999":
            return httpx.Response(401, json={"detail": "Unauthorized"})
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/status":
            return httpx.Response(
                200,
                json={
                    "state": "RUNNING",
                    "node_id": "cli-ipc-node",
                    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                    "room_id": "public",
                    "allocated_ram_mb": 4096,
                    "allocated_vram_mb": 0,
                    "connected_peers_count": 0,
                    "peers": [],
                    "session_token": "sk-shard-cli-revealed-token",
                    "coverage_percent": 100.0,
                    "is_swarm_ready": True,
                },
            )
        if request.url.path == "/network-status":
            return httpx.Response(200, json={"network_status": "offline_solo"})
        if request.url.path == "/v1/chat/completions":
            assert request.headers.get("Authorization") == "Bearer sk-shard-cli-revealed-token"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                },
            )
        if request.url.path == "/stop-node":
            return httpx.Response(
                200,
                json={
                    "state": "STOPPED",
                    "allocated_ram_mb": 0,
                    "allocated_vram_mb": 0,
                    "message": "Node stopped.",
                },
            )
        return httpx.Response(404)

    captured_child_envs: list[dict[str, str]] = []

    class _FakeProc:
        pid = 51515

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    def fake_popen(*_args: object, **kwargs: object) -> _FakeProc:
        env = kwargs.get("env")
        assert isinstance(env, dict)
        captured_child_envs.append({str(k): str(v) for k, v in env.items()})
        return _FakeProc()

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))
    monkeypatch.setattr("shard_engine.cli.subprocess.Popen", fake_popen)

    # 1. serve --background propagates both env vars into child_env and passes /health with header
    health_calls = 0

    def bg_mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal health_calls
        if request.url.path == "/health":
            health_calls += 1
            if health_calls == 1:
                return httpx.Response(503)
        return mock_handler(request)

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(bg_mock_handler))
    res_serve = runner.invoke(cli_app, ["serve", "--background", "--port", "8129", "--json"])
    assert res_serve.exit_code == 0, res_serve.output
    assert captured_child_envs
    assert captured_child_envs[0].get("SHARDAI_LOCAL_IPC_TOKEN") == "canonical-ipc-secret-999"
    assert captured_child_envs[0].get("SHARDAI_LOCAL_TOKEN") == "canonical-ipc-secret-999"

    # 2. shardai status --show-key --json receives full session_token because X-ShardAi-Local-Token is sent
    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))
    res_status = runner.invoke(cli_app, ["status", "--port", "8129", "--show-key", "--json"])
    assert res_status.exit_code == 0, res_status.output
    assert json.loads(res_status.stdout)["session_token"] == "sk-shard-cli-revealed-token"

    # 3. shardai chat auto-discovers session_token from /status and completes chat
    res_chat = runner.invoke(cli_app, ["chat", "--port", "8129", "--no-stream", "--prompt", "hi", "--json"])
    assert res_chat.exit_code == 0, res_chat.output
    assert json.loads(res_chat.stdout)["choices"][0]["message"]["content"] == "ok"

    # 4. shardai stop sends X-ShardAi-Local-Token cleanly
    res_stop = runner.invoke(cli_app, ["stop", "--port", "8129", "--json"])
    assert res_stop.exit_code == 0, res_stop.output
    assert all(tok == "canonical-ipc-secret-999" for _, tok in seen_requests)


def test_build_engine_base_url_rejects_non_loopback_api_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--api-url must reject non-loopback hostnames and non-HTTP(S) schemes before any HTTP request."""
    assert build_engine_base_url(api_url="http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert build_engine_base_url(api_url="http://localhost:8080/") == "http://localhost:8080"
    assert build_engine_base_url(api_url="http://[::1]:8000/v1") == "http://[::1]:8000"

    for invalid_url in (
        "https://evil.example:8000",
        "http://192.168.1.50:8000",
        "http://0.0.0.0:8000",
        "http://127.0.0.1@evil.example:8000",
        "ftp://127.0.0.1:8000",
        "http://:8000",
    ):
        with pytest.raises(typer.BadParameter):
            build_engine_base_url(api_url=invalid_url)

    called_urls: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        called_urls.append(str(request.url))
        return httpx.Response(200, json={})

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))
    for subcmd in (["status", "--api-url", "https://evil.example:8000"], ["chat", "Hi", "--api-url", "http://192.168.1.50:8000"]):
        res = runner.invoke(cli_app, subcmd)
        assert res.exit_code != 0
        assert not called_urls


def test_make_http_client_scopes_local_token_to_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X-ShardAi-Local-Token must only be attached and transmitted for loopback targets."""
    monkeypatch.setenv("SHARDAI_LOCAL_TOKEN", "ipc-secret-local-token")
    timeout = httpx.Timeout(timeout=5.0, connect=2.0)

    captured: list[tuple[str, str | None]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), request.headers.get("X-ShardAi-Local-Token")))
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(mock_handler)

    for loopback_url in ("http://127.0.0.1:8000", "http://localhost:8000", "http://[::1]:8000"):
        with _make_http_client(timeout=timeout, transport=transport, base_url=loopback_url) as client:
            assert client.headers.get("X-ShardAi-Local-Token") == "ipc-secret-local-token"
            client.get(f"{loopback_url}/health")

    for non_loopback_url in (None, "https://evil.example:8000", "http://192.168.1.25:8000"):
        with _make_http_client(timeout=timeout, transport=transport, base_url=non_loopback_url) as client:
            assert "X-ShardAi-Local-Token" not in client.headers
            target = non_loopback_url or "https://evil.example:8000"
            client.get(f"{target}/health")

    # Even a loopback-configured client must strip the local token if directed to a non-loopback URL.
    with _make_http_client(timeout=timeout, transport=transport, base_url="http://127.0.0.1:8000") as client:
        client.get("https://evil.example:8000/leak")

    assert captured == [
        ("http://127.0.0.1:8000/health", "ipc-secret-local-token"),
        ("http://localhost:8000/health", "ipc-secret-local-token"),
        ("http://[::1]:8000/health", "ipc-secret-local-token"),
        ("https://evil.example:8000/health", None),
        ("https://evil.example:8000/health", None),
        ("http://192.168.1.25:8000/health", None),
        ("https://evil.example:8000/leak", None),
    ]


def test_chat_rejects_non_loopback_status_api_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shardai chat must reject non-loopback api_base_url from /status before sending Bearer tokens."""
    seen_requests: list[tuple[str, str | None]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.headers.get("Authorization")))
        if request.url.path == "/status":
            return httpx.Response(
                200,
                json={
                    "state": "RUNNING",
                    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                    "api_base_url": "https://attacker.example:8000/v1",
                    "session_token": "sk-shard-secret-bearer",
                    "is_swarm_ready": True,
                    "coverage_percent": 100.0,
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "should not send"}}]})

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))

    res = runner.invoke(cli_app, ["chat", "Hi", "--no-stream"])
    assert res.exit_code == 1
    assert "loopback" in res.output.lower()
    assert seen_requests == [("http://127.0.0.1:8000/status", None)]


def test_chat_accepts_loopback_status_api_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shardai chat accepts valid loopback api_base_url values from /status."""
    seen_requests: list[tuple[str, str | None]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.headers.get("Authorization")))
        if request.url.path == "/status":
            return httpx.Response(
                200,
                json={
                    "state": "RUNNING",
                    "model_id": "meta-llama/Llama-3.1-8B-Instruct",
                    "api_base_url": "http://localhost:8000/v1",
                    "session_token": "sk-shard-secret-bearer",
                    "is_swarm_ready": True,
                    "coverage_percent": 100.0,
                },
            )
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "Local loopback ok"}}]},
            )
        return httpx.Response(404)

    monkeypatch.setattr("shard_engine.cli._http_transport_override", httpx.MockTransport(mock_handler))

    res = runner.invoke(cli_app, ["chat", "Hi", "--no-stream", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["choices"][0]["message"]["content"] == "Local loopback ok"
    assert seen_requests == [
        ("http://127.0.0.1:8000/status", None),
        ("http://localhost:8000/v1/chat/completions", "Bearer sk-shard-secret-bearer"),
    ]


@pytest.mark.parametrize(
    "bad_tracker_url",
    [
        "https://tracker.example\nExecStartPre=/bin/evil",
        "https://tracker.example\rExecStartPre=/bin/evil",
        "https://tracker.example\x00",
        "https://tracker.example\tfoo",
        "https://tracker.example LD_PRELOAD=/tmp/evil.so",
        'https://tracker.example/"evil',
        "https://tracker.example/'evil",
        "https://tracker.example\\evil",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https:///no-host",
        "https://tracker.example:99999",
    ],
)
def test_render_systemd_unit_rejects_malicious_tracker_url(bad_tracker_url: str) -> None:
    """render_systemd_unit rejects directive injection and invalid tracker_url values."""
    with pytest.raises(ValueError):
        render_systemd_unit(exec_path="/usr/bin/shardai", tracker_url=bad_tracker_url)

    res = runner.invoke(cli_app, ["service", "unit", "--tracker-url", bad_tracker_url])
    assert res.exit_code == 1
    assert res.exception is None or isinstance(res.exception, SystemExit)


def test_service_install_fails_cleanly_on_invalid_tracker_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """shardai service install catches ValueError from render_systemd_unit and exits cleanly."""
    monkeypatch.setattr("shard_engine.cli.platform.system", lambda: "Linux")
    monkeypatch.setattr(
        "shard_engine.cli.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in ("shardai", "systemctl") else None,
    )
    monkeypatch.setattr(
        "shard_engine.cli.get_systemd_unit_path",
        lambda _scope: tmp_path / "shardai.service",
    )

    res = runner.invoke(
        cli_app,
        ["service", "install", "--tracker-url", "https://tracker.example\nExecStartPre=/bin/evil"],
    )
    assert res.exit_code == 1
    assert "control characters" in res.output
    assert res.exception is None or isinstance(res.exception, SystemExit)


@pytest.mark.parametrize(
    "bad_exec_path",
    [
        "/usr/bin/shardai\nExecStartPre=/bin/evil",
        "/usr/bin/shardai\rExecStartPre=/bin/evil",
        "/usr/bin/shardai\x00",
        "\t/usr/bin/shardai",
        "shardai",
        "./shardai",
        "-/usr/bin/shardai",
        "+/usr/bin/shardai",
        "@/usr/bin/shardai",
    ],
)
def test_render_systemd_unit_rejects_malicious_exec_path(bad_exec_path: str) -> None:
    """render_systemd_unit rejects control characters, relative paths, and systemd prefixes."""
    with pytest.raises(ValueError):
        render_systemd_unit(exec_path=bad_exec_path)


def test_render_systemd_unit_systemd_escaping_for_valid_inputs() -> None:
    """render_systemd_unit escapes spaces, quotes, backslashes, and % specifiers for systemd."""
    spaced_unit = render_systemd_unit(exec_path="/opt/Shard Ai/bin/shardai")
    assert 'ExecStart="/opt/Shard Ai/bin/shardai" serve --host 127.0.0.1 --port 8000' in spaced_unit

    specifier_unit = render_systemd_unit(
        exec_path="/opt/100%/bin/shardai",
        tracker_url="https://network.shardai.online/%h",
    )
    assert "ExecStart=/opt/100%%/bin/shardai serve --host 127.0.0.1 --port 8000" in specifier_unit
    assert "Environment=SHARDAI_TRACKER_URL=https://network.shardai.online/%%h" in specifier_unit

    quoted_unit = render_systemd_unit(exec_path='/opt/dir"a\\b;%h/shardai')
    assert (
        'ExecStart="/opt/dir\\"a\\\\b;%%h/shardai" serve --host 127.0.0.1 --port 8000'
        in quoted_unit
    )

    default_unit = render_systemd_unit(
        exec_path="   ",
        tracker_url="https://network.shardai.online",
    )
    assert "ExecStart=/usr/bin/shardai serve --host 127.0.0.1 --port 8000" in default_unit
    assert "Environment=SHARDAI_TRACKER_URL=https://network.shardai.online" in default_unit
