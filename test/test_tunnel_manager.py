import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import xpu_shell.cli as cli
import xpu_shell.tunnel_manager as tm


class TestTunnelManager(unittest.TestCase):

  def setUp(self):
    self.temp_dir = tempfile.mkdtemp()
    self.patcher = patch.dict(os.environ, {"XPU_SHELL_CONFIG_DIR": self.temp_dir})
    self.patcher.start()

  def tearDown(self):
    self.patcher.stop()
    shutil.rmtree(self.temp_dir, ignore_errors=True)

  def test_get_tunnel_dirs(self):
    base_dir = tm.get_tunnel_base_dir()
    self.assertEqual(base_dir, Path(self.temp_dir) / "tunnels")
    pod_dir = tm.get_pod_tunnels_dir("pod-123")
    self.assertEqual(pod_dir, Path(self.temp_dir) / "tunnels" / "pod-123")
    t_dir = tm.get_tunnel_dir("pod-123", "L-8888-8888")
    self.assertEqual(t_dir, Path(self.temp_dir) / "tunnels" / "pod-123" / "L-8888-8888")

  def test_make_tunnel_id(self):
    self.assertEqual(tm.make_tunnel_id("local", 8888, 8888), "L-8888-8888")
    self.assertEqual(tm.make_tunnel_id("remote", 3000, 8080), "R-3000-8080")

  def test_build_tunnel_ssh_cmd_local(self):
    cmd = tm.build_tunnel_ssh_cmd(
      host="1.2.3.4",
      port=2222,
      direction="local",
      local_port=8888,
      remote_port=8000,
      ssh_config_path="/dev/null"
    )
    self.assertEqual(cmd[0], "ssh")
    self.assertIn("-N", cmd)
    self.assertIn("-L", cmd)
    idx = cmd.index("-L")
    self.assertEqual(cmd[idx + 1], "127.0.0.1:8888:127.0.0.1:8000")
    self.assertIn("ExitOnForwardFailure=yes", cmd)

  def test_build_tunnel_ssh_cmd_remote(self):
    cmd = tm.build_tunnel_ssh_cmd(
      host="1.2.3.4",
      port=2222,
      direction="remote",
      local_port=3000,
      remote_port=8080,
      ssh_config_path="/dev/null"
    )
    self.assertIn("-R", cmd)
    idx = cmd.index("-R")
    self.assertEqual(cmd[idx + 1], "8080:127.0.0.1:3000")

  def test_build_tunnel_ssh_cmd_remote_custom_bind(self):
    cmd = tm.build_tunnel_ssh_cmd(
      host="1.2.3.4",
      port=2222,
      direction="remote",
      local_port=3000,
      remote_port=8080,
      bind_address="0.0.0.0",
      ssh_config_path="/dev/null"
    )
    idx = cmd.index("-R")
    self.assertEqual(cmd[idx + 1], "0.0.0.0:8080:127.0.0.1:3000")

  def test_get_active_tunnel_info_live_and_dead_cleanup(self):
    live_dir = tm.get_tunnel_dir("pod-1", "L-8888-8888")
    live_dir.mkdir(parents=True)
    (live_dir / "meta.json").write_text(json.dumps({
      "pid": os.getpid(),
      "pod_id": "pod-1",
      "tunnel_id": "L-8888-8888",
      "direction": "local",
      "local_port": 8888,
      "remote_port": 8888
    }))

    dead_dir = tm.get_tunnel_dir("pod-1", "R-3000-8080")
    dead_dir.mkdir(parents=True)
    (dead_dir / "meta.json").write_text(json.dumps({
      "pid": 99999999,
      "pod_id": "pod-1",
      "tunnel_id": "R-3000-8080"
    }))

    active = tm.list_active_tunnels("pod-1")
    self.assertEqual(len(active), 1)
    self.assertEqual(active[0]["tunnel_id"], "L-8888-8888")
    self.assertFalse(dead_dir.exists())

  def test_cleanup_preserves_nonempty_log_on_crash(self):
    crashed_dir = tm.get_tunnel_dir("pod-crash", "R-3000-8080")
    crashed_dir.mkdir(parents=True)
    (crashed_dir / "meta.json").write_text(json.dumps({
      "pid": 99999999,
      "pod_id": "pod-crash",
      "tunnel_id": "R-3000-8080"
    }))
    (crashed_dir / "pid").write_text("99999999")
    (crashed_dir / "tunnel.log").write_text("Warning: remote port forwarding failed\n")

    info = tm.get_active_tunnel_info("pod-crash", "R-3000-8080")
    self.assertIsNone(info)
    self.assertFalse((crashed_dir / "meta.json").exists())
    self.assertFalse((crashed_dir / "pid").exists())
    self.assertTrue((crashed_dir / "tunnel.log").exists())

  @patch("subprocess.Popen")
  def test_start_tunnel_for_pod(self, mock_popen):
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    mock_proc.pid = os.getpid()

    def side_effect(*args, **kwargs):
      tdir = tm.get_tunnel_dir("pod-new", "L-8888-8000")
      (tdir / "meta.json").write_text(json.dumps({
        "pid": os.getpid(),
        "pod_id": "pod-new",
        "tunnel_id": "L-8888-8000",
        "direction": "local",
        "local_port": 8888,
        "remote_port": 8000,
        "bind_address": "127.0.0.1",
        "target_host": "127.0.0.1",
        "started_at": 1000
      }))
      return mock_proc

    mock_popen.side_effect = side_effect

    info = tm.start_tunnel_for_pod(
      pod_id="pod-new",
      host="1.2.3.4",
      port=22,
      direction="local",
      local_port=8888,
      remote_port=8000
    )
    self.assertEqual(info["tunnel_id"], "L-8888-8000")
    self.assertEqual(info["direction"], "local")

  @patch("os.kill")
  def test_stop_tunnels_for_pod_filtered_and_all(self, mock_kill):
    t1 = tm.get_tunnel_dir("pod-stop", "L-8888-8888")
    t1.mkdir(parents=True)
    (t1 / "meta.json").write_text(json.dumps({
      "pid": 54321,
      "pod_id": "pod-stop",
      "tunnel_id": "L-8888-8888",
      "direction": "local",
      "local_port": 8888,
      "remote_port": 8888
    }))

    t2 = tm.get_tunnel_dir("pod-stop", "R-3000-8080")
    t2.mkdir(parents=True)
    (t2 / "meta.json").write_text(json.dumps({
      "pid": 54322,
      "pod_id": "pod-stop",
      "tunnel_id": "R-3000-8080",
      "direction": "remote",
      "local_port": 3000,
      "remote_port": 8080
    }))

    with patch("xpu_shell.tunnel_manager.is_pid_alive") as mock_alive:
      # list_active_tunnels checks t1, t2 (True, True), then _terminate checks t2 (True, False, False)
      mock_alive.side_effect = [True, True, True, False, False]
      stopped = tm.stop_tunnels_for_pod("pod-stop", direction="remote")
      self.assertEqual(len(stopped), 1)
      self.assertEqual(stopped[0]["tunnel_id"], "R-3000-8080")
      self.assertFalse(t2.exists())
      self.assertTrue(t1.exists())

      # Stop remaining tunnel without filters
      mock_alive.side_effect = [True, True, False, False]
      stopped_all = tm.stop_tunnels_for_pod("pod-stop")
      self.assertEqual(len(stopped_all), 1)
      self.assertEqual(stopped_all[0]["tunnel_id"], "L-8888-8888")
      self.assertFalse(t1.exists())


class TestTunnelCli(unittest.TestCase):

  def setUp(self):
    self.temp_dir = tempfile.mkdtemp()
    self.patcher = patch.dict(os.environ, {
      "XPU_SHELL_CONFIG_DIR": self.temp_dir,
      "RUNPOD_API_KEY": "test-key"
    })
    self.patcher.start()

  def tearDown(self):
    self.patcher.stop()
    shutil.rmtree(self.temp_dir, ignore_errors=True)

  @patch("xpu_shell.commands.network.find_ssh_private_key", return_value=None)
  @patch("xpu_shell.commands.network.resolve_instance_ssh_endpoint", return_value=("1.2.3.4", 2222))
  @patch("xpu_shell.commands.network.start_tunnel_for_pod")
  def test_cli_tunnel_start_local_spec(self, mock_start, mock_endpoint, mock_key):
    mock_start.return_value = {
      "pid": 12345,
      "pod_id": "pod-1",
      "tunnel_id": "L-8888-8000",
      "direction": "local",
      "local_port": 8888,
      "remote_port": 8000,
      "bind_address": "127.0.0.1",
      "target_host": "127.0.0.1"
    }
    buf = io.StringIO()
    with redirect_stdout(buf):
      cli.main(["tunnel", "start", "-p", "pod-1", "-L", "8888:8000"])

    mock_start.assert_called_once()
    kwargs = mock_start.call_args.kwargs
    self.assertEqual(kwargs["direction"], "local")
    self.assertEqual(kwargs["local_port"], 8888)
    self.assertEqual(kwargs["remote_port"], 8000)
    self.assertIn("L-8888-8000", buf.getvalue())

  @patch("xpu_shell.commands.network.find_ssh_private_key", return_value=None)
  @patch("xpu_shell.commands.network.resolve_instance_ssh_endpoint", return_value=("1.2.3.4", 2222))
  @patch("xpu_shell.commands.network.start_tunnel_for_pod")
  def test_cli_tunnel_start_remote_spec(self, mock_start, mock_endpoint, mock_key):
    mock_start.return_value = {
      "pid": 12346,
      "pod_id": "pod-1",
      "tunnel_id": "R-3000-8080",
      "direction": "remote",
      "local_port": 3000,
      "remote_port": 8080,
      "bind_address": "127.0.0.1",
      "target_host": "127.0.0.1"
    }
    buf = io.StringIO()
    with redirect_stdout(buf):
      cli.main(["tunnel", "start", "-p", "pod-1", "-R", "8080:3000"])

    mock_start.assert_called_once()
    kwargs = mock_start.call_args.kwargs
    self.assertEqual(kwargs["direction"], "remote")
    self.assertEqual(kwargs["local_port"], 3000)
    self.assertEqual(kwargs["remote_port"], 8080)
    self.assertIn("R-3000-8080", buf.getvalue())

  @patch("xpu_shell.commands.network.list_active_tunnels", return_value=[])
  def test_cli_tunnel_list_empty(self, mock_list):
    buf = io.StringIO()
    with redirect_stdout(buf):
      cli.main(["tunnel", "list"])
    self.assertIn("No active SSH tunnels.", buf.getvalue())
