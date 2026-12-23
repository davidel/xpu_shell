"""Manages long-lived SSH port-forwarding tunnels associated with XPU instances.

Supports both local-to-remote (-L) and remote-to-local (-R) tunnels with
background daemon supervision and state tracking.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from xpu_shell.ssh_runner import build_ssh_cmd


DEFAULT_STARTUP_GRACE_SECONDS = 3.0
DEFAULT_START_TIMEOUT_SECONDS = 12.0


def get_tunnel_base_dir() -> Path:
  custom_dir = os.environ.get("XPU_SHELL_CONFIG_DIR") or os.environ.get("RUNPOD_SHELL_CONFIG_DIR")
  if custom_dir:
    base = Path(custom_dir).expanduser()
  else:
    base = Path.home() / ".config" / "xpu_shell"
  return base / "tunnels"


def get_pod_tunnels_dir(pod_id: str) -> Path:
  return get_tunnel_base_dir() / str(pod_id)


def make_tunnel_id(direction: str, local_port: int, remote_port: int) -> str:
  prefix = "L" if direction == "local" else "R"
  return f"{prefix}-{int(local_port)}-{int(remote_port)}"


def get_tunnel_dir(pod_id: str, tunnel_id: str) -> Path:
  return get_pod_tunnels_dir(pod_id) / str(tunnel_id)


def is_pid_alive(pid: int) -> bool:
  if pid <= 0:
    return False
  try:
    os.kill(pid, 0)
    return True
  except OSError:
    return False


def _cleanup_empty_pod_dir(pod_id: str) -> None:
  pod_dir = get_pod_tunnels_dir(pod_id)
  if pod_dir.exists() and not any(pod_dir.iterdir()):
    shutil.rmtree(pod_dir, ignore_errors=True)


def _cleanup_tunnel_dir(tdir: Path, pod_id: str, preserve_nonempty_log: bool = False) -> None:
  log_file = tdir / "tunnel.log"
  if preserve_nonempty_log and log_file.exists() and log_file.stat().st_size > 0:
    for fname in ("meta.json", "pid"):
      fpath = tdir / fname
      if fpath.exists():
        fpath.unlink(missing_ok=True)
    return
  shutil.rmtree(tdir, ignore_errors=True)
  _cleanup_empty_pod_dir(pod_id)


def get_active_tunnel_info(pod_id: str, tunnel_id: str) -> Optional[Dict[str, Any]]:
  tdir = get_tunnel_dir(pod_id, tunnel_id)
  meta_file = tdir / "meta.json"
  if not meta_file.exists():
    return None

  try:
    meta = json.loads(meta_file.read_text())
    pid = int(meta.get("pid", 0))
    if is_pid_alive(pid):
      return meta
    _cleanup_tunnel_dir(tdir, pod_id, preserve_nonempty_log=True)
    return None
  except Exception:
    return None


def list_active_tunnels(pod_id: Optional[str] = None) -> List[Dict[str, Any]]:
  if pod_id is not None:
    pod_dir = get_pod_tunnels_dir(pod_id)
    if not pod_dir.exists():
      return []
    pod_dirs = [pod_dir]
  else:
    base = get_tunnel_base_dir()
    if not base.exists():
      return []
    pod_dirs = [p for p in base.iterdir() if p.is_dir()]

  active = []
  for pdir in pod_dirs:
    for tdir in list(pdir.iterdir()):
      if tdir.is_dir():
        info = get_active_tunnel_info(pdir.name, tdir.name)
        if info:
          active.append(info)
  return active


def build_tunnel_ssh_cmd(
  host: str,
  port: int,
  direction: str,
  local_port: int,
  remote_port: int,
  bind_address: str = "127.0.0.1",
  target_host: str = "127.0.0.1",
  private_key_path: Optional[str] = None,
  ssh_config_path: Optional[str] = None
) -> List[str]:
  """Builds the SSH command for either local (-L) or remote (-R) port forwarding."""
  tunnel_cmd = build_ssh_cmd(
    host=host,
    port=port,
    private_key_path=private_key_path,
    ssh_config_path=ssh_config_path
  )

  if direction == "local":
    flag = "-L"
    spec = f"{bind_address}:{int(local_port)}:{target_host}:{int(remote_port)}"
  elif direction == "remote":
    flag = "-R"
    if bind_address and bind_address != "127.0.0.1":
      spec = f"{bind_address}:{int(remote_port)}:{target_host}:{int(local_port)}"
    else:
      spec = f"{int(remote_port)}:{target_host}:{int(local_port)}"
  else:
    raise ValueError(f"Unsupported tunnel direction: {direction}")

  tunnel_flags = [
    "-N",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    flag, spec
  ]
  for idx, item in enumerate(tunnel_flags, start=1):
    tunnel_cmd.insert(idx, item)
  return tunnel_cmd


def start_tunnel_for_pod(
  pod_id: str,
  host: str,
  port: int,
  direction: str,
  local_port: int,
  remote_port: int,
  bind_address: str = "127.0.0.1",
  target_host: str = "127.0.0.1",
  private_key_path: Optional[str] = None,
  ssh_config_path: Optional[str] = None,
  verbose: bool = False
) -> Dict[str, Any]:
  """Spawns a background SSH tunnel daemon for the given pod."""
  if direction not in ("local", "remote"):
    raise ValueError(f"Unsupported tunnel direction: {direction}")

  tunnel_id = make_tunnel_id(direction, local_port, remote_port)
  existing = get_active_tunnel_info(pod_id, tunnel_id)
  if existing:
    if verbose:
      print(f"Tunnel {tunnel_id} is already active for pod {pod_id}.", file=sys.stderr)
    return existing

  tdir = get_tunnel_dir(pod_id, tunnel_id)
  tdir.mkdir(parents=True, exist_ok=True)
  log_file = tdir / "tunnel.log"

  worker_cmd = [
    sys.executable,
    "-m", "xpu_shell.tunnel_manager",
    "worker",
    "--pod-id", str(pod_id),
    "--host", str(host),
    "--port", str(port),
    "--direction", str(direction),
    "--local-port", str(local_port),
    "--remote-port", str(remote_port),
    "--bind-address", str(bind_address),
    "--target-host", str(target_host)
  ]
  if private_key_path:
    worker_cmd.extend(["--private-key-path", str(private_key_path)])
  if ssh_config_path:
    worker_cmd.extend(["--ssh-config-path", str(ssh_config_path)])

  with open(log_file, "a") as log_fd:
    proc = subprocess.Popen(
      worker_cmd,
      stdin=subprocess.DEVNULL,
      stdout=log_fd,
      stderr=subprocess.STDOUT,
      start_new_session=True,
      close_fds=True
    )

  meta_file = tdir / "meta.json"
  start_time = time.time()
  while time.time() - start_time < DEFAULT_START_TIMEOUT_SECONDS:
    if meta_file.exists():
      try:
        meta = json.loads(meta_file.read_text())
        if is_pid_alive(meta.get("pid", 0)) and proc.poll() is None:
          return meta
      except Exception:
        pass
    if proc.poll() is not None:
      break
    time.sleep(0.2)

  err_msg = ""
  if log_file.exists():
    err_msg = log_file.read_text().strip()
  _cleanup_tunnel_dir(tdir, pod_id, preserve_nonempty_log=False)
  raise RuntimeError(f"Failed to start SSH tunnel {tunnel_id} for pod {pod_id}. {err_msg}")


def _terminate_tunnel_process(info: Dict[str, Any], tdir: Path, pod_id: str) -> bool:
  pid = info.get("pid")
  if pid and is_pid_alive(pid):
    try:
      os.kill(pid, signal.SIGTERM)
      for _ in range(15):
        if not is_pid_alive(pid):
          break
        time.sleep(0.2)
      if is_pid_alive(pid):
        os.kill(pid, signal.SIGKILL)
    except OSError:
      pass

  shutil.rmtree(tdir, ignore_errors=True)
  _cleanup_empty_pod_dir(pod_id)
  return True


def stop_tunnels_for_pod(
  pod_id: str,
  direction: Optional[str] = None,
  local_port: Optional[int] = None,
  remote_port: Optional[int] = None
) -> List[Dict[str, Any]]:
  """Stops active tunnel daemons for a pod, optionally filtered by direction/ports."""
  active = list_active_tunnels(pod_id=pod_id)
  stopped = []
  for info in active:
    if direction is not None and info.get("direction") != direction:
      continue
    if local_port is not None and int(info.get("local_port", -1)) != int(local_port):
      continue
    if remote_port is not None and int(info.get("remote_port", -1)) != int(remote_port):
      continue

    tunnel_id = info.get("tunnel_id") or make_tunnel_id(
      info.get("direction", "local"),
      int(info.get("local_port", 0)),
      int(info.get("remote_port", 0))
    )
    tdir = get_tunnel_dir(pod_id, tunnel_id)
    _terminate_tunnel_process(info, tdir, pod_id)
    stopped.append(info)
  return stopped


def run_worker(args: argparse.Namespace) -> None:
  """Entrypoint for the background SSH tunnel worker process."""
  pod_id = args.pod_id
  host = args.host
  port = int(args.port)
  direction = args.direction
  local_port = int(args.local_port)
  remote_port = int(args.remote_port)
  bind_address = getattr(args, "bind_address", "127.0.0.1") or "127.0.0.1"
  target_host = getattr(args, "target_host", "127.0.0.1") or "127.0.0.1"
  private_key_path = getattr(args, "private_key_path", None)
  ssh_config_path = getattr(args, "ssh_config_path", None)

  tunnel_id = make_tunnel_id(direction, local_port, remote_port)
  tdir = get_tunnel_dir(pod_id, tunnel_id)
  tdir.mkdir(parents=True, exist_ok=True)
  meta_file = tdir / "meta.json"
  (tdir / "pid").write_text(str(os.getpid()))

  tunnel_cmd = build_tunnel_ssh_cmd(
    host=host,
    port=port,
    direction=direction,
    local_port=local_port,
    remote_port=remote_port,
    bind_address=bind_address,
    target_host=target_host,
    private_key_path=private_key_path,
    ssh_config_path=ssh_config_path
  )

  tunnel_proc = subprocess.Popen(
    tunnel_cmd,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL
  )

  # Wait for SSH handshake + port-forward setup (-L/-R) to settle before publishing meta.json
  grace_deadline = time.time() + DEFAULT_STARTUP_GRACE_SECONDS
  while time.time() < grace_deadline:
    if tunnel_proc.poll() is not None:
      sys.exit(f"Tunnel process exited with code {tunnel_proc.returncode}")
    time.sleep(0.2)

  meta = {
    "pid": os.getpid(),
    "pod_id": pod_id,
    "tunnel_id": tunnel_id,
    "direction": direction,
    "host": host,
    "port": port,
    "local_port": local_port,
    "remote_port": remote_port,
    "bind_address": bind_address,
    "target_host": target_host,
    "started_at": int(time.time())
  }
  meta_file.write_text(json.dumps(meta, indent=2))

  def handle_term(signum, frame):
    try:
      if tunnel_proc.poll() is None:
        tunnel_proc.terminate()
    except Exception:
      pass
    _cleanup_tunnel_dir(tdir, pod_id, preserve_nonempty_log=False)
    sys.exit(0)

  signal.signal(signal.SIGTERM, handle_term)
  signal.signal(signal.SIGINT, handle_term)

  exit_code = None
  while True:
    ret = tunnel_proc.poll()
    if ret is not None:
      exit_code = ret
      break
    time.sleep(2.0)

  print(f"Tunnel process exited unexpectedly with code {exit_code}", file=sys.stderr)
  _cleanup_tunnel_dir(tdir, pod_id, preserve_nonempty_log=True)
  sys.exit(exit_code or 1)


def main() -> None:
  parser = argparse.ArgumentParser(description="XPU Shell SSH Tunnel Manager Worker")
  subparsers = parser.add_subparsers(dest="command")

  worker_parser = subparsers.add_parser("worker")
  worker_parser.add_argument("--pod-id", required=True)
  worker_parser.add_argument("--host", required=True)
  worker_parser.add_argument("--port", required=True, type=int)
  worker_parser.add_argument("--direction", required=True, choices=["local", "remote"])
  worker_parser.add_argument("--local-port", required=True, type=int)
  worker_parser.add_argument("--remote-port", required=True, type=int)
  worker_parser.add_argument("--bind-address", default="127.0.0.1")
  worker_parser.add_argument("--target-host", default="127.0.0.1")
  worker_parser.add_argument("--private-key-path", default=None)
  worker_parser.add_argument("--ssh-config-path", default=None)

  args = parser.parse_args()
  if args.command == "worker":
    run_worker(args)
  else:
    parser.print_help()


if __name__ == "__main__":
  main()
