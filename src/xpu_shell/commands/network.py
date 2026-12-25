import os
import time

from xpu_shell.cli_utils import resolve_instance_ssh_endpoint
from xpu_shell.proxy_manager import (
    get_active_proxy_info,
    list_active_proxies,
    start_proxy_for_pod,
    stop_proxy_for_pod
)
from xpu_shell.ssh_runner import find_ssh_private_key
from xpu_shell.state import fatal, resolve_pod_id
from xpu_shell.tunnel_manager import (
    list_active_tunnels,
    start_tunnel_for_pod,
    stop_tunnels_for_pod
)


def cmd_proxy(args):
  action = getattr(args, "proxy_action", None)

  if action == "start":
    target_pod_id = resolve_pod_id(args)
    verbose = getattr(args, "verbose", False)
    ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
    priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
    remote_port = getattr(args, "remote_port", 8080)
    allow_write = getattr(args, "allow_write", None)
    info = start_proxy_for_pod(
        pod_id=target_pod_id,
        host=ssh_host,
        port=ssh_port,
        remote_port=remote_port,
        private_key_path=priv_key,
        ssh_config_path=getattr(args, "ssh_config", None),
        allow_write=allow_write,
        verbose=verbose
    )
    print(f"Auth proxy active for pod '{target_pod_id}':")
    print(f"  Remote tunnel: 127.0.0.1:{info.get('remote_port')}")
    print(f"  Local proxy:   127.0.0.1:{info.get('local_port')}")
    print(f"  Routes:        {', '.join(info.get('routes', [])) or 'None'}")
    if info.get("env"):
      print("  Injected environment:")
      for k, v in info["env"].items():
        print(f"    {k}={v}")
  elif action == "stop":
    target_pod_id = resolve_pod_id(args)
    stopped = stop_proxy_for_pod(pod_id=target_pod_id)
    if stopped:
      print(f"Auth proxy stopped for pod '{target_pod_id}'.")
    else:
      print(f"No active auth proxy found for pod '{target_pod_id}'.")
  elif action == "status":
    target_pod_id = resolve_pod_id(args)
    info = get_active_proxy_info(target_pod_id)
    if info:
      uptime = int(time.time() - info.get("started_at", time.time()))
      print(f"Auth proxy status for pod '{target_pod_id}': ACTIVE (PID {info.get('pid')}, uptime {uptime}s)")
      print(f"  Remote tunnel: 127.0.0.1:{info.get('remote_port')}")
      print(f"  Local proxy:   127.0.0.1:{info.get('local_port')}")
      print(f"  Routes:        {', '.join(info.get('routes', [])) or 'None'}")
      if info.get("env"):
        print("  Injected environment:")
        for k, v in info["env"].items():
          print(f"    {k}={v}")
    else:
      print(f"Auth proxy status for pod '{target_pod_id}': INACTIVE")
  elif action == "list":
    proxies = list_active_proxies()
    if not proxies:
      print("No active auth proxies.")
      return
    print(f"{'POD ID':<25} {'REMOTE PORT':<12} {'LOCAL PORT':<12} {'ROUTES':<30} {'PID':<8}")
    print("-" * 90)
    for p in proxies:
      routes_str = ", ".join(p.get("routes", []))
      print(f"{p.get('pod_id'):<25} {p.get('remote_port'):<12} {p.get('local_port'):<12} {routes_str:<30} {p.get('pid'):<8}")


def _parse_forward_spec(spec: str, direction: str):
  parts = spec.split(":")
  if len(parts) == 2:
    src_port, dst_port = int(parts[0]), int(parts[1])
    bind_addr = "127.0.0.1"
    target_host = "127.0.0.1"
  elif len(parts) == 3:
    src_port, target_host, dst_port = int(parts[0]), parts[1] or "127.0.0.1", int(parts[2])
    bind_addr = "127.0.0.1"
  elif len(parts) == 4:
    bind_addr = parts[0] or "127.0.0.1"
    src_port, target_host, dst_port = int(parts[1]), parts[2] or "127.0.0.1", int(parts[3])
  else:
    raise ValueError(f"Invalid tunnel spec '{spec}'. Expected PORT:PORT or PORT:HOST:PORT.")

  if direction == "local":
    return direction, src_port, dst_port, bind_addr, target_host
  return direction, dst_port, src_port, bind_addr, target_host


def _resolve_tunnel_params(args, require_ports: bool):
  forward_local = getattr(args, "forward_local", None)
  forward_remote = getattr(args, "forward_remote", None)
  if forward_local and forward_remote:
    fatal("Cannot specify both -L/--forward-local and -R/--forward-remote in one command.", ValueError)

  bind_address = getattr(args, "bind_address", None) or "127.0.0.1"
  target_host = "127.0.0.1"

  if forward_local:
    try:
      direction, local_port, remote_port, spec_bind, target_host = _parse_forward_spec(forward_local, "local")
    except ValueError as e:
      fatal(str(e), ValueError)
    if getattr(args, "bind_address", None) is None:
      bind_address = spec_bind
    return direction, local_port, remote_port, bind_address, target_host

  if forward_remote:
    try:
      direction, local_port, remote_port, spec_bind, target_host = _parse_forward_spec(forward_remote, "remote")
    except ValueError as e:
      fatal(str(e), ValueError)
    if getattr(args, "bind_address", None) is None:
      bind_address = spec_bind
    return direction, local_port, remote_port, bind_address, target_host

  direction = getattr(args, "direction", None)
  local_port = getattr(args, "local_port", None)
  remote_port = getattr(args, "remote_port", None)

  if require_ports:
    if direction is None:
      direction = "local"
    if local_port is None and remote_port is None:
      fatal("Must specify --local-port/--remote-port or -L/-R when starting a tunnel.", ValueError)
    if local_port is None:
      local_port = remote_port
    if remote_port is None:
      remote_port = local_port

  return direction, local_port, remote_port, bind_address, target_host


def _format_tunnel_mapping(info: dict) -> str:
  direction = info.get("direction", "local")
  bind_addr = info.get("bind_address", "127.0.0.1")
  target_host = info.get("target_host", "127.0.0.1")
  local_port = info.get("local_port")
  remote_port = info.get("remote_port")
  if direction == "local":
    return f"local {bind_addr}:{local_port} -> remote {target_host}:{remote_port} (-L)"
  return f"remote {bind_addr}:{remote_port} -> local {target_host}:{local_port} (-R)"


def cmd_tunnel(args):
  action = getattr(args, "tunnel_action", None)

  if action == "start":
    target_pod_id = resolve_pod_id(args)
    verbose = getattr(args, "verbose", False)
    direction, local_port, remote_port, bind_address, target_host = _resolve_tunnel_params(args, require_ports=True)
    for p in (local_port, remote_port):
      if not (1 <= int(p) <= 65535):
        fatal(f"Port must be between 1 and 65535, got {p}.", ValueError)

    ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
    priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
    info = start_tunnel_for_pod(
        pod_id=target_pod_id,
        host=ssh_host,
        port=ssh_port,
        direction=direction,
        local_port=int(local_port),
        remote_port=int(remote_port),
        bind_address=bind_address,
        target_host=target_host,
        private_key_path=priv_key,
        ssh_config_path=getattr(args, "ssh_config", None),
        verbose=verbose
    )
    print(f"SSH tunnel '{info.get('tunnel_id')}' active for pod '{target_pod_id}':")
    print(f"  Mapping: {_format_tunnel_mapping(info)}")
    print(f"  PID:     {info.get('pid')}")
  elif action == "stop":
    target_pod_id = resolve_pod_id(args)
    direction, local_port, remote_port, _, _ = _resolve_tunnel_params(args, require_ports=False)
    stopped = stop_tunnels_for_pod(
        pod_id=target_pod_id,
        direction=direction,
        local_port=local_port,
        remote_port=remote_port
    )
    if stopped:
      for info in stopped:
        print(f"SSH tunnel '{info.get('tunnel_id')}' stopped for pod '{target_pod_id}'.")
    else:
      print(f"No matching active SSH tunnels found for pod '{target_pod_id}'.")
  elif action == "status":
    target_pod_id = resolve_pod_id(args)
    tunnels = list_active_tunnels(pod_id=target_pod_id)
    if not tunnels:
      print(f"SSH tunnel status for pod '{target_pod_id}': INACTIVE")
      return
    print(f"SSH tunnel status for pod '{target_pod_id}': ACTIVE ({len(tunnels)} tunnel(s))")
    for info in tunnels:
      uptime = int(time.time() - info.get("started_at", time.time()))
      print(f"  [{info.get('tunnel_id')}] PID {info.get('pid')}, uptime {uptime}s: {_format_tunnel_mapping(info)}")
  elif action == "list":
    tunnels = list_active_tunnels()
    if not tunnels:
      print("No active SSH tunnels.")
      return
    print(f"{'POD ID':<25} {'TUNNEL ID':<16} {'DIR':<8} {'LOCAL':<10} {'REMOTE':<10} {'PID':<8}")
    print("-" * 82)
    for t in tunnels:
      print(
          f"{t.get('pod_id'):<25} {t.get('tunnel_id'):<16} {t.get('direction'):<8} "
          f"{t.get('local_port'):<10} {t.get('remote_port'):<10} {t.get('pid'):<8}"
      )


def register_network_parsers(subparsers, subparser_parent):
  proxy_parser = subparsers.add_parser("proxy", parents=[subparser_parent], help="Manage auth-injecting proxies and SSH reverse tunnels for XPU instances")
  proxy_parser.add_argument("proxy_action", choices=["start", "stop", "status", "list"], help="Action to perform: start, stop, status, or list")
  proxy_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  proxy_parser.add_argument("--remote-port", type=int, default=8080, help="Port on the remote instance for the reverse tunnel (default: 8080)")
  proxy_parser.add_argument("--allow-write", default=None, help="Semicolon-separated path/bucket patterns permitted for write operations (e.g. 's3://my-bucket/checkpoints/*')")
  proxy_parser.add_argument("-i", "--ssh-private-key-path", dest="ssh_private_key_path", default=None, help="Path to SSH private key file")
  proxy_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file")
  proxy_parser.add_argument("-v", "--verbose", action="store_true", dest="verbose", default=False, help="Show detailed proxy and connection progress")

  tunnel_parser = subparsers.add_parser("tunnel", parents=[subparser_parent], help="Manage SSH port-forwarding tunnels (-L / -R) for XPU instances")
  tunnel_parser.add_argument("tunnel_action", choices=["start", "stop", "status", "list"], help="Action to perform: start, stop, status, or list")
  tunnel_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  tunnel_parser.add_argument("-d", "--direction", choices=["local", "remote"], default=None, help="Tunnel direction: 'local' (-L, workstation -> VM) or 'remote' (-R, VM -> workstation). Default: local")
  tunnel_parser.add_argument("-l", "--local-port", type=int, default=None, help="Port on the local workstation")
  tunnel_parser.add_argument("-r", "--remote-port", type=int, default=None, help="Port on the remote VM")
  tunnel_parser.add_argument("-L", "--forward-local", dest="forward_local", default=None, help="SSH local-to-remote spec: LOCAL_PORT:REMOTE_PORT or LOCAL_PORT:HOST:REMOTE_PORT")
  tunnel_parser.add_argument("-R", "--forward-remote", dest="forward_remote", default=None, help="SSH remote-to-local spec: REMOTE_PORT:LOCAL_PORT or REMOTE_PORT:HOST:LOCAL_PORT")
  tunnel_parser.add_argument("--bind-address", default=None, help="Bind address for the listening side of the tunnel (default: 127.0.0.1)")
  tunnel_parser.add_argument("-i", "--ssh-private-key-path", dest="ssh_private_key_path", default=None, help="Path to SSH private key file")
  tunnel_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file")
  tunnel_parser.add_argument("-v", "--verbose", action="store_true", dest="verbose", default=False, help="Show detailed tunnel and connection progress")
