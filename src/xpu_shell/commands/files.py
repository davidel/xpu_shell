import os
import shutil
import subprocess
import sys
import runpod

from xpu_shell.providers import resolve_provider
from xpu_shell.runpod_helpers import get_pod_ssh_endpoint
from xpu_shell.ssh_runner import (
    build_cp_cmd,
    build_rsync_cmd,
    find_ssh_private_key,
    resolve_ssh_config
)
from xpu_shell.state import fatal, resolve_pod_id, save_last_pod_id


def is_remote_path(path_str):
  if path_str.startswith(":"):
    return True
  if ":" in path_str:
    prefix, _ = path_str.split(":", 1)
    if not any(c in prefix for c in ("/\\")):
      return True
  return False


def cmd_cp(args):
  raw_paths = getattr(args, "paths", None) or []
  if len(raw_paths) < 2:
    fatal("cp requires at least one source and one destination. Usage: runpod-shell cp [OPTIONS] <source>... <dest>")

  sources = raw_paths[:-1]
  dest = raw_paths[-1]

  remote_sources = [s for s in sources if is_remote_path(s)]
  dest_is_remote = is_remote_path(dest)

  if remote_sources and dest_is_remote:
    fatal("Direct remote-to-remote copying between pods is not supported. Please copy to local first.")

  if not remote_sources and not dest_is_remote:
    fatal("At least one source or destination must be a remote pod path (e.g. ':/path' or '<pod_id>:/path').")

  pod_id_from_path = None
  for p in (remote_sources if remote_sources else [dest]):
    prefix, _ = p.split(":", 1)
    if prefix:
      pod_id_from_path = prefix
      break

  if pod_id_from_path:
    save_last_pod_id(pod_id_from_path)
  target_pod_id = pod_id_from_path or resolve_pod_id(args)

  if not getattr(args, "quiet", False):
    print(f"Fetching connection details for pod '{target_pod_id}'...")
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  if provider.name == "runpod":
    try:
      pod_info = runpod.get_pod(target_pod_id)
    except Exception as e:
      fatal(f"Failed to fetch pod info: {e}", exc=e.__class__)

    if not pod_info:
      fatal(f"Pod '{target_pod_id}' not found.", FileNotFoundError)

    ssh_host, ssh_port = get_pod_ssh_endpoint(pod_info)
    ssh_user = "root"
  else:
    try:
      inst = provider.get_instance(target_pod_id)
      ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
      ssh_user = getattr(inst, "ssh_user", None) or "root"
    except Exception as e:
      fatal(f"Failed to fetch instance info: {e}", exc=e.__class__)

  if not ssh_host or not ssh_port or ssh_port == "unknown":
    fatal(f"Could not resolve SSH endpoint for pod '{target_pod_id}'. Is the pod running and exposing port 22?")

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  ssh_cfg = resolve_ssh_config(getattr(args, "ssh_config", None))

  transformed_sources = []
  for s in sources:
    if is_remote_path(s):
      _, rem_path = s.split(":", 1)
      transformed_sources.append(f"{ssh_user}@{ssh_host}:{rem_path}")
    else:
      transformed_sources.append(s)

  if dest_is_remote:
    _, rem_path = dest.split(":", 1)
    transformed_dest = f"{ssh_user}@{ssh_host}:{rem_path}"
  else:
    transformed_dest = dest

  use_rsync = getattr(args, "rsync", False) or getattr(args, "command", "") == "rsync"
  if use_rsync:
    if not shutil.which("rsync"):
      fatal("Host 'rsync' command not found. Please ensure rsync is installed on your system.")

    copy_cmd = build_rsync_cmd(
        sources=transformed_sources,
        dest=transformed_dest,
        port=ssh_port,
        recursive=getattr(args, "recursive", False),
        archive=getattr(args, "archive", False),
        preserve=getattr(args, "preserve", False),
        compress=getattr(args, "compress", True),
        delete=getattr(args, "delete", False),
        exclude=getattr(args, "exclude", None),
        dry_run=getattr(args, "dry_run", False),
        quiet=getattr(args, "quiet", False),
        verbose=getattr(args, "verbose", False),
        private_key_path=priv_key,
        ssh_config_path=ssh_cfg
    )
    cmd_name = "rsync"
  else:
    copy_cmd = build_cp_cmd(
        sources=transformed_sources,
        dest=transformed_dest,
        port=ssh_port,
        recursive=getattr(args, "recursive", False),
        preserve=getattr(args, "preserve", False),
        quiet=getattr(args, "quiet", False),
        private_key_path=priv_key,
        ssh_config_path=ssh_cfg
    )
    cmd_name = "scp"

  try:
    res = subprocess.run(copy_cmd)
    if res.returncode != 0:
      sys.exit(res.returncode)
  except FileNotFoundError:
    fatal(f"Host '{cmd_name}' command not found. Please ensure {cmd_name} is installed on your system.")


def register_file_parsers(subparsers, subparser_parent):
  cp_parser = subparsers.add_parser("cp", parents=[subparser_parent], help="Copy files or directories between a local path and an XPU instance via SCP or Rsync")
  cp_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  cp_parser.add_argument("-r", "-R", "--recursive", dest="recursive", action="store_true", help="Recursively copy entire directories")
  cp_parser.add_argument("-P", "--preserve", dest="preserve", action="store_true", help="Preserves modification times, access times, and modes from original file")
  cp_parser.add_argument("-q", "--quiet", dest="quiet", action="store_true", help="Quiet mode: disables progress meter and non-fatal messages")
  cp_parser.add_argument("--rsync", "--sync", dest="rsync", action="store_true", help="Use rsync over SSH instead of SCP (faster incremental directory sync and compression)")
  cp_parser.add_argument("-a", "--archive", dest="archive", action="store_true", default=False, help="Archive mode (rsync mode, equals -rlptgoD)")
  cp_parser.add_argument("-z", "--compress", dest="compress", action="store_true", default=True, help="Compress file data during transfer (rsync mode, default: True)")
  cp_parser.add_argument("--no-compress", dest="compress", action="store_false", help="Disable compression during transfer (rsync mode)")
  cp_parser.add_argument("--delete", dest="delete", action="store_true", help="Delete extraneous files from destination (rsync mode)")
  cp_parser.add_argument("--exclude", dest="exclude", action="append", default=[], help="Exclude files matching PATTERN (rsync mode, can be specified multiple times)")
  cp_parser.add_argument("-n", "--dry-run", dest="dry_run", action="store_true", help="Perform a trial run with no changes made (rsync mode)")
  cp_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", help="Verbose output (rsync mode)")
  cp_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  cp_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  cp_parser.add_argument("paths", nargs="+", help="Source and destination paths (e.g. local_file.txt :/workspace/ or :/workspace/data.csv ./)")

  rsync_parser = subparsers.add_parser("rsync", parents=[subparser_parent], help="Synchronize files or directories between a local path and an XPU instance via rsync over SSH")
  rsync_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  rsync_parser.add_argument("-a", "--archive", dest="archive", action="store_true", default=True, help="Archive mode (default: True, equals -rlptgoD)")
  rsync_parser.add_argument("--no-archive", dest="archive", action="store_false", help="Disable archive mode")
  rsync_parser.add_argument("-r", "-R", "--recursive", dest="recursive", action="store_true", help="Recursively sync directories")
  rsync_parser.add_argument("-P", "--preserve", dest="preserve", action="store_true", help="Preserve modification times, access times, and modes")
  rsync_parser.add_argument("-z", "--compress", dest="compress", action="store_true", default=True, help="Compress file data during transfer (default: True)")
  rsync_parser.add_argument("--no-compress", dest="compress", action="store_false", help="Disable compression during transfer")
  rsync_parser.add_argument("--delete", dest="delete", action="store_true", help="Delete extraneous files from destination")
  rsync_parser.add_argument("--exclude", dest="exclude", action="append", default=[], help="Exclude files matching PATTERN (can be specified multiple times)")
  rsync_parser.add_argument("-n", "--dry-run", dest="dry_run", action="store_true", help="Perform a trial run with no changes made")
  rsync_parser.add_argument("-q", "--quiet", dest="quiet", action="store_true", help="Quiet mode: disables progress meter and messages")
  rsync_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", help="Verbose output")
  rsync_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  rsync_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  rsync_parser.add_argument("paths", nargs="+", help="Source and destination paths (e.g. ./src/ :/workspace/src/ or :/workspace/data/ ./data/)")
