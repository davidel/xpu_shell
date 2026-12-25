import argparse
import os
import sys
import time
import runpod

from xpu_shell.providers import resolve_provider
from xpu_shell.runpod_helpers import get_pod_ssh_endpoint
from xpu_shell.state import fatal


class ParseEnv(argparse.Action):

  def __call__(self, parser, namespace, values, option_string=None):
    env_dict = getattr(namespace, self.dest)
    if env_dict is None or not isinstance(env_dict, dict):
      env_dict = {}
    if isinstance(values, str):
      values = [values]
    for val in values:
      if "=" in val:
        k, v = val.split("=", 1)
        k = k.strip()
        if not k:
          parser.error(f"Invalid environment variable format: '{val}'. Key cannot be empty.")
        env_dict[k] = v
      else:
        k = val.strip()
        if not k:
          parser.error(f"Invalid environment variable format: '{val}'. Key cannot be empty.")
        if k in os.environ:
          env_dict[k] = os.environ[k]
        else:
          parser.error(f"Environment variable '{k}' is not set in the local environment.")
    setattr(namespace, self.dest, env_dict)


def preprocess_argv(argv):
  if not argv:
    return argv
  try:
    exec_idx = argv.index("exec")
  except ValueError:
    return argv

  prefix = argv[:exec_idx + 1]
  sub_args = argv[exec_idx + 1:]

  flags_0 = {"-d", "--detach", "--no-wait-for-setup", "-v", "--verbose", "-h", "--help"}
  opts_1 = {
      "-p",
      "--pod",
      "-j",
      "--job",
      "--script-args",
      "--ssh-private-key-path",
      "--ssh-config",
      "--ssh-timeout",
      "--env-file",
      "--env_file"
  }

  has_pod_opt = any(a in ("-p", "--pod") or a.startswith("--pod=") or a.startswith("-p=") for a in sub_args)
  has_env_flag = any(a in ("-e", "--env") for a in sub_args)
  if not has_env_flag:
    return argv

  new_sub = []
  i = 0
  n = len(sub_args)
  env_tokens = []
  standalone_positionals = []

  while i < n:
    arg = sub_args[i]
    if arg in flags_0:
      new_sub.append(arg)
      i += 1
    elif any(arg == opt or arg.startswith(opt + "=") for opt in opts_1):
      new_sub.append(arg)
      if "=" not in arg and i + 1 < n and not sub_args[i + 1].startswith("-"):
        new_sub.append(sub_args[i + 1])
        i += 1
      i += 1
    elif arg in ("-e", "--env"):
      i += 1
      while i < n and not sub_args[i].startswith("-"):
        env_tokens.append(sub_args[i])
        i += 1
    else:
      standalone_positionals.append(arg)
      i += 1

  positionals_from_env = []
  real_env_vars = []

  if has_pod_opt:
    if not standalone_positionals and env_tokens:
      positionals_from_env.append(env_tokens[-1])
      real_env_vars = env_tokens[:-1]
    else:
      real_env_vars = env_tokens
  else:
    if len(standalone_positionals) >= 2:
      real_env_vars = env_tokens
    elif len(standalone_positionals) == 1:
      real_env_vars = env_tokens
    else:
      if env_tokens:
        script_tok = env_tokens[-1]
        remaining = env_tokens[:-1]
        if remaining:
          cand = remaining[-1]
          if "=" not in cand and cand not in os.environ:
            positionals_from_env = [cand, script_tok]
            real_env_vars = remaining[:-1]
          else:
            positionals_from_env = [script_tok]
            real_env_vars = remaining
        else:
          positionals_from_env = [script_tok]
          real_env_vars = []

  result = prefix + new_sub
  for ev in real_env_vars:
    result.extend(["-e", ev])
  result.extend(standalone_positionals)
  result.extend(positionals_from_env)
  return result


def format_uptime(seconds):
  if seconds is None or seconds < 0:
    return "N/A"
  seconds = int(seconds)
  days = seconds // 86400
  hours = (seconds % 86400) // 3600
  minutes = (seconds % 3600) // 60
  secs = seconds % 60
  parts = []
  if days > 0:
    parts.append(f"{days}d")
  if hours > 0 or days > 0:
    parts.append(f"{hours}h")
  if minutes > 0 or hours > 0 or days > 0:
    parts.append(f"{minutes}m")
  parts.append(f"{secs}s")
  return " ".join(parts)


_SSH_USER_CACHE = {}


def resolve_instance_ssh_endpoint(target_pod_id, args, verbose=False):
  if verbose:
    print(f"Fetching connection details for pod '{target_pod_id}'...", file=sys.stderr)
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  if provider.name == "runpod":
    try:
      pod_info = runpod.get_pod(target_pod_id)
    except Exception as e:
      fatal(f"Failed to fetch pod info: {e}", exc=e.__class__)
    if not pod_info:
      fatal(f"Pod '{target_pod_id}' not found.", FileNotFoundError)
    ssh_host, ssh_port = get_pod_ssh_endpoint(pod_info)
    _SSH_USER_CACHE[str(target_pod_id)] = "root"
  else:
    try:
      inst = provider.get_instance(target_pod_id)
      ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
      _SSH_USER_CACHE[str(target_pod_id)] = getattr(inst, "ssh_user", None) or "root"
    except Exception as e:
      fatal(f"Failed to fetch instance info: {e}", exc=e.__class__)

  if not ssh_host or not ssh_port or ssh_port == "unknown":
    fatal(f"Could not resolve SSH endpoint for pod '{target_pod_id}'. Is the pod running and exposing port 22?")
  return ssh_host, ssh_port


def resolve_instance_ssh_user(target_pod_id, args):
  if str(target_pod_id) in _SSH_USER_CACHE:
    return _SSH_USER_CACHE[str(target_pod_id)]
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  if provider.name == "runpod":
    return "root"
  try:
    inst = provider.get_instance(target_pod_id)
    user = getattr(inst, "ssh_user", None) or "root"
    _SSH_USER_CACHE[str(target_pod_id)] = user
    return user
  except Exception:
    return "root"


BOOTING_STATUSES = {"CREATING", "INITIALIZING", "PENDING", "STARTING", "DEPLOYING"}
TERMINAL_FAILURE_STATUSES = {"TERMINATED", "FAILED", "DEAD", "DELETED", "CREATION_FAILED", "BROKEN"}


def _is_instance_ssh_ready(provider, inst):
  """Return True when the instance has a usable direct SSH endpoint."""
  if not inst or not inst.ssh_host or not inst.ssh_port or inst.ssh_port == "unknown":
    return False
  checker = getattr(provider, "is_ssh_ready", None)
  if callable(checker):
    res = checker(inst)
    if isinstance(res, bool):
      return res
  return True


def wait_for_instance_ready(provider, instance_id, timeout=900, verbose=False):
  start_poll = time.time()
  last_status = None
  waiting_ssh_printed = False
  inst = None
  while time.time() - start_poll < timeout:
    try:
      inst = provider.get_instance(instance_id)
    except Exception as e:
      if verbose:
        print(f"Error querying instance '{instance_id}': {e}", file=sys.stderr)
      time.sleep(5)
      continue

    if not inst:
      time.sleep(5)
      continue

    status = inst.status or "UNKNOWN"
    if status in TERMINAL_FAILURE_STATUSES:
      if provider.name == "runpod":
        fatal(f"Pod initialization failed with status: {status}")
      else:
        fatal(f"Instance initialization failed with status: {status}")

    if status != last_status:
      last_status = status
      if provider.name == "runpod":
        print(f"Pod status: {status}")
      else:
        print(f"Instance status: {status}")

    if status == "RUNNING":
      if _is_instance_ssh_ready(provider, inst):
        return inst
      if not waiting_ssh_printed:
        print("Waiting for direct SSH endpoint...")
        waiting_ssh_printed = True

    time.sleep(5)

  current_status = inst.status if inst else (last_status or "UNKNOWN")
  if current_status in BOOTING_STATUSES or (current_status == "RUNNING" and not _is_instance_ssh_ready(provider, inst)):
    unit_name = "Pod" if provider.name == "runpod" else "Instance"
    print(
        f"\nTimed out waiting for {unit_name.lower()} '{instance_id}' to become ready after {timeout} seconds.\n"
        f"The {unit_name.lower()} is still provisioning/booting (current status: {current_status}).\n"
        f"Run 'xpu-shell wait -p {instance_id}' to continue waiting and finish setup once ready.",
        file=sys.stderr
    )
    return None

  if provider.name == "runpod":
    fatal(f"Timed out waiting for pod '{instance_id}' to become ready after {timeout} seconds.")
  else:
    fatal(f"Timed out waiting for {provider.name.title()} instance '{instance_id}' to become ready after {timeout} seconds.")
