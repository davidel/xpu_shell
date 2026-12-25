import argparse
import os
import sys
import runpod

from xpu_shell.cli_utils import ParseEnv, resolve_instance_ssh_endpoint, resolve_instance_ssh_user
from xpu_shell.container_setup import parse_env_file
from xpu_shell.providers import resolve_provider
from xpu_shell.proxy_manager import get_active_proxy_info
from xpu_shell.runpod_helpers import get_pod_ssh_endpoint
from xpu_shell.ssh_runner import (
    execute_remote_command,
    execute_remote_script,
    find_ssh_private_key,
    kill_remote_job,
    list_remote_jobs,
    view_remote_logs
)
from xpu_shell.state import (
    clear_last_job_id_if_match,
    fatal,
    get_last_job_id,
    get_last_job_id_file,
    get_last_pod_id,
    get_last_pod_id_file,
    resolve_pod_id,
    save_last_job_id,
    save_last_pod_id
)


def cmd_exec(args):
  if getattr(args, "maybe_script", None):
    target_pod_id = getattr(args, "pod", None) or args.script_or_pod
    script_path = args.maybe_script
    if target_pod_id:
      save_last_pod_id(target_pod_id)
  else:
    explicit_pod = getattr(args, "pod", None)
    if explicit_pod:
      save_last_pod_id(explicit_pod)
    target_pod_id = explicit_pod or get_last_pod_id()
    script_path = getattr(args, "script_or_pod", None) or getattr(args, "script", None)

  if not target_pod_id:
    fatal(
        f"No pod ID specified and no previous pod ID found in {get_last_pod_id_file()}. "
        "Please specify -p/--pod <pod_id>."
    )

  verbose = getattr(args, "verbose", False)
  ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
  ssh_user = resolve_instance_ssh_user(target_pod_id, args)

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  wait_setup = not getattr(args, "no_wait_for_setup", False)

  extra_env = {}
  env_files = getattr(args, "env_files", None) or []
  if isinstance(env_files, str):
    env_files = [env_files]
  for ef in env_files:
    if ef:
      extra_env.update(parse_env_file(ef))

  if getattr(args, "env", None):
    extra_env.update(args.env)

  proxy_info = get_active_proxy_info(target_pod_id)
  if proxy_info and proxy_info.get("env"):
    for k, v in proxy_info["env"].items():
      if k not in extra_env:
        extra_env[k] = v

  res = execute_remote_script(
      host=ssh_host,
      port=ssh_port,
      script_path=script_path,
      script_args=getattr(args, "script_args", "") or "",
      detach=getattr(args, "detach", False),
      private_key_path=priv_key,
      wait_for_setup_flag=wait_setup,
      ssh_timeout=getattr(args, "ssh_timeout", 180),
      ssh_config_path=getattr(args, "ssh_config", None),
      extra_env=extra_env if extra_env else None,
      verbose=verbose,
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )
  if getattr(args, "detach", False) and res.get("job_id"):
    save_last_job_id(res["job_id"])
  if not getattr(args, "detach", False) and res.get("exit_code", 0) != 0:
    sys.exit(res["exit_code"])


def cmd_run(args):
  target_pod_id = resolve_pod_id(args)

  cmd_tokens = getattr(args, "cmd", None) or []
  if cmd_tokens and cmd_tokens[0] == "--":
    cmd_tokens = cmd_tokens[1:]

  if not cmd_tokens:
    fatal("No command specified. Usage: runpod-shell run [OPTIONS] <command> [args...]")

  verbose = getattr(args, "verbose", False)
  ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
  ssh_user = resolve_instance_ssh_user(target_pod_id, args)

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  wait_setup = not getattr(args, "no_wait_for_setup", False)

  extra_env = {}
  env_files = getattr(args, "env_files", None) or []
  if isinstance(env_files, str):
    env_files = [env_files]
  for ef in env_files:
    if ef:
      extra_env.update(parse_env_file(ef))

  if getattr(args, "env", None):
    extra_env.update(args.env)

  proxy_info = get_active_proxy_info(target_pod_id)
  if proxy_info and proxy_info.get("env"):
    for k, v in proxy_info["env"].items():
      if k not in extra_env:
        extra_env[k] = v

  res = execute_remote_command(
      host=ssh_host,
      port=ssh_port,
      command_args=cmd_tokens,
      detach=getattr(args, "detach", False),
      private_key_path=priv_key,
      wait_for_setup_flag=wait_setup,
      ssh_timeout=getattr(args, "ssh_timeout", 180),
      ssh_config_path=getattr(args, "ssh_config", None),
      extra_env=extra_env if extra_env else None,
      use_shell=getattr(args, "use_shell", False),
      verbose=verbose,
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )
  if getattr(args, "detach", False) and res.get("job_id"):
    save_last_job_id(res["job_id"])

  if not getattr(args, "detach", False) and res.get("exit_code", 0) != 0:
    sys.exit(res["exit_code"])


def cmd_ps(args):
  target_pod_id = resolve_pod_id(args)
  print(f"Checking processes on pod '{target_pod_id}'...")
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
    fatal(f"Could not resolve SSH endpoint for pod '{target_pod_id}'.")

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  jobs = list_remote_jobs(
      ssh_host,
      ssh_port,
      private_key_path=priv_key,
      ssh_config_path=getattr(args, "ssh_config", None),
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )

  if not jobs:
    print(f"No managed jobs found on pod '{target_pod_id}'.")
    return

  jid_width = max(8, max((len(str(j.get("job_id", ""))) for j in jobs), default=8))
  sep_width = max(100, jid_width + 85)
  print(f"{'JOB ID':<{jid_width}} | {'PID':<8} | {'STATUS':<12} | {'STARTED':<20} | {'DURATION':<10} | {'SCRIPT':<18} | {'LOG FILE'}")
  print("-" * sep_width)
  for j in jobs:
    jid = j.get("job_id", "N/A")
    pid = str(j.get("pid", "N/A"))
    status = j.get("status", "N/A")
    started = j.get("started_at_iso", "N/A")
    dur = j.get("duration", "N/A")
    script = j.get("script", "N/A")
    log_f = j.get("log_file", "N/A")
    print(f"{jid:<{jid_width}} | {pid:<8} | {status:<12} | {started:<20} | {dur:<10} | {script:<18} | {log_f}")


def cmd_logs(args):
  explicit_job = getattr(args, "job", None)
  if getattr(args, "pod", None):
    target_pod_id = args.pod
    save_last_pod_id(target_pod_id)
    job_id = explicit_job or getattr(args, "arg1", None)
  elif getattr(args, "arg2", None):
    target_pod_id = args.arg1
    save_last_pod_id(target_pod_id)
    job_id = explicit_job or args.arg2
  elif getattr(args, "arg1", None):
    if explicit_job:
      target_pod_id = args.arg1
      save_last_pod_id(target_pod_id)
      job_id = explicit_job
    else:
      last_id = get_last_pod_id()
      if last_id and (args.arg1.startswith("job-") or args.arg1.isdigit()):
        target_pod_id = last_id
        job_id = args.arg1
      else:
        target_pod_id = args.arg1
        save_last_pod_id(target_pod_id)
        job_id = None
  else:
    target_pod_id = get_last_pod_id()
    job_id = explicit_job

  if job_id:
    save_last_job_id(job_id)
  else:
    job_id = get_last_job_id()

  if not target_pod_id:
    fatal(
        f"No pod ID specified and no previous pod ID found in {get_last_pod_id_file()}. "
        "Please specify -p/--pod <pod_id>."
    )

  verbose = getattr(args, "verbose", False)
  ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
  ssh_user = resolve_instance_ssh_user(target_pod_id, args)

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  view_remote_logs(
      host=ssh_host,
      port=ssh_port,
      job_id=job_id,
      tail_lines=args.tail,
      follow=args.follow,
      private_key_path=priv_key,
      ssh_config_path=getattr(args, "ssh_config", None),
      verbose=getattr(args, "verbose", False),
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )


def cmd_kill(args):
  explicit_job = getattr(args, "job", None)
  target_pod_id = getattr(args, "pod", None)
  target = explicit_job

  if getattr(args, "maybe_target", None):
    target_pod_id = target_pod_id or args.target_or_pod
    target = target or args.maybe_target
  elif getattr(args, "target_or_pod", None):
    if target:
      target_pod_id = target_pod_id or args.target_or_pod
    else:
      target = args.target_or_pod

  if target_pod_id:
    save_last_pod_id(target_pod_id)

  if not target:
    target = get_last_job_id()

  if not target:
    fatal(
        f"No job ID specified and no previous job ID found in {get_last_job_id_file()}. "
        "Please specify -j/--job <job_id>."
    )

  if not target_pod_id:
    target_pod_id = get_last_pod_id()

  if not target_pod_id:
    fatal(
        f"No pod ID specified and no previous pod ID found in {get_last_pod_id_file()}. "
        "Please specify -p/--pod <pod_id>."
    )

  verbose = getattr(args, "verbose", False)
  ssh_host, ssh_port = resolve_instance_ssh_endpoint(target_pod_id, args, verbose=verbose)
  ssh_user = resolve_instance_ssh_user(target_pod_id, args)

  priv_key = find_ssh_private_key(None, getattr(args, "ssh_private_key_path", None))
  kill_remote_job(
      host=ssh_host,
      port=ssh_port,
      target_id=target,
      signal_name=args.signal,
      timeout=getattr(args, "timeout", 30.0),
      private_key_path=priv_key,
      ssh_config_path=getattr(args, "ssh_config", None),
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )
  clear_last_job_id_if_match(target)


def register_job_parsers(subparsers, subparser_parent):
  exec_parser = subparsers.add_parser("exec", parents=[subparser_parent], help="Execute a local script on an active XPU instance via SSH")
  exec_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  exec_parser.add_argument("script_or_pod", help="Path to the local script to run, or pod ID if script follows")
  exec_parser.add_argument("maybe_script", nargs="?", default=None, help="Path to the local script to run (if pod ID was specified first)")
  exec_parser.add_argument("--script-args", dest="script_args", default="", help="String arguments to pass to the script")
  exec_parser.add_argument("-d", "--detach", dest="detach", action="store_true", help="Run the script in background on the pod without waiting")
  exec_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  exec_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  exec_parser.add_argument("--no-wait-for-setup", dest="no_wait_for_setup", action="store_true", help="Do not wait for container disk setup to finish before executing script")
  exec_parser.add_argument("--ssh-timeout", dest="ssh_timeout", type=int, default=180, help="Max seconds to wait for SSH and setup readiness (default: %(default)s)")
  exec_parser.add_argument("-e", "--env", dest="env", action=ParseEnv, default={}, help="Environment variable to set for the remote script (KEY=VALUE or KEY to extract from local environment). Can be specified multiple times.")
  exec_parser.add_argument("--env-file", "--env_file", dest="env_files", action="append", default=[], help="Path to a file containing environment variables (KEY=VALUE format). Can be specified multiple times.")
  exec_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", default=False, help="Show detailed job information and connection progress")

  run_parser = subparsers.add_parser("run", parents=[subparser_parent], help="Run a command directly (binary + args) on an active XPU instance via SSH")
  run_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod (defaults to last created pod)")
  run_parser.add_argument("-d", "--detach", dest="detach", action="store_true", help="Run the command in background on the pod without waiting")
  run_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  run_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  run_parser.add_argument("--no-wait-for-setup", dest="no_wait_for_setup", action="store_true", help="Do not wait for container disk setup to finish before executing command")
  run_parser.add_argument("--ssh-timeout", dest="ssh_timeout", type=int, default=180, help="Max seconds to wait for SSH and setup readiness (default: %(default)s)")
  run_parser.add_argument("-e", "--env", dest="env", action=ParseEnv, default={}, help="Environment variable to set for the remote command (KEY=VALUE or KEY to extract from local environment). Can be specified multiple times.")
  run_parser.add_argument("--env-file", "--env_file", dest="env_files", action="append", default=[], help="Path to a file containing environment variables (KEY=VALUE format). Can be specified multiple times.")
  run_parser.add_argument("-s", "--shell", dest="use_shell", action="store_true", help="Execute command within a remote shell (enables wildcards, pipes, redirects)")
  run_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", default=False, help="Show detailed job information and connection progress")
  run_parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command line to execute directly on the remote pod (binary + args)")

  ps_parser = subparsers.add_parser("ps", parents=[subparser_parent], help="List remote processes and managed jobs on an XPU instance")
  ps_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod (defaults to last created pod)")
  ps_parser.add_argument("pod_id", nargs="?", default=None, help="The ID of the pod (optional, defaults to last created pod)")
  ps_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  ps_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")

  logs_parser = subparsers.add_parser("logs", parents=[subparser_parent], help="View remote logs of managed jobs on an XPU instance")
  logs_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod (defaults to last created pod)")
  logs_parser.add_argument("-j", "--job", dest="job", default=None, help="The Job ID or PID (defaults to last job ID)")
  logs_parser.add_argument("arg1", nargs="?", default=None, help="The ID of the pod, or Job ID/PID if pod is already specified or defaulted")
  logs_parser.add_argument("arg2", nargs="?", default=None, help="The Job ID or PID")
  logs_parser.add_argument("-n", "--tail", dest="tail", type=int, default=None, help="Number of lines to display from end of log")
  logs_parser.add_argument("-f", "--follow", dest="follow", action="store_true", help="Follow log output in real-time")
  logs_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  logs_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  logs_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", default=False, help="Show detailed job information and connection progress")

  kill_parser = subparsers.add_parser("kill", parents=[subparser_parent], help="Kill a remote job or process on an XPU instance")
  kill_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod (defaults to last created pod)")
  kill_parser.add_argument("-j", "--job", dest="job", default=None, help="The Job ID or PID to kill (defaults to last job ID)")
  kill_parser.add_argument("target_or_pod", nargs="?", default=None, help="The Job ID or PID to kill, or pod ID if target follows (optional, defaults to last job ID)")
  kill_parser.add_argument("maybe_target", nargs="?", default=None, help="The Job ID or PID to kill (if pod ID specified first)")
  kill_parser.add_argument("-s", "--signal", dest="signal", default="SIGTERM", help="Signal to send (e.g. SIGTERM, SIGKILL; default: %(default)s)")
  kill_parser.add_argument("-t", "--timeout", dest="timeout", type=float, default=30.0, help="Grace period in seconds before escalating SIGTERM to SIGKILL (default: %(default)s)")
  kill_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  kill_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
