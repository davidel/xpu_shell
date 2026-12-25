import argparse
import os
import sys
import runpod

from xpu_shell.cli_utils import preprocess_argv
from xpu_shell.commands.catalog import cmd_gpus, cmd_templates, register_catalog_parsers
from xpu_shell.commands.files import cmd_cp, register_file_parsers
from xpu_shell.commands.instances import (
    cmd_create,
    cmd_info,
    cmd_list,
    cmd_stop,
    cmd_terminate,
    cmd_wait,
    register_instance_parsers
)
from xpu_shell.commands.jobs import (
    cmd_exec,
    cmd_kill,
    cmd_logs,
    cmd_ps,
    cmd_run,
    register_job_parsers
)
from xpu_shell.commands.network import cmd_proxy, cmd_tunnel, register_network_parsers
from xpu_shell.providers import parse_instance_identifier, resolve_provider


COMMAND_DISPATCH = {
    "create": cmd_create,
    "wait": cmd_wait,
    "run": cmd_run,
    "cp": cmd_cp,
    "rsync": cmd_cp,
    "list": cmd_list,
    "info": cmd_info,
    "stop": cmd_stop,
    "terminate": cmd_terminate,
    "gpus": cmd_gpus,
    "templates": cmd_templates,
    "exec": cmd_exec,
    "ps": cmd_ps,
    "logs": cmd_logs,
    "kill": cmd_kill,
    "proxy": cmd_proxy,
    "tunnel": cmd_tunnel,
}


def main(args=None):
  if args is not None and args and (args[0].endswith(".py") or args[0] in ("runpod-shell", "cli.py")):
    args = args[1:]
  raw_args = list(args) if args is not None else sys.argv[1:]
  raw_args = preprocess_argv(raw_args)

  # Pass 1: Early provider resolution
  pre_parser = argparse.ArgumentParser(add_help=False)
  pre_parser.add_argument("--provider", default=None)
  pre_parser.add_argument("--offer-id", default=None)
  pre_parser.add_argument("--ssh-key-id", default=None)
  pre_parser.add_argument("--datacenter", default=None)
  pre_parser.add_argument("--executor-id", default=None)
  pre_parser.add_argument("-p", "--pod", default=None)
  pre_parser.add_argument("--api-key", default=None)
  pre_args, remaining_args = pre_parser.parse_known_args(raw_args)

  target_id = pre_args.pod
  if not target_id and remaining_args:
    for token in remaining_args:
      if not token.startswith("-"):
        prov, _ = parse_instance_identifier(token)
        if prov or (token.isdigit() and len(token) >= 4):
          target_id = token
          break

  provider = resolve_provider(args=pre_args, instance_id=target_id)

  parser = argparse.ArgumentParser(
      prog="xpu-shell",
      description="Manage AI accelerator instances (RunPod, Vast.ai, Spheron, CloudRift, Lium, AWS, GCP) with remote execution and job supervision."
  )
  parser.add_argument(
      "--api-key",
      help="API Key (can also be set via RUNPOD_API_KEY, VAST_API_KEY, SPHERON_API_KEY, CLOUDRIFT_API_KEY, or LIUM_API_KEY environment variable)"
  )

  subparser_parent = argparse.ArgumentParser(add_help=False)
  subparser_parent.add_argument(
      "--provider",
      help="Target provider ('runpod', 'vast', 'spheron', 'cloudrift', 'lium', 'aws', or 'gcp'). Default: auto-detect or runpod.",
      default=None
  )
  subparser_parent.add_argument(
      "--api-key",
      help="API Key (can also be set via RUNPOD_API_KEY, VAST_API_KEY, SPHERON_API_KEY, CLOUDRIFT_API_KEY, or LIUM_API_KEY environment variable)",
      default=argparse.SUPPRESS
  )

  subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommands")
  register_instance_parsers(subparsers, subparser_parent, provider)
  register_job_parsers(subparsers, subparser_parent)
  register_file_parsers(subparsers, subparser_parent)
  register_catalog_parsers(subparsers, subparser_parent)
  register_network_parsers(subparsers, subparser_parent)

  parsed_args = parser.parse_args(raw_args)

  # Set API Key and resolve provider
  target_id = getattr(parsed_args, "pod", None) or getattr(parsed_args, "pod_id", None) or target_id
  provider = resolve_provider(args=parsed_args, instance_id=target_id)

  if parsed_args.api_key:
    if provider.name == "vast":
      os.environ["VAST_API_KEY"] = parsed_args.api_key
    elif provider.name == "spheron":
      os.environ["SPHERON_API_KEY"] = parsed_args.api_key
    elif provider.name == "cloudrift":
      os.environ["CLOUDRIFT_API_KEY"] = parsed_args.api_key
    elif provider.name == "lium":
      os.environ["LIUM_API_KEY"] = parsed_args.api_key
    else:
      runpod.api_key = parsed_args.api_key
  elif not runpod.api_key:
    runpod.api_key = os.environ.get("RUNPOD_API_KEY")

  if provider.name == "runpod" and not runpod.api_key:
    parser.error(
        "RunPod API key must be provided via --api-key or the RUNPOD_API_KEY environment variable."
    )

  handler = COMMAND_DISPATCH.get(parsed_args.command)
  if handler:
    handler(parsed_args)


if __name__ == "__main__":
  main()
