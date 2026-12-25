import os
from pathlib import Path
import re
from typing import Optional, Tuple

from xpu_shell.providers.base import (
    BaseProvider,
    Instance,
    Template,
    parse_template_identifier,
    format_template_identifier,
    parse_ssh_command,
    parse_duration_hours,
    format_duration_hours,
    format_expiration,
    get_instance_context
)
from xpu_shell.providers.runpod_provider import RunPodProvider
from xpu_shell.providers.vast_provider import VastProvider
from xpu_shell.providers.spheron_provider import SpheronProvider
from xpu_shell.providers.cloudrift_provider import CloudRiftProvider
from xpu_shell.providers.lium_provider import LiumProvider
from xpu_shell.providers.aws_provider import AWSProvider
from xpu_shell.providers.gcp_provider import GCPProvider


CONFIG_DIR = Path.home() / ".config" / "xpu_shell"
LAST_PROVIDER_FILE = CONFIG_DIR / ".last_provider"


def get_last_provider_file() -> Path:
  custom_dir = os.environ.get("XPU_SHELL_CONFIG_DIR") or os.environ.get("RUNPOD_SHELL_CONFIG_DIR")
  if custom_dir:
    return Path(custom_dir) / ".last_provider"
  return LAST_PROVIDER_FILE



def save_last_provider(provider_name: str) -> None:
  try:
    target_file = get_last_provider_file()
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(str(provider_name).strip().lower())
  except Exception:
    pass


def get_last_provider() -> Optional[str]:
  try:
    target_file = get_last_provider_file()
    if target_file.exists():
      content = target_file.read_text().strip().lower()
      if content:
        return content
  except Exception:
    pass
  return None


def get_provider(name: str = "runpod", api_key: Optional[str] = None, **kwargs) -> BaseProvider:
  norm = (name or "runpod").strip().lower()
  if norm in ("runpod", "rp"):
    return RunPodProvider(api_key=api_key)
  elif norm in ("vast", "vastai", "vast.ai"):
    return VastProvider(api_key=api_key)
  elif norm in ("spheron", "spheron-ai", "spheron.network"):
    return SpheronProvider(api_key=api_key)
  elif norm in ("cloudrift", "cr", "cloudrift-ai", "cloudrift.ai"):
    return CloudRiftProvider(api_key=api_key)
  elif norm in ("lium", "lium.io", "lium-ai"):
    return LiumProvider(api_key=api_key)
  elif norm in ("aws", "ec2", "aws-ec2"):
    return AWSProvider(
        api_key=api_key,
        region=kwargs.get("region"),
        profile=kwargs.get("profile")
    )
  elif norm in ("gcp", "gce", "google", "google-cloud"):
    return GCPProvider(
        api_key=api_key,
        project=kwargs.get("project"),
        zone=kwargs.get("zone")
    )
  else:
    raise ValueError(
        f"Unknown provider '{name}'. Supported providers: "
        "'runpod', 'vast', 'spheron', 'cloudrift', 'lium', 'aws', 'gcp'."
    )


def parse_instance_identifier(raw_id: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
  if not raw_id:
    return None, None
  raw_id = str(raw_id).strip()
  if ":" in raw_id:
    prov, pid = raw_id.split(":", 1)
    if prov.lower() in (
        "runpod", "rp", "vast", "vastai", "spheron",
        "cloudrift", "cr", "lium", "aws", "ec2", "gcp", "gce", "google", "google-cloud"
    ):
      return prov.lower(), pid
  return None, raw_id


def resolve_provider(args=None, instance_id: Optional[str] = None) -> BaseProvider:
  prov_kwargs = {}
  if args:
    if getattr(args, "region", None) is not None:
      prov_kwargs["region"] = args.region
    if getattr(args, "aws_profile", None) is not None:
      prov_kwargs["profile"] = args.aws_profile
    if getattr(args, "project", None) is not None:
      prov_kwargs["project"] = args.project
    if getattr(args, "zone", None) is not None:
      prov_kwargs["zone"] = args.zone

  # 1. Explicit CLI argument
  cli_provider = getattr(args, "provider", None) if args else None
  if cli_provider:
    api_key = getattr(args, "api_key", None) if args else None
    return get_provider(cli_provider, api_key=api_key, **prov_kwargs)

  # 2. Provider-specific CLI arguments
  if getattr(args, "ssh_key_id", None) is not None:
    api_key = getattr(args, "api_key", None) if args else None
    return get_provider("spheron", api_key=api_key)

  if getattr(args, "datacenter", None) is not None:
    api_key = getattr(args, "api_key", None) if args else None
    return get_provider("cloudrift", api_key=api_key)

  if getattr(args, "executor_id", None) is not None:
    api_key = getattr(args, "api_key", None) if args else None
    return get_provider("lium", api_key=api_key)

  if getattr(args, "offer_id", None) is not None:
    api_key = getattr(args, "api_key", None) if args else None
    return get_provider("vast", api_key=api_key)

  if (
      getattr(args, "instance_type", None) is not None
      or getattr(args, "subnet_id", None) is not None
      or getattr(args, "security_group_id", None) is not None
      or getattr(args, "aws_profile", None) is not None
  ):
    return get_provider("aws", **prov_kwargs)

  if (
      getattr(args, "project", None) is not None
      or getattr(args, "zone", None) is not None
      or getattr(args, "machine_type", None) is not None
  ):
    return get_provider("gcp", **prov_kwargs)

  # 3. Prefixed instance identifier e.g. "vast:12345" or "spheron:xyz" or "cloudrift:abc" or "lium:uuid"
  if instance_id:
    prov, _ = parse_instance_identifier(instance_id)
    if prov:
      return get_provider(prov, **prov_kwargs)

    ctx = get_instance_context(instance_id)
    ctx_prov = ctx.get("provider")
    if ctx_prov:
      merged_kwargs = dict(prov_kwargs)
      for key in ("region", "profile", "project", "zone"):
        if ctx.get(key) is not None:
          merged_kwargs[key] = ctx[key]
      return get_provider(ctx_prov, **merged_kwargs)

  # 4. Spheron ID prefix heuristic
  if instance_id and instance_id.lower().startswith("spheron-"):
    return get_provider("spheron")

  # 5. CloudRift ID prefix heuristic
  if instance_id and (instance_id.lower().startswith("cr-") or instance_id.lower().startswith("cloudrift-")):
    return get_provider("cloudrift")

  # 6. Lium ID prefix heuristic
  if instance_id and instance_id.lower().startswith("lium-"):
    return get_provider("lium")

  # 6. Numeric ID heuristic for Vast.ai (RunPod IDs are alphanumeric/UUIDs)
  if instance_id and instance_id.isdigit():
    return get_provider("vast")

  # 7. AWS EC2 instance ID heuristic (e.g. i-0abcdef1234567890)
  if instance_id and re.match(r"^i-[0-9a-f]{8,17}$", instance_id.lower()):
    return get_provider("aws", **prov_kwargs)

  # 4. Last used provider from state file
  last_prov = get_last_provider()
  if last_prov:
    return get_provider(last_prov, **prov_kwargs)

  # 5. Environment variable
  env_prov = os.environ.get("XPU_SHELL_PROVIDER") or os.environ.get("DEFAULT_PROVIDER")
  if env_prov:
    return get_provider(env_prov)

  # 6. Default fallback
  return get_provider("runpod")
