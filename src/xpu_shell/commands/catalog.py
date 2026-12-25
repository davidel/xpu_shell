import re
import time
import runpod

from xpu_shell.providers import (
    format_duration_hours,
    format_template_identifier,
    parse_duration_hours,
    resolve_provider
)
from xpu_shell.runpod_helpers import run_graphql
from xpu_shell.state import fatal


def cmd_gpus(args):
  provider = resolve_provider(args=args)
  filter_pattern = getattr(args, "regex_filter", None) or getattr(args, "filter", None)
  if filter_pattern:
    try:
      re.compile(filter_pattern, re.IGNORECASE)
    except re.error as e:
      fatal(f"Invalid regex pattern '{filter_pattern}': {e}", ValueError)

  expand = getattr(args, "expand", False)
  min_dur_arg = getattr(args, "min_duration", None)
  min_dur_hours = None
  if min_dur_arg:
    try:
      min_dur_hours = parse_duration_hours(min_dur_arg)
    except ValueError as e:
      fatal(str(e), ValueError)

  if provider.name in ("vast", "spheron", "cloudrift", "lium", "aws", "gcp"):
    if provider.name == "vast":
      prov_label = "Vast.ai"
    elif provider.name == "spheron":
      prov_label = "Spheron"
    elif provider.name == "cloudrift":
      prov_label = "CloudRift"
    elif provider.name == "lium":
      prov_label = "Lium"
    else:
      prov_label = getattr(provider, "display_name", provider.name.capitalize())
    print(f"Fetching available GPU types on {prov_label}...")
    try:
      if min_dur_hours is not None:
        try:
          gpus = provider.list_gpus(filter_pattern, expand=expand, min_duration_hours=min_dur_hours)
        except TypeError:
          gpus = provider.list_gpus(filter_pattern, expand=expand)
      else:
        gpus = provider.list_gpus(filter_pattern, expand=expand)
    except Exception as e:
      fatal(f"Failed to retrieve GPUs: {e}", exc=e.__class__)

    if not gpus:
      if filter_pattern:
        print(f"No GPUs matching pattern '{filter_pattern}' found.")
      else:
        print("No GPUs found.")
      return

    if expand:
      has_duration = any(
          (o.get("maxDurationHours") is not None
           or o.get("duration_hours") is not None
           or o.get("duration") is not None
           or o.get("end_date") is not None)
          for o in gpus
      )
      if has_duration:
        header = f"{'OFFER ID':<10} | {'GPU MODEL':<20} | {'GPUS':<5} | {'VRAM':<8} | {'PRICE':<10} | {'RELIABILITY':<12} | {'MAX DURATION':<14} | {'INET (DOWN/UP)':<18} | {'DISK':<9} | {'LOCATION'}"
        print(header)
        print("-" * len(header))
        for o in gpus:
          offer_id = str(o.get("id") or o.get("offerId") or "N/A")
          gpu_name = str(o.get("gpu_name") or o.get("gpuType") or o.get("displayName") or "Unknown")
          num_gpus = f"{o.get('num_gpus') or o.get('gpuCount') or 1}x"
          vram = o.get("gpu_ram") or (o.get("memoryInGb") * 1024 if o.get("memoryInGb") else 0)
          vram_gb = vram // 1024 if vram > 128 else vram
          vram_str = f"{int(vram_gb)} GB" if vram_gb else "N/A"
          dph = o.get("dph_total") if o.get("dph_total") is not None else (o.get("pricePerHour") or o.get("minPrice"))
          price_str = f"${dph:.3f}/hr" if isinstance(dph, (int, float)) else "N/A"
          rel = o.get("reliability2")
          rel_str = f"{rel * 100:.1f}%" if isinstance(rel, (int, float)) else "N/A"
          dur_val = o.get("duration_hours")
          if dur_val is None:
            end_d = o.get("end_date")
            if end_d:
              try:
                e_ts = float(end_d)
                if e_ts > 1e8:
                  dur_val = max(0.0, (e_ts - time.time()) / 3600.0)
              except Exception:
                pass
            if dur_val is None and o.get("duration"):
              try:
                d_val = float(o.get("duration"))
                dur_val = d_val / 3600.0 if d_val > 500 else d_val * 24.0
              except Exception:
                pass
          dur_str = format_duration_hours(dur_val)
          down = o.get("inet_down")
          up = o.get("inet_up")
          inet_str = f"{int(down)}/{int(up)} Mbps" if down is not None and up is not None else "N/A"
          disk = o.get("disk_space") or o.get("disk")
          disk_str = f"{int(disk)} GB" if disk else "N/A"
          loc = o.get("geolocation") or o.get("country") or o.get("region") or "N/A"
          print(f"{offer_id:<10} | {gpu_name:<20} | {num_gpus:<5} | {vram_str:<8} | {price_str:<10} | {rel_str:<12} | {dur_str:<14} | {inet_str:<18} | {disk_str:<9} | {loc}")
        return

      header = f"{'OFFER ID':<10} | {'GPU MODEL':<20} | {'GPUS':<5} | {'VRAM':<8} | {'PRICE':<10} | {'RELIABILITY':<12} | {'INET (DOWN/UP)':<18} | {'DISK':<9} | {'LOCATION'}"
      print(header)
      print("-" * len(header))
      for o in gpus:
        offer_id = str(o.get("id") or o.get("offerId") or "N/A")
        gpu_name = str(o.get("gpu_name") or o.get("gpuType") or o.get("displayName") or "Unknown")
        num_gpus = f"{o.get('num_gpus') or o.get('gpuCount') or 1}x"
        vram = o.get("gpu_ram") or (o.get("memoryInGb") * 1024 if o.get("memoryInGb") else 0)
        vram_gb = vram // 1024 if vram > 128 else vram
        vram_str = f"{int(vram_gb)} GB" if vram_gb else "N/A"
        dph = o.get("dph_total") if o.get("dph_total") is not None else (o.get("pricePerHour") or o.get("minPrice"))
        price_str = f"${dph:.3f}/hr" if isinstance(dph, (int, float)) else "N/A"
        rel = o.get("reliability2")
        rel_str = f"{rel * 100:.1f}%" if isinstance(rel, (int, float)) else "N/A"
        down = o.get("inet_down")
        up = o.get("inet_up")
        inet_str = f"{int(down)}/{int(up)} Mbps" if down is not None and up is not None else "N/A"
        disk = o.get("disk_space") or o.get("disk")
        disk_str = f"{int(disk)} GB" if disk else "N/A"
        loc = o.get("geolocation") or o.get("country") or o.get("region") or "N/A"
        print(f"{offer_id:<10} | {gpu_name:<20} | {num_gpus:<5} | {vram_str:<8} | {price_str:<10} | {rel_str:<12} | {inet_str:<18} | {disk_str:<9} | {loc}")
      return

    has_duration = any(
        (g.get("maxDurationHours") is not None
         or g.get("maxDuration") is not None
         or g.get("duration") is not None)
        for g in gpus
    )
    if has_duration:
      header = f"{'GPU MODEL':<25} | {'VRAM':<10} | {'MIN PRICE':<12} | {'MAX PRICE':<12} | {'MAX DURATION':<14} | {'AVAILABLE'}"
      print(header)
      print("-" * len(header))
      for g in gpus:
        vram_str = f"{g['memoryInGb']} GB" if g.get("memoryInGb") else "N/A"
        min_p = f"${g['minPrice']:.2f}/hr" if g.get("minPrice") is not None else "N/A"
        max_p = f"${g['maxPrice']:.2f}/hr" if g.get("maxPrice") is not None else "N/A"
        dur_val = g.get("maxDurationHours") if g.get("maxDurationHours") is not None else g.get("maxDuration")
        dur_str = format_duration_hours(dur_val)
        print(f"{g['displayName']:<25} | {vram_str:<10} | {min_p:<12} | {max_p:<12} | {dur_str:<14} | {g['count']} offers")
      return

    header = f"{'GPU MODEL':<25} | {'VRAM':<10} | {'MIN PRICE':<12} | {'MAX PRICE':<12} | {'AVAILABLE'}"
    print(header)
    print("-" * len(header))
    for g in gpus:
      vram_str = f"{g['memoryInGb']} GB" if g.get("memoryInGb") else "N/A"
      min_p = f"${g['minPrice']:.2f}/hr" if g.get("minPrice") is not None else "N/A"
      max_p = f"${g['maxPrice']:.2f}/hr" if g.get("maxPrice") is not None else "N/A"
      print(f"{g['displayName']:<25} | {vram_str:<10} | {min_p:<12} | {max_p:<12} | {g['count']} offers")
    return

  print("Fetching available GPU types...")
  try:
    query = """
    query GpuTypes {

      gpuTypes {
        id
        displayName
        memoryInGb
        maxGpuCount
        securePrice
        communityPrice
      }
    }
    """
    response = run_graphql(query)
    gpus = response.get("data", {}).get("gpuTypes", [])
  except Exception:
    try:
      gpus = runpod.get_gpus()
    except Exception as e:
      fatal(f"Failed to retrieve GPUs: {e}", exc=e.__class__)

  if not gpus:
    print("No GPUs found.")
    return

  if filter_pattern:
    regex = re.compile(filter_pattern, re.IGNORECASE)
    gpus = [
        g for g in gpus
        if regex.search(g.get("id") or "") or regex.search(g.get("displayName") or "")
    ]

    if not gpus:
      print(f"No GPUs matching pattern '{filter_pattern}' found.")
      return

  if expand:
    print("Note: RunPod allocates pooled GPU capacity rather than individual marketplace offers. Use --cloud-type (SECURE/COMMUNITY) when launching.\n")

  print(f"{'GPU ID':<30} | {'DISPLAY NAME':<25} | {'VRAM (GB)':<9} | {'MAX':<3} | {'SECURE':<7} | {'COMMUNITY':<9}")
  print("-" * 98)
  for g in gpus:
    gpu_id = g.get("id") or "N/A"
    display_name = g.get("displayName") or "N/A"
    ram = g.get("memoryInGb")
    ram_str = f"{ram}" if ram is not None else "N/A"
    max_gpus = g.get("maxGpuCount")
    max_gpus_str = f"{max_gpus}" if max_gpus is not None else "N/A"
    sec_price = g.get("securePrice")
    comm_price = g.get("communityPrice")

    sec_price_str = f"${sec_price:.2f}/h" if isinstance(sec_price, (int, float)) else "N/A"
    comm_price_str = f"${comm_price:.2f}/h" if isinstance(comm_price, (int, float)) else "N/A"

    print(f"{gpu_id:<30} | {display_name:<25} | {ram_str:<9} | {max_gpus_str:<3} | {sec_price_str:<7} | {comm_price_str:<9}")


def cmd_templates(args):
  provider = resolve_provider(args=args)
  prov_label = provider.name.capitalize() if provider.name != "vast" else "Vast.ai"
  print(f"Fetching available templates and images on {prov_label}...")

  filter_pattern = getattr(args, "regex_filter", None) or getattr(args, "filter", None)
  if filter_pattern:
    try:
      re.compile(filter_pattern, re.IGNORECASE)
    except re.error as e:
      fatal(f"Invalid regex pattern '{filter_pattern}': {e}", ValueError)

  try:
    templates = provider.list_templates(filter_pattern=filter_pattern)
  except Exception as e:
    fatal(f"Failed to retrieve templates: {e}", exc=e.__class__)

  if not templates:
    if filter_pattern:
      print(f"No templates matching pattern '{filter_pattern}' found.")
    else:
      print("No templates found.")
    return

  print(f"{'TEMPLATE ID':<35} | {'TYPE':<10} | {'NAME':<32} | {'BASE IMAGE / OS'}")
  print("-" * 115)
  try:
    for t in templates:
      if hasattr(t, "id"):
        t_id = t.id
        t_type = getattr(t, "type", "template")
        name = (t.name[:32] if t.name else "N/A")
        img = getattr(t, "image_name", None) or "N/A"
      elif isinstance(t, dict):
        raw_id = t.get("id", "N/A")
        t_type = t.get("type", "template")
        t_id = format_template_identifier(t_type, raw_id) if ":" not in str(raw_id) else raw_id
        name = (t.get("name") or "N/A")[:32]
        img = t.get("imageName") or t.get("image") or "N/A"
      else:
        continue
      print(f"{t_id:<35} | {t_type:<10} | {name:<32} | {img}")
  except BrokenPipeError:
    pass


def register_catalog_parsers(subparsers, subparser_parent):
  gpus_parser = subparsers.add_parser("gpus", parents=[subparser_parent], help="List all available GPU types and details on XPU")
  gpus_parser.add_argument("filter", nargs="?", default=None, help="Optional regex pattern to filter GPUs by ID or Display Name (case-insensitive)")
  gpus_parser.add_argument("-r", "--regex", "--filter", dest="regex_filter", default=None, help="Optional regex pattern to filter GPUs by ID or Display Name (case-insensitive)")
  gpus_parser.add_argument("-l", "--expand", action="store_true", dest="expand", default=False, help="Expand list to show individual marketplace offerings (e.g. for Vast.ai)")
  gpus_parser.add_argument("--min-duration", "--min_duration", dest="min_duration", default=None, help="Filter offers by minimum rental duration (e.g. '24h', '7d', '168')")
  gpus_parser.add_argument("--region", default=None, help="Target region (e.g. for AWS)")
  gpus_parser.add_argument("--aws-profile", dest="aws_profile", default=None, help="AWS profile name")
  gpus_parser.add_argument("--project", default=None, help="GCP project ID")
  gpus_parser.add_argument("--zone", default=None, help="GCP compute zone")

  templates_parser = subparsers.add_parser("templates", parents=[subparser_parent], help="List available templates and images on XPU")
  templates_parser.add_argument("filter", nargs="?", default=None, help="Optional regex pattern to filter templates by ID, Name, or Image (case-insensitive)")
  templates_parser.add_argument("-r", "--regex", "--filter", dest="regex_filter", default=None, help="Optional regex pattern to filter templates by ID, Name, or Image (case-insensitive)")
