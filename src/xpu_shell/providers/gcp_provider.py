import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from xpu_shell.providers.base import (
    BaseProvider,
    Instance,
    Template,
    clear_instance_context,
    register_instance,
    resolve_instance_record
)


GCP_COMPUTE_SERVICE_ID = "services/6F81-5844-456A"
GCP_PRICING_CACHE_TTL = 86400  # 24 hours

# Known VRAM (GB) for common GCE accelerator types
GCP_GPU_VRAM_GB = {
    "nvidia-tesla-t4": 16,
    "nvidia-tesla-p4": 8,
    "nvidia-tesla-p100": 16,
    "nvidia-tesla-v100": 16,
    "nvidia-tesla-a100": 40,
    "nvidia-a100-80gb": 80,
    "nvidia-l4": 24,
    "nvidia-h100-80gb": 80,
    "nvidia-h100-mega-80gb": 80,
    "nvidia-h200-141gb": 141,
}

# Default machine type family per accelerator when --machine-type is not specified
GCP_ACCEL_DEFAULT_MACHINE = {
    "nvidia-l4": "g2-standard-4",
    "nvidia-tesla-a100": "a2-highgpu-1g",
    "nvidia-a100-80gb": "a2-ultragpu-1g",
    "nvidia-h100-80gb": "a3-highgpu-1g",
    "nvidia-h100-mega-80gb": "a3-megagpu-8g",
}


def _import_compute():
  try:
    from google.cloud import compute_v1
    import google.auth
    return compute_v1, google.auth
  except ImportError as e:
    raise ImportError(
        "google-cloud-compute is required for the GCP provider. "
        "Install it with: pip install google-cloud-compute"
    ) from e


def _import_billing():
  try:
    from google.cloud import billing_v1
    return billing_v1
  except ImportError:
    return None


def _get_cache_file() -> Path:
  custom_dir = os.environ.get("XPU_SHELL_CONFIG_DIR") or os.environ.get("RUNPOD_SHELL_CONFIG_DIR")
  base_dir = Path(custom_dir) if custom_dir else (Path.home() / ".config" / "xpu_shell")
  return base_dir / "gcp_pricing_cache.json"


def normalize_gcp_status(raw_status: Optional[str]) -> str:
  if not raw_status:
    return "UNKNOWN"
  st = str(raw_status).upper().strip()
  if st == "RUNNING":
    return "RUNNING"
  if st in ("PROVISIONING", "STAGING"):
    return "INITIALIZING"
  if st in ("STOPPING", "STOPPED", "SUSPENDING", "SUSPENDED"):
    return "STOPPED"
  if st == "TERMINATED":
    return "TERMINATED"
  return st


def infer_gcp_ssh_user(image_name: Optional[str] = None) -> str:
  text = (image_name or "").lower()
  if "debian" in text:
    return "debian"
  if "centos" in text:
    return "centos"
  if "ubuntu" in text or "deeplearning" in text or "common-cu" in text:
    return "ubuntu"
  return "ubuntu"


def _extract_zone_name(zone_url: Optional[str]) -> Optional[str]:
  if not zone_url:
    return None
  return str(zone_url).rstrip("/").rsplit("/", 1)[-1]


def _extract_short_name(resource_url: Optional[str]) -> Optional[str]:
  if not resource_url:
    return None
  return str(resource_url).rstrip("/").rsplit("/", 1)[-1]


def _metadata_to_dict(metadata: Any) -> Dict[str, str]:
  result: Dict[str, str] = {}
  if not metadata or not getattr(metadata, "items", None):
    return result
  for item in metadata.items:
    k = getattr(item, "key", None)
    v = getattr(item, "value", None)
    if k is not None and v is not None:
      result[k] = v
  return result


def _labels_to_dict(labels: Any) -> Dict[str, str]:
  if not labels:
    return {}
  try:
    return dict(labels)
  except Exception:
    return {}


class GCPProvider(BaseProvider):

  def __init__(
      self,
      api_key: Optional[str] = None,
      project: Optional[str] = None,
      zone: Optional[str] = None
  ):
    self._explicit_project = project
    self._explicit_zone = zone
    self._resolved_project_cache: Optional[str] = None

  @property
  def name(self) -> str:
    return "gcp"

  @property
  def display_name(self) -> str:
    return "GCP"

  @property
  def requires_api_key(self) -> bool:
    return False

  @property
  def default_image(self) -> Optional[str]:
    return "projects/deeplearning-platform-release/global/images/family/common-cu121-ubuntu-2204"

  def _resolve_project(self, explicit_project: Optional[str] = None) -> str:
    proj = (
        explicit_project
        or self._explicit_project
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("GCLOUD_PROJECT")
        or os.environ.get("CLOUDSDK_CORE_PROJECT")
    )
    if proj:
      return proj
    if self._resolved_project_cache:
      return self._resolved_project_cache
    _, google_auth = _import_compute()
    _, default_proj = google_auth.default()
    if not default_proj:
      raise RuntimeError(
          "Could not determine GCP project. Set GOOGLE_CLOUD_PROJECT or pass --project <project-id>."
      )
    self._resolved_project_cache = default_proj
    return default_proj

  def _resolve_zone(self, explicit_zone: Optional[str] = None) -> str:
    return (
        explicit_zone
        or self._explicit_zone
        or os.environ.get("GCP_ZONE")
        or os.environ.get("CLOUDSDK_COMPUTE_ZONE")
        or "us-central1-a"
    )

  def _zone_to_region(self, zone: str) -> str:
    parts = zone.split("-")
    if len(parts) >= 2:
      return f"{parts[0]}-{parts[1]}"
    return zone

  def register_create_args(self, parser: Any) -> None:
    parser.add_argument(
        "--project",
        default=None,
        help="GCP project ID. Defaults to GOOGLE_CLOUD_PROJECT or ADC default."
    )
    parser.add_argument(
        "--zone",
        default=None,
        help="GCP compute zone (e.g. us-central1-a). Defaults to GCP_ZONE or us-central1-a."
    )
    parser.add_argument(
        "--machine-type",
        dest="machine_type",
        default=None,
        help="GCE machine type (e.g. n1-standard-8, g2-standard-4, a2-highgpu-1g)."
    )
    parser.add_argument(
        "--spot",
        action="store_true",
        default=False,
        help="Launch a GCE Spot (preemptible) VM."
    )

  def _normalize_instance(
      self,
      inst: Any,
      zone_override: Optional[str] = None,
      project_override: Optional[str] = None
  ) -> Instance:
    inst_name = str(getattr(inst, "name", "") or "")
    inst_zone = zone_override or _extract_zone_name(getattr(inst, "zone", None)) or self._resolve_zone()
    inst_proj = project_override or self._explicit_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    status = normalize_gcp_status(getattr(inst, "status", None))

    ssh_host = None
    nics = getattr(inst, "network_interfaces", None) or []
    if nics:
      nic = nics[0]
      access_configs = getattr(nic, "access_configs", None) or []
      for ac in access_configs:
        nat_ip = getattr(ac, "nat_i_p", None)
        if nat_ip:
          ssh_host = nat_ip
          break
      if not ssh_host:
        ssh_host = getattr(nic, "network_i_p", None)

    ssh_port = 22 if ssh_host else None

    meta = _metadata_to_dict(getattr(inst, "metadata", None))
    labels = _labels_to_dict(getattr(inst, "labels", None))
    ssh_user = meta.get("xpu-shell-ssh-user") or infer_gcp_ssh_user(meta.get("xpu-shell-image"))

    accels = getattr(inst, "guest_accelerators", None) or []
    gpu_name = labels.get("xpu-shell-gpu")
    gpu_count = 1
    if accels:
      first_acc = accels[0]
      gpu_name = _extract_short_name(getattr(first_acc, "accelerator_type", None)) or gpu_name
      gpu_count = sum(int(getattr(a, "accelerator_count", 1) or 1) for a in accels)

    machine_type = _extract_short_name(getattr(inst, "machine_type", None))
    if not gpu_name:
      gpu_name = machine_type

    cost_per_hr = None
    if meta.get("xpu-shell-cost-per-hr"):
      try:
        cost_per_hr = float(meta["xpu-shell-cost-per-hr"])
      except (ValueError, TypeError):
        pass

    image_name = meta.get("xpu-shell-image")
    if not image_name:
      disks = getattr(inst, "disks", None) or []
      if disks:
        image_name = getattr(disks[0], "source", None)

    xpu_id = register_instance(
        self.name,
        inst_name,
        project=inst_proj,
        zone=inst_zone,
        ssh_user=ssh_user,
        name=inst_name
    )

    return Instance(
        id=xpu_id,
        name=inst_name,
        provider=self.name,
        status=status,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        cost_per_hr=cost_per_hr,
        image_name=image_name,
        ssh_user=ssh_user,
        raw={
            "id": getattr(inst, "id", None),
            "provider_instance_id": inst_name,
            "name": inst_name,
            "zone": inst_zone,
            "project": inst_proj,
            "machine_type": machine_type,
        }
    )

  def _get_compute_client(self, client_cls: Any) -> Any:
    endpoint = os.environ.get("GCE_ENDPOINT", "").strip()
    if endpoint:
      import google.auth.credentials

      return client_cls(
        credentials=google.auth.credentials.AnonymousCredentials(),
        client_options={"api_endpoint": endpoint},
      )
    return client_cls()

  def _get_billing_client(self, billing_v1: Any) -> Any:
    endpoint = os.environ.get("GCP_BILLING_ENDPOINT", "").strip()
    if endpoint:
      import google.auth.credentials

      return billing_v1.CloudCatalogClient(
        credentials=google.auth.credentials.AnonymousCredentials(),
        client_options={"api_endpoint": endpoint},
        transport="rest",
      )
    return billing_v1.CloudCatalogClient()

  def _find_instance_and_zone(self, instance_id: str, project: Optional[str] = None, zone: Optional[str] = None) -> Tuple[Any, str, str]:
    compute_v1, _ = _import_compute()
    real_id, ctx = resolve_instance_record(instance_id)
    target_id = real_id or instance_id
    proj = project or ctx.get("project") or self._explicit_project or self._resolve_project()
    client = self._get_compute_client(compute_v1.InstancesClient)

    if "/" in target_id:
      z_part, name_part = target_id.split("/", 1)
      inst = client.get(project=proj, zone=z_part, instance=name_part)
      return inst, z_part, proj

    target_zone = zone or ctx.get("zone") or self._explicit_zone or self._resolve_zone()
    try:
      inst = client.get(project=proj, zone=target_zone, instance=target_id)
      return inst, target_zone, proj
    except Exception:
      pass

    for z_key, scoped_list in client.aggregated_list(project=proj):
      for inst in getattr(scoped_list, "instances", None) or []:
        if getattr(inst, "name", None) == target_id:
          z_name = _extract_zone_name(z_key) or target_zone
          return inst, z_name, proj

    raise FileNotFoundError(f"GCP Compute instance '{instance_id}' not found in project '{proj}'.")

  def list_instances(self) -> List[Instance]:
    compute_v1, _ = _import_compute()
    proj = self._resolve_project()
    client = self._get_compute_client(compute_v1.InstancesClient)
    instances: List[Instance] = []
    for z_key, scoped_list in client.aggregated_list(project=proj):
      z_name = _extract_zone_name(z_key)
      for inst in getattr(scoped_list, "instances", None) or []:
        instances.append(self._normalize_instance(inst, zone_override=z_name, project_override=proj))
    return instances

  def get_instance(self, instance_id: str) -> Instance:
    inst, z_name, proj = self._find_instance_and_zone(instance_id)
    return self._normalize_instance(inst, zone_override=z_name, project_override=proj)

  def get_ssh_endpoint(self, instance_id: str) -> Tuple[Optional[str], Optional[int]]:
    inst = self.get_instance(instance_id)
    return inst.ssh_host, inst.ssh_port

  def _ensure_ssh_firewall(self, compute_v1, project: str) -> str:
    fw_client = self._get_compute_client(compute_v1.FirewallsClient)
    rule_name = "xpu-shell-allow-ssh"
    try:
      fw_client.get(project=project, firewall=rule_name)
      return rule_name
    except Exception:
      pass

    fw = compute_v1.Firewall(
        name=rule_name,
        description="Allow SSH access for xpu-shell managed VMs",
        direction="INGRESS",
        allowed=[compute_v1.Allowed(I_p_protocol="tcp", ports=["22"])],
        source_ranges=["0.0.0.0/0"],
        target_tags=[rule_name],
    )
    op = fw_client.insert(project=project, firewall_resource=fw)
    op.result(timeout=120)
    return rule_name

  def _resolve_accelerator(self, compute_v1, project: str, zone: str, gpu_name: Optional[str]) -> str:
    client = self._get_compute_client(compute_v1.AcceleratorTypesClient)
    available = list(client.list(project=project, zone=zone))
    if not available:
      raise ValueError(f"No GPU accelerators found in GCP zone '{zone}'.")

    if not gpu_name:
      return str(available[0].name)

    pat = gpu_name.lower().strip()
    for acc in available:
      if acc.name.lower() == pat:
        return str(acc.name)
    for acc in available:
      if pat in acc.name.lower() or pat in (acc.description or "").lower():
        return str(acc.name)
    # Match common shorthand e.g. "T4", "L4", "A100", "H100", "V100"
    tokens = [t for t in re.split(r"[\s\-_]+", pat) if t and t not in ("nvidia", "geforce", "tesla", "rtx")]
    for acc in available:
      acc_l = acc.name.lower()
      if any(t in acc_l for t in tokens):
        return str(acc.name)

    avail_names = ", ".join(a.name for a in available)
    raise ValueError(f"No GCP accelerator matching '{gpu_name}' in zone '{zone}'. Available: {avail_names}")

  def _resolve_machine_type(self, accel_name: str, gpu_count: int = 1, explicit_machine_type: Optional[str] = None) -> Tuple[str, bool]:
    """Return (machine_type, needs_guest_accelerators)."""
    if explicit_machine_type:
      is_bundled = explicit_machine_type.startswith(("g2-", "a2-", "a3-"))
      return explicit_machine_type, not is_bundled

    if accel_name in GCP_ACCEL_DEFAULT_MACHINE:
      base_mt = GCP_ACCEL_DEFAULT_MACHINE[accel_name]
      return base_mt, False

    if gpu_count >= 4:
      return "n1-standard-16", True
    if gpu_count >= 2:
      return "n1-standard-8", True
    return "n1-standard-4", True

  def _sanitize_instance_name(self, name: str) -> str:
    clean = re.sub(r"[^a-z0-9-]", "-", (name or "xpu-worker").lower()).strip("-")
    if not clean or not clean[0].isalpha():
      clean = f"xpu-{clean or 'worker'}"
    return clean[:63].rstrip("-")

  def create_instance(
      self,
      name: str = "persistent-worker",
      gpu_name: Optional[str] = None,
      gpu_count: int = 1,
      image_name: Optional[str] = None,
      template_id: Optional[str] = None,
      disk_gb: Optional[int] = None,
      env: Optional[Dict[str, str]] = None,
      ssh_public_key: Optional[str] = None,
      project: Optional[str] = None,
      zone: Optional[str] = None,
      machine_type: Optional[str] = None,
      spot: bool = False,
      **kwargs
  ) -> Instance:
    compute_v1, _ = _import_compute()
    proj = self._resolve_project(project)
    z_name = self._resolve_zone(zone)

    source_image = image_name or template_id or self.default_image
    ssh_user = infer_gcp_ssh_user(source_image)

    accel_name = self._resolve_accelerator(compute_v1, proj, z_name, gpu_name)
    resolved_mt, attach_accel = self._resolve_machine_type(
        accel_name,
        gpu_count=gpu_count,
        explicit_machine_type=machine_type or kwargs.get("offer_id")
    )

    fw_tag = self._ensure_ssh_firewall(compute_v1, proj)
    vm_name = self._sanitize_instance_name(name)

    meta_items = [
        compute_v1.Items(key="xpu-shell-ssh-user", value=ssh_user),
        compute_v1.Items(key="xpu-shell-image", value=source_image),
    ]
    if ssh_public_key:
      meta_items.append(compute_v1.Items(key="ssh-keys", value=f"{ssh_user}:{ssh_public_key.strip()}"))
    if env:
      lines = ["#!/bin/bash"]
      for k, v in env.items():
        safe_v = str(v).replace("'", "'\"'\"'")
        lines.append(f"echo 'export {k}=\x27{safe_v}\x27' >> /etc/profile.d/xpu_shell_env.sh")
        lines.append(f"echo '{k}={safe_v}' >> /etc/environment")
      meta_items.append(compute_v1.Items(key="startup-script", value="\n".join(lines) + "\n"))

    disk_size = int(disk_gb) if disk_gb and int(disk_gb) > 0 else 50
    init_params = compute_v1.AttachedDiskInitializeParams(
        source_image=source_image,
        disk_size_gb=disk_size,
    )
    boot_disk = compute_v1.AttachedDisk(
        boot=True,
        auto_delete=True,
        initialize_params=init_params,
    )

    nic = compute_v1.NetworkInterface(
        name="global/networks/default",
        access_configs=[compute_v1.AccessConfig(name="External NAT", type_="ONE_TO_ONE_NAT")]
    )

    scheduling = compute_v1.Scheduling(
        on_host_maintenance="TERMINATE",
        automatic_restart=False,
    )
    if spot:
      scheduling.provisioning_model = "SPOT"

    instance_resource = compute_v1.Instance(
        name=vm_name,
        machine_type=f"zones/{z_name}/machineTypes/{resolved_mt}",
        disks=[boot_disk],
        network_interfaces=[nic],
        metadata=compute_v1.Metadata(items=meta_items),
        tags=compute_v1.Tags(items=[fw_tag]),
        scheduling=scheduling,
        labels={"managed-by": "xpu-shell", "xpu-shell-gpu": re.sub(r"[^a-z0-9_-]", "-", accel_name.lower())[:63]},
    )

    if attach_accel:
      instance_resource.guest_accelerators = [
          compute_v1.AcceleratorConfig(
              accelerator_type=f"zones/{z_name}/acceleratorTypes/{accel_name}",
              accelerator_count=int(gpu_count or 1),
          )
      ]

    client = self._get_compute_client(compute_v1.InstancesClient)
    op = client.insert(project=proj, zone=z_name, instance_resource=instance_resource)
    op.result(timeout=300)

    created = client.get(project=proj, zone=z_name, instance=vm_name)
    return self._normalize_instance(created, zone_override=z_name, project_override=proj)

  def stop_instance(self, instance_id: str) -> None:
    compute_v1, _ = _import_compute()
    inst, z_name, proj = self._find_instance_and_zone(instance_id)
    vm_name = str(getattr(inst, "name", "") or instance_id)
    op = self._get_compute_client(compute_v1.InstancesClient).stop(project=proj, zone=z_name, instance=vm_name)
    op.result(timeout=180)

  def start_instance(self, instance_id: str) -> None:
    compute_v1, _ = _import_compute()
    inst, z_name, proj = self._find_instance_and_zone(instance_id)
    vm_name = str(getattr(inst, "name", "") or instance_id)
    op = self._get_compute_client(compute_v1.InstancesClient).start(project=proj, zone=z_name, instance=vm_name)
    op.result(timeout=180)

  def terminate_instance(self, instance_id: str) -> None:
    compute_v1, _ = _import_compute()
    inst, z_name, proj = self._find_instance_and_zone(instance_id)
    vm_name = str(getattr(inst, "name", "") or instance_id)
    op = self._get_compute_client(compute_v1.InstancesClient).delete(project=proj, zone=z_name, instance=vm_name)
    op.result(timeout=300)
    clear_instance_context(instance_id)

  def _load_gpu_pricing_cache(self, region: str) -> Dict[str, float]:
    cache_file = _get_cache_file()
    if not cache_file.is_file():
      return {}
    try:
      data = json.loads(cache_file.read_text())
      entry = data.get(region)
      if entry and (time.time() - entry.get("ts", 0)) < GCP_PRICING_CACHE_TTL:
        return entry.get("prices") or {}
    except Exception:
      pass
    return {}

  def _save_gpu_pricing_cache(self, region: str, prices: Dict[str, float]) -> None:
    cache_file = _get_cache_file()
    try:
      data = {}
      if cache_file.is_file():
        data = json.loads(cache_file.read_text())
      data[region] = {"ts": time.time(), "prices": prices}
      cache_file.parent.mkdir(parents=True, exist_ok=True)
      cache_file.write_text(json.dumps(data))
    except Exception:
      pass

  def _fetch_gpu_sku_prices(self, region: str) -> Dict[str, float]:
    cached = self._load_gpu_pricing_cache(region)
    if cached:
      return cached

    billing_v1 = _import_billing()
    if billing_v1 is None:
      return {}

    prices: Dict[str, float] = {}
    try:
      catalog = self._get_billing_client(billing_v1)
      for sku in catalog.list_skus(parent=GCP_COMPUTE_SERVICE_ID):
        cat = getattr(sku, "category", None)
        if not cat or getattr(cat, "resource_family", "") != "Compute":
          continue
        if getattr(cat, "resource_group", "") != "GPU":
          continue
        if getattr(cat, "usage_type", "") != "OnDemand":
          continue
        regions = list(getattr(sku, "service_regions", []) or [])
        if region not in regions:
          continue
        pricing_info = list(getattr(sku, "pricing_info", []) or [])
        if not pricing_info:
          continue
        tiers = list(getattr(pricing_info[0].pricing_expression, "tiered_rates", []) or [])
        if not tiers:
          continue
        unit_price = tiers[0].unit_price
        usd = float(unit_price.units) + float(unit_price.nanos) / 1e9
        if usd <= 0:
          continue
        desc = (getattr(sku, "description", "") or "").lower()
        prices[desc] = usd
    except Exception:
      return {}

    if prices:
      self._save_gpu_pricing_cache(region, prices)
    return prices

  def _match_gpu_price(self, accel_name: str, sku_prices: Dict[str, float]) -> Optional[float]:
    if not sku_prices:
      return None
    tokens = [t for t in accel_name.lower().split("-") if t and t not in ("nvidia", "tesla")]
    for desc, usd in sku_prices.items():
      if all(t in desc for t in tokens):
        return usd
    return None

  def list_gpus(self, filter_pattern: Optional[str] = None, expand: bool = False, **kwargs) -> List[Dict[str, Any]]:
    compute_v1, _ = _import_compute()
    proj = self._resolve_project(kwargs.get("project"))
    z_name = self._resolve_zone(kwargs.get("zone"))
    region = self._zone_to_region(z_name)

    client = self._get_compute_client(compute_v1.AcceleratorTypesClient)
    accels = list(client.list(project=proj, zone=z_name))
    sku_prices = self._fetch_gpu_sku_prices(region)

    offers: List[Dict[str, Any]] = []
    for acc in accels:
      acc_name = str(acc.name)
      if filter_pattern and filter_pattern.lower() not in acc_name.lower() and filter_pattern.lower() not in (acc.description or "").lower():
        continue
      vram_gb = GCP_GPU_VRAM_GB.get(acc_name.lower(), 0)
      price = self._match_gpu_price(acc_name, sku_prices)
      offers.append({
          "id": acc_name,
          "offerId": acc_name,
          "gpu_name": acc_name,
          "num_gpus": 1,
          "gpu_ram": vram_gb,
          "dph_total": price,
          "region": z_name,
      })

    if expand:
      offers.sort(key=lambda o: (o.get("dph_total") is None, o.get("dph_total") or 0.0, o["id"]))
      return offers

    grouped: List[Dict[str, Any]] = []
    for o in offers:
      grouped.append({
          "displayName": o["gpu_name"],
          "memoryInGb": o["gpu_ram"],
          "minPrice": o["dph_total"],
          "maxPrice": o["dph_total"],
          "count": 1,
      })
    grouped.sort(key=lambda g: (g["minPrice"] is None, g["minPrice"] or 0.0, g["displayName"]))
    return grouped

  def list_templates(self, filter_pattern: Optional[str] = None) -> List[Template]:
    compute_v1, _ = _import_compute()
    client = self._get_compute_client(compute_v1.ImagesClient)
    templates: List[Template] = []
    for img in client.list(project="deeplearning-platform-release"):
      deprecated = getattr(img, "deprecated", None)
      if deprecated and getattr(deprecated, "state", None):
        continue
      img_name = str(getattr(img, "name", "") or "")
      family = str(getattr(img, "family", "") or "")
      desc = str(getattr(img, "description", "") or "")
      if filter_pattern:
        pat = filter_pattern.lower()
        if pat not in img_name.lower() and pat not in family.lower() and pat not in desc.lower():
          continue
      self_link = f"projects/deeplearning-platform-release/global/images/{img_name}"
      templates.append(Template(
          id=self_link,
          name=family or img_name,
          provider=self.name,
          type="image",
          image_name=self_link,
          description=desc,
          raw={"name": img_name, "family": family}
      ))
      if len(templates) >= 25:
        break
    return templates
