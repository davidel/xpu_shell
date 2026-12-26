import base64
import hashlib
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


AWS_PRICING_CACHE_TTL = 86400  # 24 hours

AWS_REGION_LOCATION_MAP = {
    "us-east-1": "US East (N. Virginia)",
    "us-east-2": "US East (Ohio)",
    "us-west-1": "US West (N. California)",
    "us-west-2": "US West (Oregon)",
    "eu-west-1": "EU (Ireland)",
    "eu-west-2": "EU (London)",
    "eu-west-3": "EU (Paris)",
    "eu-central-1": "EU (Frankfurt)",
    "eu-north-1": "EU (Stockholm)",
    "ap-south-1": "Asia Pacific (Mumbai)",
    "ap-northeast-1": "Asia Pacific (Tokyo)",
    "ap-northeast-2": "Asia Pacific (Seoul)",
    "ap-southeast-1": "Asia Pacific (Singapore)",
    "ap-southeast-2": "Asia Pacific (Sydney)",
    "ca-central-1": "Canada (Central)",
    "sa-east-1": "South America (Sao Paulo)",
}


def _import_boto3():
  try:
    import boto3
    return boto3
  except ImportError as e:
    raise ImportError(
        "boto3 is required for the AWS provider. Install it with: pip install boto3"
    ) from e


def _get_cache_file() -> Path:
  custom_dir = os.environ.get("XPU_SHELL_CONFIG_DIR") or os.environ.get("RUNPOD_SHELL_CONFIG_DIR")
  base_dir = Path(custom_dir) if custom_dir else (Path.home() / ".config" / "xpu_shell")
  return base_dir / "aws_pricing_cache.json"


def normalize_aws_status(raw_state: Optional[str]) -> str:
  if not raw_state:
    return "UNKNOWN"
  st = str(raw_state).lower().strip()
  if st == "running":
    return "RUNNING"
  if st == "pending":
    return "INITIALIZING"
  if st in ("stopping", "stopped"):
    return "STOPPED"
  if st in ("shutting-down", "terminated"):
    return "TERMINATED"
  return st.upper()


def infer_aws_ssh_user(image_name_or_desc: Optional[str] = None, platform_details: Optional[str] = None) -> str:
  text = f"{image_name_or_desc or ''} {platform_details or ''}".lower()
  if "ubuntu" in text:
    return "ubuntu"
  if "debian" in text:
    return "admin"
  if "suse" in text or "sles" in text:
    return "ec2-user"
  if "centos" in text:
    return "centos"
  if "fedora" in text:
    return "fedora"
  if "windows" in text:
    return "Administrator"
  if "amazon" in text or "amzn" in text or "rhel" in text or "red hat" in text:
    return "ec2-user"
  return "ubuntu"


def _tags_to_dict(tags: Optional[List[Dict[str, str]]]) -> Dict[str, str]:
  result: Dict[str, str] = {}
  if not tags:
    return result
  for t in tags:
    k = t.get("Key")
    v = t.get("Value")
    if k is not None and v is not None:
      result[k] = v
  return result


class AWSProvider(BaseProvider):

  def __init__(
      self,
      api_key: Optional[str] = None,
      region: Optional[str] = None,
      profile: Optional[str] = None
  ):
    self._explicit_region = region
    self._explicit_profile = profile
    self._instance_type_cache: Dict[str, Dict[str, Any]] = {}

  @property
  def name(self) -> str:
    return "aws"

  @property
  def display_name(self) -> str:
    return "AWS"

  @property
  def requires_api_key(self) -> bool:
    return False

  @property
  def default_image(self) -> Optional[str]:
    return None

  def _resolve_region(self, explicit_region: Optional[str] = None) -> str:
    reg = (
        explicit_region
        or self._explicit_region
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
    )
    if reg:
      return reg
    boto3 = _import_boto3()
    session = boto3.Session(profile_name=self._resolve_profile())
    return session.region_name or "us-east-1"

  def _resolve_profile(self, explicit_profile: Optional[str] = None) -> Optional[str]:
    return explicit_profile or self._explicit_profile or os.environ.get("AWS_PROFILE")

  def _get_ec2_client(self, region: Optional[str] = None, profile: Optional[str] = None):
    boto3 = _import_boto3()
    prof = self._resolve_profile(profile)
    reg = self._resolve_region(region)
    session = boto3.Session(profile_name=prof, region_name=reg)
    endpoint_base = os.environ.get("AWS_ENDPOINT_URL_EC2", "").strip()
    if endpoint_base:
      clean_base = endpoint_base.rstrip("/")
      if re.search(r"/[a-z]{2}(?:-[a-z]+)+-\d+$", clean_base):
        endpoint_url = clean_base
      else:
        endpoint_url = f"{clean_base}/{reg}"
      return session.client("ec2", region_name=reg, endpoint_url=endpoint_url)
    return session.client("ec2", region_name=reg)

  def _get_pricing_client(self, profile: Optional[str] = None):
    boto3 = _import_boto3()
    prof = self._resolve_profile(profile)
    session = boto3.Session(profile_name=prof, region_name="us-east-1")
    return session.client("pricing", region_name="us-east-1")

  def register_create_args(self, parser: Any) -> None:
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region (e.g. us-east-1, us-west-2). Defaults to AWS_REGION or SDK default."
    )
    parser.add_argument(
        "--instance-type",
        dest="instance_type",
        default=None,
        help="EC2 instance type (e.g. g5.xlarge, p4d.24xlarge)."
    )
    parser.add_argument(
        "--subnet-id",
        dest="subnet_id",
        default=None,
        help="VPC Subnet ID to launch the EC2 instance into."
    )
    parser.add_argument(
        "--security-group-id",
        dest="security_group_id",
        default=None,
        help="Security Group ID to attach to the EC2 instance."
    )
    parser.add_argument(
        "--aws-profile",
        dest="aws_profile",
        default=None,
        help="AWS CLI/SDK profile name."
    )
    parser.add_argument(
        "--spot",
        action="store_true",
        default=False,
        help="Request an EC2 Spot instance."
    )

  def _describe_instance_type_info(self, ec2, instance_type: str) -> Dict[str, Any]:
    if instance_type in self._instance_type_cache:
      return self._instance_type_cache[instance_type]
    try:
      resp = ec2.describe_instance_types(InstanceTypes=[instance_type])
      types = resp.get("InstanceTypes") or []
      if types:
        self._instance_type_cache[instance_type] = types[0]
        return types[0]
    except Exception:
      pass
    return {}

  def _normalize_instance(
      self,
      data: Dict[str, Any],
      ec2=None,
      region: Optional[str] = None,
      profile: Optional[str] = None
  ) -> Instance:
    provider_instance_id = str(data.get("InstanceId") or "")
    tags = _tags_to_dict(data.get("Tags"))
    name = tags.get("Name") or provider_instance_id

    state_dict = data.get("State") or {}
    status = normalize_aws_status(state_dict.get("Name"))

    ssh_host = data.get("PublicIpAddress") or data.get("PublicDnsName") or data.get("PrivateIpAddress")
    ssh_port = 22 if ssh_host else None
    ssh_user = tags.get("xpu-shell:ssh-user") or infer_aws_ssh_user(
        tags.get("xpu-shell:image-name"),
        data.get("PlatformDetails")
    )

    inst_type = data.get("InstanceType") or ""
    gpu_name = tags.get("xpu-shell:gpu-name")
    gpu_count = 1
    vcpu_count = None
    memory_gb = None

    cpu_opts = data.get("CpuOptions") or {}
    if cpu_opts.get("CoreCount") and cpu_opts.get("ThreadsPerCore"):
      vcpu_count = int(cpu_opts["CoreCount"]) * int(cpu_opts["ThreadsPerCore"])

    if ec2 and inst_type and not gpu_name:
      it_info = self._describe_instance_type_info(ec2, inst_type)
      if it_info:
        vcpu_info = it_info.get("VCpuInfo") or {}
        if vcpu_info.get("DefaultVCpus"):
          vcpu_count = int(vcpu_info["DefaultVCpus"])
        mem_info = it_info.get("MemoryInfo") or {}
        if mem_info.get("SizeInMiB"):
          memory_gb = round(float(mem_info["SizeInMiB"]) / 1024.0, 1)
        gpu_info = it_info.get("GpuInfo") or {}
        gpus = gpu_info.get("Gpus") or []
        if gpus:
          first_gpu = gpus[0]
          mfr = first_gpu.get("Manufacturer") or ""
          g_name = first_gpu.get("Name") or ""
          gpu_name = f"{mfr} {g_name}".strip() if mfr and mfr.lower() not in g_name.lower() else g_name
          gpu_count = sum(int(g.get("Count") or 1) for g in gpus)

    if not gpu_name:
      gpu_name = inst_type or None

    if tags.get("xpu-shell:gpu-count"):
      try:
        gpu_count = int(tags["xpu-shell:gpu-count"])
      except (ValueError, TypeError):
        pass

    cost_per_hr = None
    if tags.get("xpu-shell:cost-per-hr"):
      try:
        cost_per_hr = float(tags["xpu-shell:cost-per-hr"])
      except (ValueError, TypeError):
        pass

    uptime_seconds = None
    launch_time = data.get("LaunchTime")
    if status == "RUNNING" and launch_time is not None:
      try:
        uptime_seconds = max(0, int(time.time() - launch_time.timestamp()))
      except Exception:
        pass

    used_reg = region or self._resolve_region()
    used_prof = profile if profile is not None else self._resolve_profile()
    xpu_id = register_instance(
        self.name,
        provider_instance_id,
        region=used_reg,
        profile=used_prof,
        ssh_user=ssh_user,
        name=name
    )
    raw_data = dict(data)
    raw_data["provider_instance_id"] = provider_instance_id
    raw_data["region"] = used_reg

    return Instance(
        id=xpu_id,
        name=name,
        provider=self.name,
        status=status,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        uptime_seconds=uptime_seconds,
        cost_per_hr=cost_per_hr,
        vcpu_count=vcpu_count,
        memory_gb=memory_gb,
        disk_gb=None,
        image_name=data.get("ImageId"),
        ssh_user=ssh_user,
        raw=raw_data
    )

  def _find_instance_in_region(self, ec2, instance_id: str) -> Optional[Dict[str, Any]]:
    try:
      resp = ec2.describe_instances(InstanceIds=[instance_id])
      for res in resp.get("Reservations") or []:
        insts = res.get("Instances") or []
        if insts:
          return insts[0]
    except Exception:
      pass
    return None

  def _resolve_instance_ec2(self, instance_id: str) -> Tuple[Any, str, str, Optional[Dict[str, Any]]]:
    """Locate the EC2 client, region, and provider_instance_id where instance_id lives."""
    real_id, ctx = resolve_instance_record(instance_id)
    target_id = real_id or instance_id
    profile = ctx.get("profile") if ctx.get("profile") is not None else self._explicit_profile

    candidate_regions: List[str] = []
    if ctx.get("region"):
      candidate_regions.append(ctx["region"])
    if self._explicit_region and self._explicit_region not in candidate_regions:
      candidate_regions.append(self._explicit_region)
    default_reg = self._resolve_region()
    if default_reg not in candidate_regions:
      candidate_regions.append(default_reg)

    for reg in candidate_regions:
      ec2 = self._get_ec2_client(region=reg, profile=profile)
      inst_data = self._find_instance_in_region(ec2, target_id)
      if inst_data is not None:
        return ec2, reg, target_id, inst_data

    # Fall back to scanning other enabled AWS regions if not found in candidate regions
    try:
      base_ec2 = self._get_ec2_client(region=default_reg, profile=profile)
      regions_resp = base_ec2.describe_regions(AllRegions=False)
      for r_info in regions_resp.get("Regions") or []:
        r_name = r_info.get("RegionName")
        if not r_name or r_name in candidate_regions:
          continue
        r_ec2 = self._get_ec2_client(region=r_name, profile=profile)
        inst_data = self._find_instance_in_region(r_ec2, target_id)
        if inst_data is not None:
          return r_ec2, r_name, target_id, inst_data
    except Exception:
      pass

    raise FileNotFoundError(f"AWS EC2 instance '{instance_id}' not found.")

  def list_instances(self) -> List[Instance]:
    reg = self._resolve_region()
    prof = self._resolve_profile()
    ec2 = self._get_ec2_client(region=reg, profile=prof)
    instances: List[Instance] = []
    paginator = ec2.get_paginator("describe_instances")
    filters = [{"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}]
    for page in paginator.paginate(Filters=filters):
      for res in page.get("Reservations") or []:
        for inst_data in res.get("Instances") or []:
          instances.append(self._normalize_instance(inst_data, ec2=ec2, region=reg, profile=prof))
    return instances

  def get_instance(self, instance_id: str) -> Instance:
    ec2, reg, _, inst_data = self._resolve_instance_ec2(instance_id)
    return self._normalize_instance(inst_data, ec2=ec2, region=reg)

  def get_ssh_endpoint(self, instance_id: str) -> Tuple[Optional[str], Optional[int]]:
    inst = self.get_instance(instance_id)
    return inst.ssh_host, inst.ssh_port

  def _ensure_ssh_security_group(self, ec2, subnet_id: Optional[str] = None) -> str:
    sg_name = "xpu-shell-ssh"
    vpc_id = None
    if subnet_id:
      try:
        sub_resp = ec2.describe_subnets(SubnetIds=[subnet_id])
        subnets = sub_resp.get("Subnets") or []
        if subnets:
          vpc_id = subnets[0].get("VpcId")
      except Exception:
        pass

    filters = [{"Name": "group-name", "Values": [sg_name]}]
    if vpc_id:
      filters.append({"Name": "vpc-id", "Values": [vpc_id]})

    resp = ec2.describe_security_groups(Filters=filters)
    groups = resp.get("SecurityGroups") or []
    if groups:
      return groups[0]["GroupId"]

    create_kwargs: Dict[str, Any] = {
        "GroupName": sg_name,
        "Description": "Allow SSH access for xpu-shell managed instances",
    }
    if vpc_id:
      create_kwargs["VpcId"] = vpc_id

    sg_id = ec2.create_security_group(**create_kwargs)["GroupId"]
    try:
      ec2.authorize_security_group_ingress(
          GroupId=sg_id,
          IpPermissions=[{
              "IpProtocol": "tcp",
              "FromPort": 22,
              "ToPort": 22,
              "IpRanges": [{"CidrIp": "0.0.0.0/0", "Description": "SSH access"}]
          }]
      )
    except Exception:
      pass
    return sg_id

  def _ensure_key_pair(self, ec2, ssh_public_key: str) -> str:
    digest = hashlib.sha256(ssh_public_key.strip().encode("utf-8")).hexdigest()[:12]
    key_name = f"xpu-shell-{digest}"
    try:
      resp = ec2.describe_key_pairs(KeyNames=[key_name])
      if resp.get("KeyPairs"):
        return key_name
    except Exception:
      pass

    ec2.import_key_pair(
        KeyName=key_name,
        PublicKeyMaterial=ssh_public_key.strip().encode("utf-8")
    )
    return key_name

  def _resolve_default_ami(self, ec2) -> Tuple[str, str]:
    resp = ec2.describe_images(
        Owners=["amazon"],
        Filters=[
            {"Name": "name", "Values": ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*", "Deep Learning AMI GPU PyTorch*Ubuntu*"]},
            {"Name": "state", "Values": ["available"]},
            {"Name": "architecture", "Values": ["x86_64"]},
        ]
    )
    images = sorted(resp.get("Images") or [], key=lambda x: x.get("CreationDate", ""), reverse=True)
    if images:
      img = images[0]
      return img["ImageId"], img.get("Name") or ""

    ubuntu_resp = ec2.describe_images(
        Owners=["099720109477"],
        Filters=[
            {"Name": "name", "Values": ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]},
            {"Name": "state", "Values": ["available"]},
        ]
    )
    ubuntu_images = sorted(ubuntu_resp.get("Images") or [], key=lambda x: x.get("CreationDate", ""), reverse=True)
    if ubuntu_images:
      img = ubuntu_images[0]
      return img["ImageId"], img.get("Name") or ""

    raise RuntimeError("Could not find a default Ubuntu or Deep Learning AMI in this AWS region. Please specify --image-name <ami-id>.")

  def _resolve_instance_type(self, ec2, gpu_name: Optional[str], gpu_count: int = 1, explicit_type: Optional[str] = None) -> Tuple[str, str, int]:
    if explicit_type:
      info = self._describe_instance_type_info(ec2, explicit_type)
      gpus = (info.get("GpuInfo") or {}).get("Gpus") or []
      g_name = gpus[0].get("Name") if gpus else explicit_type
      g_count = sum(int(g.get("Count") or 1) for g in gpus) if gpus else gpu_count
      return explicit_type, g_name, g_count

    offers = self.list_gpus(filter_pattern=gpu_name, expand=True)
    if not offers:
      raise ValueError(f"No AWS EC2 GPU instance types found matching '{gpu_name}' in region '{self._resolve_region()}'.")

    matching = [o for o in offers if int(o.get("num_gpus") or 1) == int(gpu_count or 1)]
    chosen = matching[0] if matching else offers[0]
    return str(chosen["id"]), str(chosen.get("gpu_name") or chosen["id"]), int(chosen.get("num_gpus") or 1)

  def _build_user_data(self, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    if not env:
      return None
    lines = ["#!/bin/bash"]
    for k, v in env.items():
      safe_v = str(v).replace("'", "'\"'\"'")
      lines.append(f"echo 'export {k}=\x27{safe_v}\x27' >> /etc/profile.d/xpu_shell_env.sh")
      lines.append(f"echo '{k}={safe_v}' >> /etc/environment")
    script = "\n".join(lines) + "\n"
    return base64.b64encode(script.encode("utf-8")).decode("ascii")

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
      region: Optional[str] = None,
      instance_type: Optional[str] = None,
      subnet_id: Optional[str] = None,
      security_group_id: Optional[str] = None,
      aws_profile: Optional[str] = None,
      spot: bool = False,
      **kwargs
  ) -> Instance:
    used_reg = self._resolve_region(region)
    used_prof = self._resolve_profile(aws_profile)
    ec2 = self._get_ec2_client(region=used_reg, profile=used_prof)

    ami_id = image_name or template_id
    ami_name = ""
    if not ami_id:
      ami_id, ami_name = self._resolve_default_ami(ec2)
    else:
      try:
        desc_imgs = ec2.describe_images(ImageIds=[ami_id]).get("Images") or []
        if desc_imgs:
          ami_name = desc_imgs[0].get("Name") or ""
      except Exception:
        pass

    ssh_user = infer_aws_ssh_user(ami_name)
    resolved_type, resolved_gpu, resolved_gpu_count = self._resolve_instance_type(
        ec2,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        explicit_type=instance_type or kwargs.get("offer_id")
    )

    sg_id = security_group_id or self._ensure_ssh_security_group(ec2, subnet_id=subnet_id)

    run_args: Dict[str, Any] = {
        "ImageId": ami_id,
        "InstanceType": resolved_type,
        "MinCount": 1,
        "MaxCount": 1,
        "TagSpecifications": [{
            "ResourceType": "instance",
            "Tags": [
                {"Key": "Name", "Value": name},
                {"Key": "managed-by", "Value": "xpu-shell"},
                {"Key": "xpu-shell:ssh-user", "Value": ssh_user},
                {"Key": "xpu-shell:gpu-name", "Value": resolved_gpu},
                {"Key": "xpu-shell:gpu-count", "Value": str(resolved_gpu_count)},
                {"Key": "xpu-shell:image-name", "Value": ami_name or ami_id},
            ]
        }]
    }

    if subnet_id:
      run_args["NetworkInterfaces"] = [{
          "DeviceIndex": 0,
          "SubnetId": subnet_id,
          "AssociatePublicIpAddress": True,
          "Groups": [sg_id],
      }]
    else:
      run_args["SecurityGroupIds"] = [sg_id]

    if ssh_public_key:
      run_args["KeyName"] = self._ensure_key_pair(ec2, ssh_public_key)

    if disk_gb and int(disk_gb) > 0:
      run_args["BlockDeviceMappings"] = [{
          "DeviceName": "/dev/sda1",
          "Ebs": {
              "VolumeSize": int(disk_gb),
              "VolumeType": "gp3",
              "DeleteOnTermination": True
          }
      }]

    user_data = self._build_user_data(env)
    if user_data:
      run_args["UserData"] = user_data

    if spot:
      run_args["InstanceMarketOptions"] = {"MarketType": "spot"}

    resp = ec2.run_instances(**run_args)
    insts = resp.get("Instances") or []
    if not insts:
      raise RuntimeError("AWS EC2 run_instances returned no instances.")
    return self._normalize_instance(insts[0], ec2=ec2, region=used_reg, profile=used_prof)

  def stop_instance(self, instance_id: str) -> None:
    ec2, _, target_id, _ = self._resolve_instance_ec2(instance_id)
    ec2.stop_instances(InstanceIds=[target_id])

  def start_instance(self, instance_id: str) -> None:
    ec2, _, target_id, _ = self._resolve_instance_ec2(instance_id)
    ec2.start_instances(InstanceIds=[target_id])

  def terminate_instance(self, instance_id: str) -> None:
    ec2, _, target_id, _ = self._resolve_instance_ec2(instance_id)
    ec2.terminate_instances(InstanceIds=[target_id])
    clear_instance_context(instance_id)

  def _load_pricing_cache(self, region: str) -> Dict[str, float]:
    cache_file = _get_cache_file()
    if not cache_file.is_file():
      return {}
    try:
      data = json.loads(cache_file.read_text())
      entry = data.get(region)
      if entry and (time.time() - entry.get("ts", 0)) < AWS_PRICING_CACHE_TTL:
        return entry.get("prices") or {}
    except Exception:
      pass
    return {}

  def _save_pricing_cache(self, region: str, prices: Dict[str, float]) -> None:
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

  def _get_on_demand_price(self, pricing_client, region: str, instance_type: str, cached_prices: Dict[str, float]) -> Optional[float]:
    if instance_type in cached_prices:
      return cached_prices[instance_type]

    location = AWS_REGION_LOCATION_MAP.get(region)
    if not location or not pricing_client:
      return None

    try:
      resp = pricing_client.get_products(
          ServiceCode="AmazonEC2",
          Filters=[
              {"Type": "TERM_MATCH", "Field": "location", "Value": location},
              {"Type": "TERM_MATCH", "Field": "instanceType", "Value": instance_type},
              {"Type": "TERM_MATCH", "Field": "operatingSystem", "Value": "Linux"},
              {"Type": "TERM_MATCH", "Field": "tenancy", "Value": "Shared"},
              {"Type": "TERM_MATCH", "Field": "preInstalledSw", "Value": "NA"},
              {"Type": "TERM_MATCH", "Field": "capacitystatus", "Value": "Used"},
          ],
          MaxResults=5
      )
      for raw_item in resp.get("PriceList") or []:
        item = json.loads(raw_item) if isinstance(raw_item, str) else raw_item
        on_demand = (item.get("terms") or {}).get("OnDemand") or {}
        for term in on_demand.values():
          for dim in (term.get("priceDimensions") or {}).values():
            usd = (dim.get("pricePerUnit") or {}).get("USD")
            if usd is not None:
              val = float(usd)
              if val > 0:
                cached_prices[instance_type] = val
                return val
    except Exception:
      pass
    return None

  def list_gpus(self, filter_pattern: Optional[str] = None, expand: bool = False, **kwargs) -> List[Dict[str, Any]]:
    region = self._resolve_region(kwargs.get("region"))
    ec2 = self._get_ec2_client(region=region)

    gpu_types: List[Dict[str, Any]] = []
    paginator = ec2.get_paginator("describe_instance_types")
    for page in paginator.paginate(Filters=[{"Name": "processor-info.supported-architecture", "Values": ["x86_64"]}]):
      for it in page.get("InstanceTypes") or []:
        if (it.get("GpuInfo") or {}).get("Gpus"):
          gpu_types.append(it)
          self._instance_type_cache[it["InstanceType"]] = it

    cached_prices = self._load_pricing_cache(region)
    pricing_client = None
    try:
      pricing_client = self._get_pricing_client()
    except Exception:
      pass

    offers: List[Dict[str, Any]] = []
    for it in gpu_types:
      it_name = it["InstanceType"]
      gpus = (it.get("GpuInfo") or {}).get("Gpus") or []
      first_gpu = gpus[0]
      mfr = first_gpu.get("Manufacturer") or ""
      g_name = first_gpu.get("Name") or "Unknown"
      full_gpu_name = f"{mfr} {g_name}".strip() if mfr and mfr.lower() not in g_name.lower() else g_name
      num_gpus = sum(int(g.get("Count") or 1) for g in gpus)

      vram_mib = (first_gpu.get("MemoryInfo") or {}).get("SizeInMiB") or 0
      vram_gb = int(round(float(vram_mib) / 1024.0)) if vram_mib else 0

      if filter_pattern:
        pat = filter_pattern.lower()
        if pat not in full_gpu_name.lower() and pat not in it_name.lower():
          continue

      price = self._get_on_demand_price(pricing_client, region, it_name, cached_prices)
      offers.append({
          "id": it_name,
          "offerId": it_name,
          "gpu_name": full_gpu_name,
          "num_gpus": num_gpus,
          "gpu_ram": vram_gb,
          "dph_total": price,
          "region": region,
          "vcpu": (it.get("VCpuInfo") or {}).get("DefaultVCpus"),
          "ram_gb": round(float((it.get("MemoryInfo") or {}).get("SizeInMiB", 0)) / 1024.0, 1),
      })

    if cached_prices:
      self._save_pricing_cache(region, cached_prices)

    if expand:
      offers.sort(key=lambda o: (o.get("dph_total") is None, o.get("dph_total") or 0.0, o["id"]))
      return offers

    grouped: Dict[str, Dict[str, Any]] = {}
    for o in offers:
      g_name = o["gpu_name"]
      if g_name not in grouped:
        grouped[g_name] = {
            "displayName": g_name,
            "memoryInGb": o["gpu_ram"],
            "minPrice": o["dph_total"],
            "maxPrice": o["dph_total"],
            "count": 0,
        }
      entry = grouped[g_name]
      entry["count"] += 1
      p = o["dph_total"]
      if p is not None:
        if entry["minPrice"] is None or p < entry["minPrice"]:
          entry["minPrice"] = p
        if entry["maxPrice"] is None or p > entry["maxPrice"]:
          entry["maxPrice"] = p

    return sorted(grouped.values(), key=lambda g: (g["minPrice"] is None, g["minPrice"] or 0.0, g["displayName"]))

  def list_templates(self, filter_pattern: Optional[str] = None) -> List[Template]:
    ec2 = self._get_ec2_client()
    resp = ec2.describe_images(
        Owners=["amazon"],
        Filters=[
            {"Name": "name", "Values": ["Deep Learning*Ubuntu*", "Deep Learning Base*"]},
            {"Name": "state", "Values": ["available"]},
        ]
    )
    images = sorted(resp.get("Images") or [], key=lambda x: x.get("CreationDate", ""), reverse=True)
    templates: List[Template] = []
    for img in images[:25]:
      img_id = img.get("ImageId") or ""
      img_name = img.get("Name") or img_id
      desc = img.get("Description") or ""
      if filter_pattern:
        pat = filter_pattern.lower()
        if pat not in img_name.lower() and pat not in img_id.lower() and pat not in desc.lower():
          continue
      templates.append(Template(
          id=img_id,
          name=img_name,
          provider=self.name,
          type="image",
          image_name=img_id,
          description=desc,
          raw=img
      ))
    return templates
