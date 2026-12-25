from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import runpod

from xpu_shell.cli_utils import ParseEnv, format_uptime, wait_for_instance_ready
from xpu_shell.container_setup import (
    build_container_setup_script,
    get_ssh_key,
    parse_env_file,
    read_apt_packages_file,
    read_requirements,
    run_container_setup
)
from xpu_shell.providers import (
    BaseProvider,
    format_expiration,
    get_provider,
    parse_template_identifier,
    resolve_provider,
    save_last_provider
)
from xpu_shell.proxy_manager import stop_proxy_for_pod
from xpu_shell.runpod_helpers import (
    get_detailed_pod,
    get_gpu_vram_map,
    get_pod_ssh_endpoint,
    get_pod_template,
    get_valid_gpus,
    resolve_gpu_type
)
from xpu_shell.ssh_runner import (
    build_ssh_cmd,
    execute_remote_script,
    find_ssh_private_key,
    resolve_ssh_config,
    wait_for_ssh
)
from xpu_shell.state import (
    clear_last_pod_id_if_match,
    clear_pending_setup,
    fatal,
    get_pending_setup,
    resolve_pod_id,
    save_last_job_id,
    save_last_pod_id,
    save_pending_setup
)
from xpu_shell.tunnel_manager import stop_tunnels_for_pod


def cmd_create(args):
  valid_gpus = get_valid_gpus()
  gpu_type = resolve_gpu_type(args.gpu_type, valid_gpus)

  ssh_public_key = get_ssh_key(args.ssh_key_path)
  requirements_content = read_requirements(args.requirements_path)

  apt_packages = []
  if args.apt_packages_file:
    apt_packages.extend(read_apt_packages_file(args.apt_packages_file))

  if args.apt_packages is not None:
    apt_packages.extend(args.apt_packages)
  elif not args.apt_packages_file and (args.pip_packages or requirements_content.strip()):
    apt_packages = ["screen", "curl", "htop", "ffmpeg", "git"]

  container_disk_setup = build_container_setup_script(
      apt_packages=apt_packages,
      requirements_content=requirements_content,
      pip_packages=args.pip_packages,
      volume_mount_path=args.volume_mount_path
  )

  has_setup = bool(
      args.apt_packages or
      args.apt_packages_file or
      requirements_content.strip() or
      args.pip_packages
  )

  env_file_vars = {}
  if args.env_file:
    env_file_vars = parse_env_file(args.env_file)

  container_env = env_file_vars.copy()
  container_env.update(args.env)
  container_env["PUBLIC_KEY"] = ssh_public_key

  provider = resolve_provider(args=args)
  raw_template = getattr(args, "template", None)
  raw_template_id = getattr(args, "template_id", None)
  raw_image_name = getattr(args, "image_name", None)

  template_id = None
  image_name = None

  if raw_template:
    kind, val = parse_template_identifier(raw_template)
    if kind == "image":
      image_name = val
    elif kind == "template":
      template_id = val
  elif raw_template_id:
    template_id = raw_template_id
  elif raw_image_name:
    image_name = raw_image_name

  if provider.name == "vast":
    print(f"Launching Vast.ai instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          gpu_name=args.gpu_type,
          image_name=image_name,
          template_id=template_id,
          disk_gb=disk_total,
          env=container_env,
          offer_id=getattr(args, "offer_id", None),
          gpu_count=args.gpu_count,
          min_duration=getattr(args, "min_duration", None)
      )
    except Exception as e:
      fatal(f"Failed to create Vast.ai instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("vast")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  elif provider.name == "spheron":
    print(f"Launching Spheron instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          name=args.name,
          gpu_name=args.gpu_type,
          image_name=image_name,
          disk_gb=disk_total,
          env=container_env,
          offer_id=getattr(args, "offer_id", None),
          ssh_key_id=getattr(args, "ssh_key_id", None),
          ssh_public_key=ssh_public_key,
          region=getattr(args, "region", None),
          gpu_count=args.gpu_count
      )
    except Exception as e:
      fatal(f"Failed to create Spheron instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("spheron")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  elif provider.name == "cloudrift":
    print(f"Launching CloudRift instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          name=args.name,
          gpu_name=args.gpu_type,
          image_name=image_name,
          template=template_id,
          disk_gb=disk_total,
          env=container_env,
          ssh_public_key=ssh_public_key,
          datacenter=getattr(args, "datacenter", None),
          gpu_count=args.gpu_count
      )
    except Exception as e:
      fatal(f"Failed to create CloudRift instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("cloudrift")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  elif provider.name == "lium":
    print(f"Launching Lium instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          name=args.name,
          gpu_name=args.gpu_type,
          image_name=image_name,
          template=template_id,
          disk_gb=disk_total,
          env=container_env,
          ssh_public_key=ssh_public_key,
          executor_id=getattr(args, "executor_id", None) or getattr(args, "offer_id", None),
          gpu_count=args.gpu_count
      )
    except Exception as e:
      fatal(f"Failed to create Lium instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("lium")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  elif provider.name == "aws":
    print(f"Launching AWS EC2 instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          name=args.name,
          gpu_name=args.gpu_type,
          image_name=image_name,
          template_id=template_id,
          disk_gb=int(disk_total),
          env=container_env,
          ssh_public_key=ssh_public_key,
          region=getattr(args, "region", None),
          instance_type=getattr(args, "instance_type", None),
          subnet_id=getattr(args, "subnet_id", None),
          security_group_id=getattr(args, "security_group_id", None),
          aws_profile=getattr(args, "aws_profile", None),
          spot=getattr(args, "spot", False),
          gpu_count=args.gpu_count
      )
    except Exception as e:
      fatal(f"Failed to create AWS EC2 instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("aws")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  elif provider.name == "gcp":
    print(f"Launching GCP Compute Engine instance '{args.name}'...")
    try:
      disk_total = float(args.container_disk_size) + float(args.volume_size or 0)
      inst = provider.create_instance(
          name=args.name,
          gpu_name=args.gpu_type,
          image_name=image_name,
          template_id=template_id,
          disk_gb=int(disk_total),
          env=container_env,
          ssh_public_key=ssh_public_key,
          project=getattr(args, "project", None),
          zone=getattr(args, "zone", None),
          machine_type=getattr(args, "machine_type", None),
          spot=getattr(args, "spot", False),
          gpu_count=args.gpu_count
      )
    except Exception as e:
      fatal(f"Failed to create GCP Compute Engine instance: {e}", exc=e.__class__)

    save_last_pod_id(inst.id)
    save_last_provider("gcp")
    if has_setup:
      save_pending_setup(inst.id, container_disk_setup)

    print("Waiting for instance to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, inst.id, timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port
  else:
    print(f"Launching RunPod instance '{args.name}'...")
    create_args = {
        "name": args.name,
        "gpu_type_id": gpu_type,
        "gpu_count": args.gpu_count,
        "container_disk_in_gb": args.container_disk_size,
        "volume_in_gb": args.volume_size,
        "volume_mount_path": args.volume_mount_path,
        "ports": args.ports,
        "env": container_env,
        "cloud_type": args.cloud_type,
        "min_vcpu_count": args.vcpu_count,
        "min_memory_in_gb": args.memory
    }

    if getattr(args, "docker_args", None):
      create_args["docker_args"] = args.docker_args

    if template_id:
      create_args["template_id"] = template_id
      template = get_pod_template(template_id)
      if not template or not template.get("imageName"):
        fatal(f"Template '{template_id}' not found or does not specify an image name.", ValueError)
      create_args["image_name"] = template["imageName"]
    elif image_name or provider.default_image:
      create_args["image_name"] = image_name or provider.default_image
    else:
      fatal("Either --template-id or --image-name must be specified.", ValueError)

    if args.volume_id:
      create_args["network_volume_id"] = args.volume_id

    try:
      pod = runpod.create_pod(**create_args)
    except Exception as e:
      fatal(f"Failed to create pod: {e}", exc=e.__class__)

    save_last_pod_id(pod["id"])
    save_last_provider("runpod")
    if has_setup:
      save_pending_setup(pod["id"], container_disk_setup)

    print("Waiting for pod to initialize...")
    poll_timeout = getattr(args, "ssh_timeout", 900)
    inst = wait_for_instance_ready(provider, pod["id"], timeout=poll_timeout, verbose=getattr(args, "verbose", False))
    if not inst:
      return
    ssh_host, ssh_port = inst.ssh_host, inst.ssh_port

  ssh_user = getattr(inst, "ssh_user", None) or "root" if "inst" in locals() and inst else "root"
  ssh_config = getattr(args, "ssh_config", None)
  resolved_cfg = resolve_ssh_config(ssh_config)
  ssh_config_flag = f"-F {resolved_cfg} " if resolved_cfg else ""

  verbose = getattr(args, "verbose", False)
  priv_key = find_ssh_private_key(args.ssh_key_path, getattr(args, "ssh_private_key_path", None))
  print(f"Waiting for SSH at {ssh_host}:{ssh_port}...")
  wait_for_ssh(
      host=ssh_host,
      port=ssh_port,
      private_key_path=priv_key,
      timeout=getattr(args, "ssh_timeout", 180),
      ssh_config_path=ssh_config,
      verbose=verbose,
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )

  has_setup = bool(
      args.apt_packages or
      args.apt_packages_file or
      requirements_content.strip() or
      args.pip_packages
  )
  no_wait_setup = getattr(args, "no_wait_for_setup", False)

  if has_setup:
    detach_setup = getattr(args, "detach", False) and not getattr(args, "run_script", None)
    run_container_setup(
        host=ssh_host,
        port=ssh_port,
        setup_script_content=container_disk_setup,
        private_key_path=priv_key,
        detach=detach_setup,
        ssh_timeout=getattr(args, "ssh_timeout", 900),
        ssh_config_path=ssh_config,
        verbose=verbose,
        ssh_user=ssh_user
    )
    if "inst" in locals() and inst:
      clear_pending_setup(inst.id)
    elif "pod" in locals():
      clear_pending_setup(pod.get("id"))
  else:
    sentinel_cmd = f"mkdir -p {args.volume_mount_path} 2>/dev/null; touch {args.volume_mount_path}/.setup_complete 2>/dev/null || touch /tmp/.setup_complete"
    cmd = build_ssh_cmd(
        ssh_host,
        ssh_port,
        sentinel_cmd,
        private_key_path=priv_key,
        ssh_config_path=ssh_config,
        **({"ssh_user": ssh_user} if ssh_user != "root" else {})
    )
    subprocess.run(cmd, capture_output=True, text=True)

  if getattr(args, "run_script", None):
    wait_setup = has_setup and not no_wait_setup
    res = execute_remote_script(
        host=ssh_host,
        port=ssh_port,
        script_path=args.run_script,
        script_args=getattr(args, "script_args", "") or "",
        detach=getattr(args, "detach", False),
        private_key_path=priv_key,
        wait_for_setup_flag=wait_setup,
        ssh_timeout=getattr(args, "ssh_timeout", 180),
        ssh_config_path=ssh_config,
        **({"ssh_user": ssh_user} if ssh_user != "root" else {})
    )
    if getattr(args, "detach", False) and res.get("job_id"):
      save_last_job_id(res["job_id"])
    if not getattr(args, "detach", False) and res.get("exit_code", 0) != 0:
      sys.exit(res["exit_code"])

  if getattr(args, "auth_proxy", False):
    created_id = None
    if "inst" in locals():
      created_id = inst.id
    elif "pod" in locals():
      created_id = pod.get("id")
    if created_id:
      try:
        from xpu_shell.proxy_manager import start_proxy_for_pod
        p_info = start_proxy_for_pod(
            pod_id=created_id,
            host=ssh_host,
            port=ssh_port,
            remote_port=getattr(args, "proxy_remote_port", 8080),
            private_key_path=priv_key,
            ssh_config_path=ssh_config,
            allow_write=getattr(args, "proxy_allow_write", None),
            verbose=verbose
        )
        print(f"Auth proxy active on remote port {p_info.get('remote_port')}.")
      except Exception as e:
        print(f"Warning: Failed to auto-start auth proxy: {e}", file=sys.stderr)

  print("\nPod is ready! Connect via SSH:")
  print(f"ssh {ssh_config_flag}-p {ssh_port} {ssh_user}@{ssh_host}")


def cmd_wait(args):
  target_pod_id = resolve_pod_id(args)
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  timeout = getattr(args, "ssh_timeout", 900)
  verbose = getattr(args, "verbose", False)
  volume_mount_path = getattr(args, "volume_mount_path", "/workspace")

  unit_name = "pod" if provider.name == "runpod" else "instance"
  print(f"Waiting for {unit_name} '{target_pod_id}' ({provider.name}) to initialize...")
  inst = wait_for_instance_ready(provider, target_pod_id, timeout=timeout, verbose=verbose)
  if not inst:
    sys.exit(1)

  ssh_host = inst.ssh_host
  ssh_port = inst.ssh_port
  ssh_user = getattr(inst, "ssh_user", None) or "root"
  priv_key = find_ssh_private_key(getattr(args, "ssh_key_path", None), getattr(args, "ssh_private_key_path", None))
  ssh_config = getattr(args, "ssh_config", None)

  print(f"Waiting for SSH at {ssh_host}:{ssh_port}...")
  wait_for_ssh(
      host=ssh_host,
      port=ssh_port,
      private_key_path=priv_key,
      timeout=timeout,
      ssh_config_path=ssh_config,
      verbose=verbose,
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )

  check_cmd = f"test -f {volume_mount_path}/.setup_complete || test -f /tmp/.setup_complete"
  ssh_check = build_ssh_cmd(
      ssh_host,
      ssh_port,
      check_cmd,
      private_key_path=priv_key,
      ssh_config_path=ssh_config,
      **({"ssh_user": ssh_user} if ssh_user != "root" else {})
  )
  check_res = subprocess.run(ssh_check, capture_output=True, text=True)
  if check_res.returncode == 0:
    clear_pending_setup(target_pod_id)
    print(f"Environment setup already completed on {unit_name} '{target_pod_id}'.")
  else:
    pending_setup = get_pending_setup(target_pod_id)
    if pending_setup:
      print(f"Executing pending environment setup on {unit_name} '{target_pod_id}'...")
      run_container_setup(
          host=ssh_host,
          port=ssh_port,
          setup_script_content=pending_setup,
          private_key_path=priv_key,
          detach=False,
          ssh_timeout=timeout,
          ssh_config_path=ssh_config,
          ssh_user=ssh_user
      )
      clear_pending_setup(target_pod_id)
    else:
      sentinel_cmd = f"mkdir -p {volume_mount_path} 2>/dev/null; touch {volume_mount_path}/.setup_complete 2>/dev/null || touch /tmp/.setup_complete"
      cmd = build_ssh_cmd(
          ssh_host,
          ssh_port,
          sentinel_cmd,
          private_key_path=priv_key,
          ssh_config_path=ssh_config,
          **({"ssh_user": ssh_user} if ssh_user != "root" else {})
      )
      subprocess.run(cmd, capture_output=True, text=True)
      print(f"Container environment setup initialized on {unit_name} '{target_pod_id}'.")

  resolved_cfg = resolve_ssh_config(ssh_config)
  ssh_config_flag = f"-F {resolved_cfg} " if resolved_cfg else ""
  key_flag = f"-i {priv_key} " if priv_key else ""
  print(f"\n{unit_name.capitalize()} is ready! Connect via SSH:")
  print(f"ssh {ssh_config_flag}{key_flag}-p {ssh_port} {ssh_user}@{ssh_host}")


def cmd_list(args):
  provider = resolve_provider(args=args)
  if provider.name == "runpod":
    print("Listing your RunPod instances...")
    try:
      pods = runpod.get_pods()
    except Exception as e:
      fatal(f"Failed to retrieve pods: {e}", exc=e.__class__)

    if not pods:
      print("No pods found.")
      return

    print(f"{'POD ID':<20} | {'NAME':<25} | {'STATUS':<12} | {'GPU TYPE':<22} | {'SSH ENDPOINT'}")
    print("-" * 100)
    for p in pods:
      pod_id = p.get("id", "N/A")
      name = p.get("name", "N/A")
      status = p.get("desiredStatus") or p.get("status", "N/A")

      machine_info = p.get("machine") or {}
      gpu_info = p.get("gpu") if isinstance(p.get("gpu"), dict) else {}
      gpu_type = (
          machine_info.get("gpuDisplayName")
          or p.get("gpuDisplayName")
          or p.get("gpuName")
          or p.get("gpuTypeId")
          or gpu_info.get("id")
          or "GPU"
      )
      gpu_count = p.get("gpuCount")
      if gpu_count is None and "count" in gpu_info:
        gpu_count = gpu_info.get("count")
      if gpu_count is None and machine_info.get("gpuCount") is not None:
        gpu_count = machine_info.get("gpuCount")
      if gpu_count is None:
        gpu_count = 1 if (machine_info.get("gpuDisplayName") or p.get("gpuDisplayName") or p.get("gpuName") or p.get("gpuTypeId") or gpu_info.get("id")) else 0

      gpu_display = f"{gpu_count}x {gpu_type}" if gpu_count > 0 else "CPU only"

      host, port = get_pod_ssh_endpoint(p)
      if ((not host or not port) or host == "ssh.runpod.io") and status == "RUNNING" and pod_id != "N/A":
        try:
          pod_detail = runpod.get_pod(pod_id)
          if pod_detail:
            d_host, d_port = get_pod_ssh_endpoint(pod_detail)
            if d_host and d_port:
              host, port = d_host, d_port
        except Exception:
          pass
      ssh_endpoint = f"{host}:{port}" if host and port and port != "unknown" else "N/A"

      print(f"{pod_id:<20} | {name:<25} | {status:<12} | {gpu_display:<22} | {ssh_endpoint}")
  else:
    print(f"Listing your {provider.name.capitalize()} instances...")
    try:
      instances = provider.list_instances()
    except Exception as e:
      fatal(f"Failed to retrieve instances: {e}", exc=e.__class__)

    if not instances:
      print("No instances found.")
      return

    print(f"{'INSTANCE ID':<20} | {'NAME':<25} | {'STATUS':<12} | {'GPU TYPE':<22} | {'SSH ENDPOINT'}")
    print("-" * 100)
    for inst in instances:
      gpu_display = f"{inst.gpu_count}x {inst.gpu_name}" if inst.gpu_name else "N/A"
      ssh_host = inst.ssh_host
      ssh_port = inst.ssh_port
      if (not ssh_host or not ssh_port) and inst.status == "RUNNING" and inst.id:
        try:
          detailed = provider.get_instance(inst.id)
          if detailed and detailed.ssh_host and detailed.ssh_port:
            ssh_host = detailed.ssh_host
            ssh_port = detailed.ssh_port
        except Exception:
          pass
      ssh_endpoint = f"{ssh_host}:{ssh_port}" if ssh_host and ssh_port else "N/A"
      print(f"{inst.id:<20} | {inst.name:<25} | {inst.status:<12} | {gpu_display:<22} | {ssh_endpoint}")


def cmd_info(args):
  target_pod_id = resolve_pod_id(args)
  provider = resolve_provider(args=args, instance_id=target_pod_id)

  if provider.name == "runpod":
    pod_info = get_detailed_pod(target_pod_id)
    if not pod_info:
      fatal(f"Pod '{target_pod_id}' not found.", FileNotFoundError)

    save_last_pod_id(target_pod_id, provider="runpod")

    if getattr(args, "json_output", False):
      print(json.dumps(pod_info, indent=2))
      return

    name = pod_info.get("name") or "N/A"
    status = pod_info.get("desiredStatus") or pod_info.get("status") or "N/A"
    pod_type = pod_info.get("podType") or "N/A"
    cost = pod_info.get("costPerHr")
    cost_str = f"${cost:.2f} / hr" if isinstance(cost, (int, float)) else "N/A"

    runtime = pod_info.get("runtime") or {}
    uptime_sec = runtime.get("uptimeInSeconds")
    if uptime_sec is None or uptime_sec == 0:
      uptime_sec = pod_info.get("uptimeSeconds")
    uptime_str = format_uptime(uptime_sec)
    expiration_str = format_expiration(pod_info.get("end_date") or pod_info.get("expiration") or pod_info.get("expires_at"))

    created_at = pod_info.get("createdAt") or pod_info.get("lastStatusChange") or ""
    if created_at and "T" in created_at:
      created_display = created_at.replace("T", " ").split(".")[0] + " UTC"
    else:
      created_display = created_at

    machine = pod_info.get("machine") or {}
    location = machine.get("location")
    datacenter = machine.get("dataCenterId")
    loc_str = datacenter if datacenter else (location if location else "N/A")
    if datacenter and location and datacenter != location:
      loc_str = f"{datacenter} ({location})"

    gpu_info = pod_info.get("gpu") if isinstance(pod_info.get("gpu"), dict) else {}
    gpu_count = pod_info.get("gpuCount")
    if gpu_count is None and "count" in gpu_info:
      gpu_count = gpu_info.get("count")
    if gpu_count is None and machine.get("gpuCount") is not None:
      gpu_count = machine.get("gpuCount")
    if gpu_count is None:
      gpu_count = 1 if (machine.get("gpuDisplayName") or pod_info.get("gpuDisplayName") or pod_info.get("gpuName") or gpu_info.get("id")) else 0

    gpu_name = (
        machine.get("gpuDisplayName")
        or pod_info.get("gpuDisplayName")
        or pod_info.get("gpuName")
        or gpu_info.get("id")
        or machine.get("gpuTypeId")
        or "GPU"
    )
    gpu_type_id = machine.get("gpuTypeId") or pod_info.get("gpuTypeId") or ""

    vram_map = get_gpu_vram_map()
    vram_per_gpu = vram_map.get(gpu_type_id.lower()) or vram_map.get(gpu_name.lower())

    if gpu_count > 0:
      if vram_per_gpu:
        total_vram = vram_per_gpu * gpu_count
        if gpu_count == 1:
          gpu_display = f"1x {gpu_name} ({vram_per_gpu} GB VRAM)"
        else:
          gpu_display = f"{gpu_count}x {gpu_name} ({vram_per_gpu} GB each, {total_vram} GB total VRAM)"
      else:
        gpu_display = f"{gpu_count}x {gpu_name}"
    else:
      gpu_display = "CPU only (no dedicated GPU)"

    vcpu = pod_info.get("vcpuCount")
    vcpu_str = f"{vcpu} vCPUs" if vcpu else "N/A"
    ram = pod_info.get("memoryInGb")
    ram_str = f"{ram} GB" if ram else "N/A"
    c_disk = pod_info.get("containerDiskInGb")
    c_disk_str = f"{c_disk} GB" if c_disk else "N/A"
    v_disk = pod_info.get("volumeInGb")
    v_mount = pod_info.get("volumeMountPath") or "/workspace"
    v_disk_str = f"{v_disk} GB (mounted at {v_mount})" if v_disk else "None"

    container_stats = runtime.get("container") or {}
    cpu_pct = container_stats.get("cpuPercent")
    mem_pct = container_stats.get("memoryPercent")
    runtime_gpus = runtime.get("gpus") or []
    gpu_pct = runtime_gpus[0].get("gpuUtilPercent") if runtime_gpus and isinstance(runtime_gpus, list) else None
    gpu_mem_pct = runtime_gpus[0].get("memoryUtilPercent") if runtime_gpus and isinstance(runtime_gpus, list) else None

    host, port = get_pod_ssh_endpoint(pod_info)
    if host and port and port != "unknown":
      ssh_endpoint = f"{host}:{port}"
      ssh_cmd = f"ssh -p {port} root@{host}"
    else:
      ssh_endpoint = "N/A"
      ssh_cmd = "N/A"

    image = pod_info.get("imageName") or "N/A"

    print("=" * 80)
    print(f"Pod Information: {name} ({target_pod_id})")
    print("=" * 80)
    print(f"Status:         {status} ({pod_type})")
    if created_display:
      print(f"Uptime:         {uptime_str} (created: {created_display})")
    else:
      print(f"Uptime:         {uptime_str}")
    if expiration_str:
      print(f"Expiration:     {expiration_str}")
    print(f"Cost:           {cost_str}")
    print(f"Datacenter:     {loc_str}")
    print()
    print("-- Hardware & Resources " + "-" * 56)
    print(f"GPU:            {gpu_display}")
    print(f"CPU:            {vcpu_str}")
    print(f"Memory (RAM):   {ram_str}")
    print(f"Container Disk: {c_disk_str}")
    print(f"Network Volume: {v_disk_str}")

    has_live_metrics = (cpu_pct is not None or mem_pct is not None or gpu_pct is not None or gpu_mem_pct is not None)
    if has_live_metrics:
      print()
      print("-- Live Utilization " + "-" * 60)
      if cpu_pct is not None:
        print(f"CPU Usage:      {cpu_pct}%")
      if mem_pct is not None:
        print(f"RAM Usage:      {mem_pct}%")
      if gpu_pct is not None:
        print(f"GPU Compute:    {gpu_pct}%")
      if gpu_mem_pct is not None:
        print(f"GPU VRAM:       {gpu_mem_pct}%")

    print()
    print("-- Network & Access " + "-" * 60)
    print(f"SSH Endpoint:   {ssh_endpoint}")
    print(f"SSH Command:    {ssh_cmd}")
    print(f"Docker Image:   {image}")
    print("=" * 80)
  else:
    try:
      inst = provider.get_instance(target_pod_id)
    except Exception as e:
      fatal(f"Instance '{target_pod_id}' not found: {e}", exc=e.__class__)

    if not inst:
      fatal(f"Instance '{target_pod_id}' not found.", FileNotFoundError)

    save_last_pod_id(target_pod_id, provider=provider.name)

    raw_data = inst.raw if (inst.raw and isinstance(inst.raw, dict)) else asdict(inst)

    if getattr(args, "json_output", False):
      print(json.dumps(raw_data, indent=2))
      return

    name = inst.name or f"{provider.name}-{target_pod_id}"
    status = inst.status or "UNKNOWN"
    raw = inst.raw if isinstance(inst.raw, dict) else {}
    pod_type = (
        raw.get("podType")
        or ("INTERRUPTIBLE" if raw.get("is_bid") else "ON-DEMAND" if "is_bid" in raw else None)
        or raw.get("type")
        or provider.name.upper()
    )

    cost = inst.cost_per_hr
    cost_str = f"${cost:.2f} / hr" if isinstance(cost, (int, float)) else "N/A"

    uptime_sec = inst.uptime_seconds
    if uptime_sec is None:
      duration = raw.get("duration")
      if duration is not None:
        try:
          uptime_sec = int(float(duration))
        except (ValueError, TypeError):
          pass
      elif raw.get("uptime_mins"):
        try:
          uptime_sec = int(float(raw.get("uptime_mins")) * 60)
        except (ValueError, TypeError):
          pass
    uptime_str = format_uptime(uptime_sec)
    expiration_str = format_expiration(raw.get("end_date") or raw.get("expiration") or raw.get("expires_at"))

    created_at = raw.get("createdAt") or raw.get("created_at") or raw.get("start_date") or ""
    created_display = ""
    if isinstance(created_at, (int, float)):
      try:
        created_display = datetime.fromtimestamp(created_at, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
      except Exception:
        created_display = str(created_at)
    elif isinstance(created_at, str) and created_at:
      if "T" in created_at:
        created_display = created_at.replace("T", " ").split(".")[0] + " UTC"
      else:
        created_display = created_at

    location = raw.get("geolocation") or raw.get("datacenter") or raw.get("region") or raw.get("location") or "N/A"

    gpu_count = inst.gpu_count or 0
    gpu_name = inst.gpu_name or raw.get("gpu_name") or raw.get("gpuType") or "GPU"
    vram_map = get_gpu_vram_map()
    vram_per_gpu = vram_map.get(gpu_name.lower())
    if not vram_per_gpu:
      gpu_ram = raw.get("gpu_ram") or raw.get("memoryInGb") or raw.get("gpu_memory")
      if gpu_ram is not None:
        try:
          ram_val = float(gpu_ram)
          vram_per_gpu = round(ram_val / 1024) if ram_val > 256 else round(ram_val)
        except (ValueError, TypeError):
          pass

    if gpu_count > 0:
      if vram_per_gpu:
        total_vram = vram_per_gpu * gpu_count
        if gpu_count == 1:
          gpu_display = f"1x {gpu_name} ({vram_per_gpu} GB VRAM)"
        else:
          gpu_display = f"{gpu_count}x {gpu_name} ({vram_per_gpu} GB each, {total_vram} GB total VRAM)"
      else:
        gpu_display = f"{gpu_count}x {gpu_name}"
    else:
      gpu_display = "CPU only (no dedicated GPU)"

    vcpu = inst.vcpu_count or raw.get("cpu_cores") or raw.get("vcpu")
    cpu_name = raw.get("cpu_name")
    if cpu_name and vcpu:
      vcpu_str = f"{vcpu} vCPUs ({cpu_name})"
    elif vcpu:
      vcpu_str = f"{vcpu} vCPUs"
    else:
      vcpu_str = "N/A"

    ram = inst.memory_gb
    if ram is not None:
      ram_str = f"{ram:.1f} GB" if isinstance(ram, float) and not ram.is_integer() else f"{int(ram)} GB"
    else:
      ram_str = "N/A"

    disk = inst.disk_gb
    if disk is not None:
      disk_str = f"{disk:.1f} GB" if isinstance(disk, float) and not disk.is_integer() else f"{int(disk)} GB"
    else:
      disk_str = "N/A"

    v_disk_str = "None"

    cpu_pct = raw.get("cpu_util")
    mem_pct = raw.get("mem_usage") or raw.get("mem_util")
    gpu_pct = raw.get("gpu_util")
    gpu_mem_pct = raw.get("vmem_usage") or raw.get("vram_usage") or raw.get("gpu_mem_util")

    ssh_host = inst.ssh_host
    ssh_port = inst.ssh_port
    ssh_user = getattr(inst, "ssh_user", None) or "root"
    if ssh_host and ssh_port and ssh_port != "unknown":
      ssh_endpoint = f"{ssh_host}:{ssh_port}"
      ssh_cmd = f"ssh -p {ssh_port} {ssh_user}@{ssh_host}"
    else:
      ssh_endpoint = "N/A"
      ssh_cmd = "N/A"

    image = inst.image_name or raw.get("image_uuid") or raw.get("image") or "N/A"

    print("=" * 80)
    print(f"Pod Information: {name} ({target_pod_id})")
    print("=" * 80)
    print(f"Status:         {status} ({pod_type})")
    if created_display:
      print(f"Uptime:         {uptime_str} (created: {created_display})")
    else:
      print(f"Uptime:         {uptime_str}")
    if expiration_str:
      print(f"Expiration:     {expiration_str}")
    print(f"Cost:           {cost_str}")
    print(f"Datacenter:     {location}")
    print()
    print("-- Hardware & Resources " + "-" * 56)
    print(f"GPU:            {gpu_display}")
    print(f"CPU:            {vcpu_str}")
    print(f"Memory (RAM):   {ram_str}")
    print(f"Container Disk: {disk_str}")
    print(f"Network Volume: {v_disk_str}")

    has_live_metrics = (cpu_pct is not None or mem_pct is not None or gpu_pct is not None or gpu_mem_pct is not None)
    if has_live_metrics:
      print()
      print("-- Live Utilization " + "-" * 60)
      if cpu_pct is not None:
        print(f"CPU Usage:      {cpu_pct}%")
      if mem_pct is not None:
        print(f"RAM Usage:      {mem_pct}%")
      if gpu_pct is not None:
        print(f"GPU Compute:    {gpu_pct}%")
      if gpu_mem_pct is not None:
        print(f"GPU VRAM:       {gpu_mem_pct}%")

    print()
    print("-- Network & Access " + "-" * 60)
    print(f"SSH Endpoint:   {ssh_endpoint}")
    print(f"SSH Command:    {ssh_cmd}")
    print(f"Docker Image:   {image}")
    print("=" * 80)


def cmd_stop(args):
  target_pod_id = resolve_pod_id(args)
  stop_proxy_for_pod(target_pod_id)
  stop_tunnels_for_pod(target_pod_id)
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  print(f"Stopping pod '{target_pod_id}'...")
  try:
    if provider.name == "runpod":
      runpod.stop_pod(target_pod_id)
    else:
      provider.stop_instance(target_pod_id)
    print(f"Stop request sent for pod '{target_pod_id}'.")
  except Exception as e:
    fatal(f"Failed to stop pod: {e}", exc=e.__class__)


def cmd_terminate(args):
  target_pod_id = resolve_pod_id(args)
  stop_proxy_for_pod(target_pod_id)
  stop_tunnels_for_pod(target_pod_id)
  provider = resolve_provider(args=args, instance_id=target_pod_id)
  print(f"Terminating pod '{target_pod_id}'...")
  try:
    if provider.name == "runpod":
      runpod.terminate_pod(target_pod_id)
    else:
      provider.terminate_instance(target_pod_id)
    clear_last_pod_id_if_match(target_pod_id)
    print(f"Termination request sent for pod '{target_pod_id}'.")
  except Exception as e:
    fatal(f"Failed to terminate pod: {e}", exc=e.__class__)


def register_instance_parsers(subparsers, subparser_parent, provider):
  create_parser = subparsers.add_parser("create", parents=[subparser_parent], help="Create and launch a new instance")
  create_parser.add_argument("-t", "--template", default=None, help="Template or image identifier (e.g. 'template:<id>' or 'image:<name>').")
  create_parser.add_argument("--name", default="persistent-worker", help="Name of the instance (default: %(default)s)")
  create_parser.add_argument("--image-name", "--image_name", dest="image_name", default=None, help="Base image name")
  create_parser.add_argument("--gpu-type", default="NVIDIA GeForce RTX 4090", help="GPU type ID (default: %(default)s)")
  create_parser.add_argument("--volume-size", type=int, default=50, help="Container disk volume size in GB (default: %(default)s)")
  create_parser.add_argument("--ssh-key-path", help="Path to SSH public key file. If omitted, searches default keys in ~/.ssh/")
  create_parser.add_argument("--requirements-path", help="Path to requirements.txt file (optional)")
  create_parser.add_argument("--pip-packages", "--pip_packages", dest="pip_packages", nargs="+", help="Extra python packages to install in the virtual environment")
  create_parser.add_argument("--apt-packages", nargs="+", help="Extra apt packages to install (default: screen curl htop ffmpeg git)")
  create_parser.add_argument("--apt-packages-file", "--apt_packages_file", dest="apt_packages_file", help="Path to a file containing extra apt packages to install")
  create_parser.add_argument("--env", nargs="+", action=ParseEnv, default={}, help="Extra environment variables to set in the container (e.g. KEY=VALUE KEY2=VALUE2)")
  create_parser.add_argument("--env-file", "--env_file", dest="env_file", help="Path to a .env file containing environment variables to set in the container")
  create_parser.add_argument("--gpu-count", type=int, default=1, help="Number of GPUs to allocate (default: %(default)s)")
  create_parser.add_argument("--container-disk-size", type=int, default=30, help="Container local disk size in GB (default: %(default)s)")
  create_parser.add_argument("--volume-mount-path", "--volume_mount_path", default="/workspace", dest="volume_mount_path", help="Path inside the container where the volume is mounted (default: %(default)s)")
  create_parser.add_argument("--run-script", dest="run_script", help="Path to a local script to execute on the pod via SSH once initialized")
  create_parser.add_argument("--script-args", dest="script_args", default="", help="String arguments to pass to the script")
  create_parser.add_argument("-d", "--detach", dest="detach", action="store_true", help="Run the script in background on the pod without waiting")
  create_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  create_parser.add_argument("--no-wait-for-setup", dest="no_wait_for_setup", action="store_true", help="Do not wait for container disk setup to finish before executing script")
  create_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  create_parser.add_argument("--ssh-timeout", dest="ssh_timeout", type=int, default=900, help="Max seconds to wait for SSH and setup readiness (default: %(default)s)")
  create_parser.add_argument("--auth-proxy", action="store_true", default=False, help="Automatically start a local auth-injecting proxy and SSH tunnel for the new instance")
  create_parser.add_argument("--proxy-remote-port", type=int, default=8080, help="Remote port for the reverse tunnel when --auth-proxy is used (default: 8080)")
  create_parser.add_argument("--proxy-allow-write", default=None, help="Semicolon-separated path/bucket patterns permitted for write operations through the proxy")
  create_parser.add_argument("--min-duration", "--min_duration", dest="min_duration", default=None, help="Minimum rental duration before expiration (e.g. '24h', '7d', '168'). Filters out short-lived offers.")

  if isinstance(provider, BaseProvider):
    provider.register_create_args(create_parser)
    provider.register_commands(subparsers)
  else:
    prov_name = getattr(provider, "name", "runpod")
    real_prov = get_provider(prov_name)
    real_prov.register_create_args(create_parser)
    real_prov.register_commands(subparsers)
    if hasattr(provider, "register_create_args"):
      try:
        provider.register_create_args(create_parser)
      except Exception:
        pass
    if hasattr(provider, "register_commands"):
      try:
        provider.register_commands(subparsers)
      except Exception:
        pass

  wait_parser = subparsers.add_parser("wait", parents=[subparser_parent], help="Wait for an active or booting XPU instance to become ready and ensure environment setup is completed")
  wait_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the target pod/instance (defaults to last created pod)")
  wait_parser.add_argument("--ssh-timeout", dest="ssh_timeout", type=int, default=900, help="Max seconds to wait for instance and SSH readiness (default: %(default)s)")
  wait_parser.add_argument("--ssh-private-key-path", dest="ssh_private_key_path", help="Path to private SSH key (auto-detected if omitted)")
  wait_parser.add_argument("--ssh-config", dest="ssh_config", default=os.environ.get("RUNPOD_SSH_CONFIG"), help="Path to custom SSH config file (e.g. /dev/null), or RUNPOD_SSH_CONFIG env var")
  wait_parser.add_argument("--volume-mount-path", dest="volume_mount_path", default="/workspace", help="Mount path of the persistent volume (default: %(default)s)")
  wait_parser.add_argument("-v", "--verbose", dest="verbose", action="store_true", default=False, help="Show detailed connection and setup progress")

  list_parser = subparsers.add_parser("list", parents=[subparser_parent], help="List all your XPU instances")
  list_parser.add_argument("--region", default=None, help="Target region (e.g. for AWS)")
  list_parser.add_argument("--aws-profile", dest="aws_profile", default=None, help="AWS profile name")
  list_parser.add_argument("--project", default=None, help="GCP project ID")
  list_parser.add_argument("--zone", default=None, help="GCP compute zone")

  info_parser = subparsers.add_parser("info", parents=[subparser_parent], help="Show detailed information about an XPU instance")
  info_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod (defaults to last created pod)")
  info_parser.add_argument("pod_id", nargs="?", default=None, help="The ID of the pod (optional, defaults to last created pod)")
  info_parser.add_argument("--json", action="store_true", dest="json_output", default=False, help="Output raw pod details in JSON format")

  stop_parser = subparsers.add_parser("stop", parents=[subparser_parent], help="Stop a running XPU instance")
  stop_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod to stop (defaults to last created pod)")
  stop_parser.add_argument("pod_id", nargs="?", default=None, help="The ID of the pod to stop (optional, defaults to last created pod)")

  terminate_parser = subparsers.add_parser("terminate", parents=[subparser_parent], help="Terminate (delete) an XPU instance")
  terminate_parser.add_argument("-p", "--pod", dest="pod", default=None, help="The ID of the pod to terminate (defaults to last created pod)")
  terminate_parser.add_argument("pod_id", nargs="?", default=None, help="The ID of the pod to terminate (optional, defaults to last created pod)")
