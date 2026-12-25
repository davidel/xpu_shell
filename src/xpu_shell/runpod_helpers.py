import difflib
import runpod

from xpu_shell.providers import parse_ssh_command
from xpu_shell.state import fatal


def run_graphql(query):
  from runpod.api.graphql import run_graphql_query
  return run_graphql_query(query)


def get_valid_gpus():
  try:
    gpus = runpod.get_gpus()
    return [g.get("id") for g in gpus if g.get("id")]
  except Exception:
    return None


def resolve_gpu_type(user_input, valid_gpus):
  if not valid_gpus:
    return user_input

  if user_input in valid_gpus:
    return user_input

  user_lower = user_input.lower()
  for gpu in valid_gpus:
    if gpu.lower() == user_lower:
      return gpu

  matches = [gpu for gpu in valid_gpus if user_lower in gpu.lower()]

  if len(matches) == 1:
    print(f"Auto-resolved GPU type '{user_input}' to '{matches[0]}'")
    return matches[0]
  elif len(matches) > 1:
    options_str = ", ".join(f"'{m}'" for m in matches)
    fatal(f"GPU type '{user_input}' is ambiguous. Did you mean one of: {options_str}?", ValueError)

  close_matches = difflib.get_close_matches(user_input, valid_gpus, n=3, cutoff=0.4)
  if close_matches:
    options_str = ", ".join(f"'{m}'" for m in close_matches)
    fatal(f"GPU type '{user_input}' not found. Did you mean: {options_str}?", ValueError)

  fatal("GPU type '{0}' not found and no close matches detected.".format(user_input), ValueError)


def get_pod_ssh_endpoint(pod_info):
  if not pod_info or not isinstance(pod_info, dict):
    return None, None

  ssh_host = None
  ssh_port = None

  ssh_block = pod_info.get("ssh")
  if isinstance(ssh_block, dict):
    direct = ssh_block.get("direct")
    if isinstance(direct, dict):
      ssh_host = direct.get("host")
      ssh_port = direct.get("port")
      if not ssh_host or not ssh_port:
        c_host, c_port = parse_ssh_command(direct.get("command"))
        ssh_host = ssh_host or c_host
        ssh_port = ssh_port or c_port

  if not ssh_host or not ssh_port:
    runtime = pod_info.get("runtime") or {}
    ports = runtime.get("ports") or []
    if isinstance(ports, list):
      for p in ports:
        if not isinstance(p, dict):
          continue
        priv = p.get("private") if p.get("private") is not None else p.get("privatePort")
        if priv == 22:
          pub = p.get("public") if p.get("public") is not None else p.get("publicPort")
          if pub is None:
            pub = p.get("isExternal")
          ssh_port = pub
          ssh_host = p.get("ip") or p.get("address")
          break

    if not ssh_host:
      ssh_host = pod_info.get("ipAddress") or pod_info.get("address")

    if not ssh_port and isinstance(ports, dict):
      ssh_port = ports.get("public") or ports.get("publicPort") or ports.get("isExternal")

  if not ssh_host or not ssh_port:
    ssh_block = pod_info.get("ssh")
    if isinstance(ssh_block, dict):
      proxy = ssh_block.get("proxy")
      if isinstance(proxy, dict):
        p_host = proxy.get("host")
        p_port = proxy.get("port")
        if not p_host or not p_port:
          c_host, c_port = parse_ssh_command(proxy.get("command"))
          p_host = p_host or c_host
          p_port = p_port or c_port
        ssh_host = ssh_host or p_host
        ssh_port = ssh_port or p_port

  if ssh_port is not None:
    try:
      ssh_port = int(ssh_port)
    except (ValueError, TypeError):
      ssh_port = None

  return ssh_host, ssh_port


def get_gpu_vram_map():
  try:
    gpus = runpod.get_gpus()
    vram_map = {}
    for g in gpus:
      mem = g.get("memoryInGb")
      if mem is not None:
        if g.get("id"):
          vram_map[g["id"].lower()] = mem
        if g.get("displayName"):
          vram_map[g["displayName"].lower()] = mem
    return vram_map
  except Exception:
    return {}


def get_detailed_pod(pod_id):
  query = f"""
  query PodDetails {{
    pod(input: {{podId: "{pod_id}"}}) {{
      id
      name
      desiredStatus
      lastStatusChange
      createdAt
      uptimeSeconds
      costPerHr
      podType
      imageName
      dockerArgs
      dockerId
      env
      vcpuCount
      memoryInGb
      containerDiskInGb
      volumeInGb
      volumeMountPath
      gpuCount
      machineId
      ports
      runtime {{
        uptimeInSeconds
        ports {{
          ip
          isIpPublic
          privatePort
          publicPort
          type
        }}
        container {{
          cpuPercent
          memoryPercent
        }}
        gpus {{
          id
          gpuUtilPercent
          memoryUtilPercent
        }}
      }}
      machine {{
        gpuDisplayName
        gpuTypeId
        podHostId
        location
        dataCenterId
      }}
    }}
  }}
  """
  try:
    res = run_graphql(query)
    pod = res.get("data", {}).get("pod")
    if pod:
      return pod
  except Exception:
    pass

  try:
    return runpod.get_pod(pod_id)
  except Exception as e:
    fatal(f"Failed to fetch pod info: {e}", exc=e.__class__)


def get_pod_template(template_id):
  try:
    query = f"""
    query PodTemplate {{
      podTemplate(id: "{template_id}") {{
        id
        name
        imageName
      }}
    }}
    """
    response = run_graphql(query)
    template = response.get("data", {}).get("podTemplate")
    if template:
      return template
  except Exception:
    pass

  templates = get_pod_templates()
  for t in templates:
    if t.get("id") == template_id:
      return t

  return None


def get_pod_templates():
  try:
    query = """
    query PodTemplates {
      myself {
        podTemplates {
          id
          name
          imageName
        }
      }
    }
    """
    response = run_graphql(query)
    return response.get("data", {}).get("myself", {}).get("podTemplates", [])
  except Exception as e:
    fatal(f"Failed to retrieve templates: {e}", exc=e.__class__)
