import os
from pathlib import Path
import sys

from xpu_shell.providers import get_instance_context, save_last_provider


CONFIG_DIR = Path.home() / ".config" / "xpu_shell"
LAST_POD_ID_FILE = CONFIG_DIR / ".last_pod_id"
LAST_JOB_ID_FILE = CONFIG_DIR / ".last_job_id"


def fatal(msg, exc=RuntimeError):
  print(msg, file=sys.stderr)
  raise exc(msg)


def get_config_dir():
  custom_dir = os.environ.get("XPU_SHELL_CONFIG_DIR") or os.environ.get("RUNPOD_SHELL_CONFIG_DIR")
  if custom_dir:
    return Path(custom_dir)
  return CONFIG_DIR


def get_last_pod_id_file():
  custom_file = os.environ.get("XPU_SHELL_LAST_POD_ID_FILE")
  if custom_file:
    return Path(custom_file)
  if "XPU_SHELL_CONFIG_DIR" in os.environ or "RUNPOD_SHELL_CONFIG_DIR" in os.environ:
    return get_config_dir() / ".last_pod_id"
  return LAST_POD_ID_FILE


def _read_pod_stack():
  try:
    target_file = get_last_pod_id_file()
    if target_file.exists():
      return [line.strip() for line in target_file.read_text().splitlines() if line.strip()]
  except Exception:
    pass
  return []


def _write_pod_stack(stack):
  target_file = get_last_pod_id_file()
  if not stack:
    target_file.unlink(missing_ok=True)
    return
  target_file.parent.mkdir(parents=True, exist_ok=True)
  target_file.write_text("\n".join(stack[:50]))


def save_last_pod_id(pod_id, provider=None):
  try:
    pid = str(pod_id).strip()
    if not pid:
      return
    stack = [item for item in _read_pod_stack() if item != pid]
    stack.insert(0, pid)
    _write_pod_stack(stack)
    if provider:
      save_last_provider(provider)
  except Exception:
    pass


def get_last_pod_id():
  stack = _read_pod_stack()
  return stack[0] if stack else None


def clear_last_pod_id_if_match(pod_id):
  try:
    pid = str(pod_id).strip()
    stack = _read_pod_stack()
    if pid in stack:
      new_stack = [item for item in stack if item != pid]
      _write_pod_stack(new_stack)
      if new_stack:
        ctx_prov = get_instance_context(new_stack[0]).get("provider")
        if ctx_prov:
          save_last_provider(ctx_prov)
  except Exception:
    pass


def get_last_job_id_file():
  custom_file = os.environ.get("XPU_SHELL_LAST_JOB_ID_FILE")
  if custom_file:
    return Path(custom_file)
  if "XPU_SHELL_CONFIG_DIR" in os.environ:
    return get_config_dir() / ".last_job_id"
  return LAST_JOB_ID_FILE


def save_last_job_id(job_id):
  try:
    target_file = get_last_job_id_file()
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(str(job_id).strip())
  except Exception:
    pass


def get_last_job_id():
  try:
    target_file = get_last_job_id_file()
    if target_file.exists():
      jid = target_file.read_text().strip()
      if jid:
        return jid
  except Exception:
    pass
  return None


def clear_last_job_id_if_match(job_id):
  try:
    target_file = get_last_job_id_file()
    if target_file.exists() and target_file.read_text().strip() == str(job_id).strip():
      target_file.unlink(missing_ok=True)
  except Exception:
    pass


def get_pending_setup_file(pod_id):
  return get_config_dir() / f".setup_{pod_id}.sh"


def save_pending_setup(pod_id, content):
  try:
    p_file = get_pending_setup_file(pod_id)
    p_file.parent.mkdir(parents=True, exist_ok=True)
    p_file.write_text(content)
  except Exception:
    pass


def get_pending_setup(pod_id):
  try:
    p_file = get_pending_setup_file(pod_id)
    if p_file.exists():
      return p_file.read_text()
  except Exception:
    pass
  return None


def clear_pending_setup(pod_id):
  try:
    p_file = get_pending_setup_file(pod_id)
    p_file.unlink(missing_ok=True)
  except Exception:
    pass


def resolve_pod_id(args):
  explicit_pod_id = getattr(args, "pod", None) or getattr(args, "pod_id", None)
  if explicit_pod_id:
    save_last_pod_id(explicit_pod_id)
    return explicit_pod_id
  pod_id = get_last_pod_id()
  if not pod_id:
    fatal(
        f"No pod ID specified and no previous pod ID found in {get_last_pod_id_file()}. "
        "Please specify -p/--pod <pod_id>."
    )
  return pod_id


def resolve_job_id(args, required=True):
  job_id = getattr(args, "job", None)
  if job_id:
    save_last_job_id(job_id)
  else:
    job_id = get_last_job_id()
  if not job_id and required:
    fatal(
        f"No job ID specified and no previous job ID found in {get_last_job_id_file()}. "
        "Please specify -j/--job <job_id>."
    )
  return job_id
