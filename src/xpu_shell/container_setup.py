import os
from pathlib import Path
import shlex
import tempfile

from xpu_shell.ssh_runner import execute_remote_script
from xpu_shell.state import fatal


def read_ssh_key(key_path):
  with open(key_path, "r") as f:
    return f.read().strip()


def get_ssh_key(key_path_str=None):
  if key_path_str:
    key_path = Path(key_path_str).expanduser()
    if not key_path.exists():
      fatal(f"SSH key not found at {key_path}", FileNotFoundError)
    return read_ssh_key(key_path)

  # Check default paths in ~/.ssh
  ssh_dir = Path.home() / ".ssh"
  if ssh_dir.exists():
    for name in ["id_rsa.pub", "id_ed25519.pub", "id_ecdsa.pub", "id_dsa.pub"]:
      key_path = ssh_dir / name
      if key_path.exists():
        print(f"Using default SSH key: {key_path}")
        return read_ssh_key(key_path)

  fatal(
      "No SSH key path provided and no default key (id_rsa.pub, id_ed25519.pub, id_ecdsa.pub, id_dsa.pub) found in ~/.ssh/",
      FileNotFoundError
  )


def read_requirements(req_path_str=None):
  if not req_path_str:
    req_path = Path("requirements.txt")
    if not req_path.exists():
      return ""
  else:
    req_path = Path(req_path_str).expanduser()
    if not req_path.exists():
      fatal(f"Requirements file not found at {req_path}", FileNotFoundError)

  with open(req_path, "r") as f:
    return f.read()


def parse_env_file(file_path_str):
  file_path = Path(file_path_str).expanduser()
  if not file_path.exists():
    fatal(f"Environment file not found at {file_path}", FileNotFoundError)

  env_dict = {}
  with open(file_path, "r") as f:
    for line in f:
      line = line.strip()
      if not line or line.startswith("#"):
        continue
      if line.startswith("export "):
        line = line[7:].strip()
      if "=" in line:
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'"))):
          v = v[1:-1]
        env_dict[k] = v
  return env_dict


def read_apt_packages_file(file_path_str):
  file_path = Path(file_path_str).expanduser()
  if not file_path.exists():
    fatal(f"Apt packages file not found at {file_path}", FileNotFoundError)

  packages = []
  with open(file_path, "r") as f:
    for line in f:
      line = line.strip()
      if not line or line.startswith("#"):
        continue
      packages.extend(line.split())
  return packages


def build_container_setup_script(apt_packages, requirements_content, pip_packages, volume_mount_path):
  apt_packages_str = " ".join(shlex.quote(p) for p in apt_packages) if apt_packages else ""
  pip_packages_str = " ".join(shlex.quote(p) for p in pip_packages) if pip_packages else ""

  lines = [
      "#!/bin/bash",
      "set -eo pipefail",
      "",
      "log() {",
      '  echo "[$(date \'+%Y-%m-%d %H:%M:%S\')] [setup] $*"',
      "}",
      "",
      'log "Starting container environment setup..."',
      f'mkdir -p "{volume_mount_path}" 2>/dev/null || true'
  ]

  if apt_packages_str:
    lines.extend([
        f'log "Updating apt repositories and installing packages: {apt_packages_str}..."',
        'dpkg --configure -a 2>/dev/null || true',
        f"apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y {apt_packages_str}",
        'log "Apt packages installed successfully."'
    ])

  if requirements_content.strip() or pip_packages_str:
    lines.extend([
        'log "Configuring system pip for container environment..."',
        'mkdir -p /etc',
        'if [ ! -f /etc/pip.conf ]; then',
        '  cat <<\'EOF\' > /etc/pip.conf',
        '[global]',
        'break-system-packages = true',
        'EOF',
        'elif ! grep -q "break-system-packages" /etc/pip.conf 2>/dev/null; then',
        '  echo -e "\\n[global]\\nbreak-system-packages = true" >> /etc/pip.conf',
        'fi',
        'export PIP_BREAK_SYSTEM_PACKAGES=1',
        'touch /etc/environment 2>/dev/null || true',
        'if ! grep -q "PIP_BREAK_SYSTEM_PACKAGES" /etc/environment 2>/dev/null; then',
        '  echo "PIP_BREAK_SYSTEM_PACKAGES=1" >> /etc/environment',
        'fi',
        'touch /root/.profile 2>/dev/null || true',
        'if ! grep -q "PIP_BREAK_SYSTEM_PACKAGES" /root/.profile 2>/dev/null; then',
        '  echo "export PIP_BREAK_SYSTEM_PACKAGES=1" >> /root/.profile',
        'fi',
        'touch /root/.bashrc 2>/dev/null || true',
        'if ! grep -q "PIP_BREAK_SYSTEM_PACKAGES" /root/.bashrc 2>/dev/null; then',
        '  echo "export PIP_BREAK_SYSTEM_PACKAGES=1" >> /root/.bashrc',
        'fi'
    ])

  escaped_requirements = requirements_content.replace("'", "'\\''")
  if requirements_content.strip():
    lines.extend([
        'log "Writing requirements.txt..."',
        f'mkdir -p "{volume_mount_path}" 2>/dev/null || true',
        f"echo '{escaped_requirements}' > \"{volume_mount_path}/requirements.txt\"",
        f'log "Installing packages from {volume_mount_path}/requirements.txt..."',
        f'pip install -r "{volume_mount_path}/requirements.txt"'
    ])

  if pip_packages_str:
    lines.extend([
        f'log "Installing command-line pip packages: {pip_packages_str}..."',
        f'pip install {pip_packages_str}'
    ])

  lines.extend([
      f'mkdir -p "{volume_mount_path}" 2>/dev/null || true',
      f'touch "{volume_mount_path}/.setup_complete" 2>/dev/null || touch /tmp/.setup_complete',
      'log "Container environment setup finished successfully."'
  ])

  return "\n".join(lines) + "\n"


def run_container_setup(
    host,
    port,
    setup_script_content,
    private_key_path=None,
    detach=False,
    ssh_timeout=180,
    ssh_config_path=None,
    verbose=False,
    ssh_user="root"
):
  with tempfile.NamedTemporaryFile(mode="w", suffix="_setup_container.sh", delete=False) as tf:
    tf.write(setup_script_content)
    temp_path = tf.name

  try:
    print("\nRunning container environment setup via SSH...")
    kwargs = {}
    if ssh_user and ssh_user != "root":
      kwargs["ssh_user"] = ssh_user
    res = execute_remote_script(
        host=host,
        port=port,
        script_path=temp_path,
        script_args="",
        detach=detach,
        private_key_path=private_key_path,
        wait_for_setup_flag=False,
        ssh_timeout=ssh_timeout,
        ssh_config_path=ssh_config_path,
        verbose=verbose,
        **kwargs
    )
    if not detach and res.get("exit_code", 0) != 0:
      fatal(f"Container setup failed with exit code: {res.get('exit_code')}")
    return res
  finally:
    if os.path.exists(temp_path):
      os.remove(temp_path)
