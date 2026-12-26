# XPU Shell (`xpush`)

<p align="center">
  <img src="https://raw.githubusercontent.com/davidel/xpu_shell/main/assets/LOGO.png" alt="xpu_shell" width="600">
</p>

[![CI](https://github.com/davidel/xpu_shell/actions/workflows/ci.yml/badge.svg)](https://github.com/davidel/xpu_shell/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

A unified command-line interface to provision, execute, and supervise workloads on AI accelerators across multiple cloud providers (**RunPod**, **Vast.ai**, **Spheron**, **CloudRift**, **Lium**, **AWS**, and **Google Cloud**) with persistent network volumes, customized environments, and automatic SSH setup.

## Features

- **Multi-Cloud Accelerator Support**: Manage instances across **RunPod**, **Vast.ai**, **Spheron**, **CloudRift**, **Lium**, **AWS (EC2)**, and **Google Cloud (Compute Engine)** using a single unified CLI, with automatic provider detection from instance IDs or state.
- **Fast CLI Ergonomics (`xpush`)**: Provided with short `xpush` and full `xpu-shell` command aliases (plus backward-compatible `runpod-shell`).
- **Docker-like Subcommands**: Simple interface to `create`, `list`, `info`, `stop`, `terminate`, `templates`, `gpus`, `run`, `exec`, and `cp`.
- **Rich Instance Inspection (`info`)**: Inspect comprehensive specifications including GPU model, VRAM size, allocated vCPUs, system RAM, disk volumes, live utilization metrics (CPU %, RAM %, GPU %, VRAM %), uptime, cost, and direct SSH connection details.
- **Automatic Instance & Job Memory**: Automatically remembers the last created instance ID and provider in `~/.config/xpu_shell/.last_pod_id` and the last executed detached or referenced job ID in `~/.config/xpu_shell/.last_job_id`. All commands (`run`, `exec`, `ps`, `logs`, `kill`, `cp`, `stop`, `terminate`) work seamlessly without having to re-type the instance ID.

- **Seamless File Transfers (`cp`)**: Transfer files and directories to and from remote instances via `scp` with intuitive `[instance_id:]path` and `:/path` syntax, automatic SSH port & key resolution, recursive copying (`-r`), and attribute preservation (`-P`).
- **In-Memory Secret & Environment Injection**: Pass sensitive secrets (e.g. S3/GCS keys, R2 tokens) into remote scripts in-memory via SSH with `--env` / `-e` or `--env-file` without persisting credentials to the remote disk.
- **Auth-Injecting Egress Proxy & SSH Tunneling**: Keep upstream credentials (HuggingFace, AWS, Cloudflare R2, Google Cloud Storage, WandB, Civitai, GitHub) entirely on your local workstation with `proxy`, and manage general-purpose local (`-L`) or remote (`-R`) SSH port-forwarding tunnels with `tunnel`.
- **Graceful Job Termination**: Kills remote jobs by sending `SIGTERM` first, monitoring exit status, and escalating to `SIGKILL` after a configurable timeout (default: 30s).
- **GPU Querying & Marketplace Resolution**: List available GPU types and pricing using `gpus` with regex filtering across all supported providers.
- **Smart SSH Key Auto-Detection**: Searches for standard SSH public keys (`id_rsa.pub`, `id_ed25519.pub`, `id_ecdsa.pub`, `id_dsa.pub`) in your local `~/.ssh/` directory automatically.
- **SSH Isolation & Sandbox Support**: Support for custom SSH config files via `--ssh-config` or `RUNPOD_SSH_CONFIG` / `XPU_SSH_CONFIG` (e.g. `/dev/null`).

---

## Installation

1. **Install the package**:

   From source:
   ```bash
   pip install .
   ```
   Or for editable development mode:
   ```bash
   pip install -e .
   ```

2. **Provider Authentication**:
   Set your provider credentials depending on which cloud(s) you use:
   ```bash
   # For RunPod:
   export RUNPOD_API_KEY="your_runpod_api_key"

   # For Vast.ai:
   export VAST_API_KEY="your_vast_api_key"
   # (Vast also automatically detects ~/.vast_api_key)

   # For Spheron:
   export SPHERON_API_KEY="your_spheron_api_key"
   # (Spheron also automatically detects ~/.spheron_api_key)

   # For CloudRift:
   export CLOUDRIFT_API_KEY="your_cloudrift_api_key"
   # (CloudRift also automatically detects ~/.cloudrift_api_key)

   # For Lium:
   export LIUM_API_KEY="your_lium_api_key"
   # (Lium also automatically detects ~/.lium_api_key or ~/.config/lium/api_key)
   ```

   For **AWS** and **Google Cloud**, `xpush` uses the standard cloud SDK credentials on your machine (no `--api-key` needed):
   ```bash
   # For AWS (uses ~/.aws/credentials, IAM role, or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY):
   export AWS_REGION="us-east-1"          # optional (defaults to SDK profile or us-east-1)
   # export AWS_PROFILE="my-profile"      # optional

   # For Google Cloud (uses Application Default Credentials, e.g. `gcloud auth application-default login`):
   export GOOGLE_CLOUD_PROJECT="my-gcp-project"
   export GCP_ZONE="us-central1-a"        # optional (defaults to us-central1-a)
   ```

   *(Optional)* Configure or isolate the persistence directory (defaults to `~/.config/xpu_shell`):
   ```bash
   export XPU_SHELL_CONFIG_DIR="/path/to/config"
   ```

> **Note:** Once installed, both `xpush` and `xpu-shell` are available in your `PATH`.

### AWS & Google Cloud Prerequisites & Permissions

> [!TIP]
> You can automate the IAM/project/API/firewall setup below using the included `xpush_setup` helper once you are logged into the `aws` or `gcloud` CLI:
> ```bash
> # Create an isolated 'xpu-shell' IAM user & ~/.aws/credentials profile (idempotent; add --force to recreate):
> xpush_setup aws --name xpu-shell --region us-east-1
>
> # Create/verify a GCP project, link billing, enable APIs, and set up firewall/ADC (add --service-account for a JSON key):
> xpush_setup gcp --name my-xpu-project --zone us-central1-a
> ```
> If the user or project already exists, `xpush_setup` leaves it unchanged and prints the `export` commands for your shell.

#### AWS (EC2)
- **Login**: Run `aws configure` (or `aws sso login --profile <name>`), export `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, or use an attached IAM role.
- **IAM Permissions**:
  - **Required (EC2)**: `ec2:DescribeInstances`, `ec2:RunInstances`, `ec2:StopInstances`, `ec2:StartInstances`, `ec2:TerminateInstances`, `ec2:DescribeInstanceTypes`, `ec2:DescribeImages`, `ec2:DescribeSecurityGroups`, `ec2:CreateSecurityGroup`, `ec2:AuthorizeSecurityGroupIngress`, `ec2:DescribeKeyPairs`, `ec2:ImportKeyPair`, `ec2:CreateTags`, `ec2:DescribeRegions` (plus `ec2:DescribeSubnets` if passing `--subnet-id`).
  - **Optional (Pricing)**: `pricing:GetProducts` so `xpush gpus` displays On-Demand hourly prices (falls back to `N/A` if omitted).
- **GPU Quota**: New AWS accounts often start with a `0` vCPU limit for GPU (`G` and `P`) instances—request an increase in *AWS Service Quotas* if launching fails due to quota.

#### Google Cloud (Compute Engine)
- **Login (Application Default Credentials)**:
  - On a workstation, run `gcloud auth application-default login` (`gcloud auth login` alone only authenticates the `gcloud` CLI, not Python SDKs).
  - In headless/CI environments, set `export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"`.
- **Enable APIs**:
  ```bash
  gcloud services enable compute.googleapis.com --project "$GOOGLE_CLOUD_PROJECT"
  # Optional, for GPU hourly pricing in `xpush gpus`:
  gcloud services enable cloudbilling.googleapis.com --project "$GOOGLE_CLOUD_PROJECT"
  ```
- **IAM Roles**: Grant **Compute Instance Admin (v1)** + **Compute Security Admin** (needed to create/reuse the `xpu-shell-allow-ssh` firewall rule), or **Compute Admin**.
- **GPU Quota**: New GCP projects default to `0` GPU quota—request GPU quota (e.g. `NVIDIA_L4_GPUS`, `NVIDIA_T4_GPUS`, or `GPUS_ALL_REGIONS`) under *IAM & Admin → Quotas*.

#### Running Without Local Cloud Credentials (`superproxy`)
If you run `xpush` inside a sandboxed container or environment where AWS/GCP credentials stay on the host behind [`superproxy`](https://github.com/davidel/superproxy), point `xpush` at the proxy endpoints:
```bash
# AWS via superproxy (dummy keys satisfy boto3 client-side; superproxy signs on the host)
export AWS_ACCESS_KEY_ID="dummy"
export AWS_SECRET_ACCESS_KEY="dummy"
export AWS_ENDPOINT_URL_EC2="http://host.docker.internal:9400/ec2"
export AWS_ENDPOINT_URL_PRICING="http://host.docker.internal:9400/aws-pricing"

# GCP via superproxy (uses AnonymousCredentials + REST transport automatically)
export GOOGLE_CLOUD_PROJECT="my-gcp-project"
export GCE_ENDPOINT="http://host.docker.internal:9400/gce"
export GCP_BILLING_ENDPOINT="http://host.docker.internal:9400/gcp-billing"
```


---

## Command Reference

### Global Options
Every subcommand supports the following options:
* `--api-key`: API key for API-key-based providers (RunPod, Vast.ai, Spheron, CloudRift, or Lium). Defaults to `RUNPOD_API_KEY`, `VAST_API_KEY` / `~/.vast_api_key`, `SPHERON_API_KEY` / `~/.spheron_api_key`, `CLOUDRIFT_API_KEY` / `~/.cloudrift_api_key`, or `LIUM_API_KEY` / `~/.lium_api_key`. Not required for AWS or Google Cloud.
* `--provider`: Target provider (`runpod`, `vast`, `spheron`, `cloudrift`, `lium`, `aws`, or `gcp`). Defaults to auto-detecting from the target ID, provider-specific flags, the last used provider in `~/.config/xpu_shell/.last_provider`, or `runpod`.

---

### 1. `create`
Launches and configures a new GPU instance on your chosen provider.

```bash
xpush create [OPTIONS]
```

#### Common Options (All Providers)
| Flag | Default | Description |
|---|---|---|
| `--provider` | `runpod` | Target cloud provider (`runpod`, `vast`, `spheron`, `cloudrift`, `lium`, `aws`, or `gcp`). Auto-detected from provider-specific flags (e.g. `--offer-id`, `--instance-type`, `--zone`). |
| `-t`, `--template` | *None* | Template or image identifier (e.g. `template:<id>` or `image:<name>`). Auto-dispatches to provider template or container/OS image across all providers. |
| `--name` | `persistent-worker` | Name of the instance |
| `--image-name` | *Provider default* | Base image for the container (backward-compatible alias for `--template image:<name>`) |
| `--gpu-type` | `NVIDIA GeForce RTX 4090` | GPU type to provision (supports substring and fuzzy matching, e.g. `4090`) |
| `--gpu-count` | `1` | Number of GPUs to allocate |
| `--volume-size` | `50` | Volume disk size in GB |
| `--ssh-key-path` | *None* | Path to public key (checks default paths if omitted) |
| `--requirements-path` | *None* | Path to `requirements.txt` file |
| `--pip-packages` | *None* | Extra Python packages to install |
| `--apt-packages` | *None* | Extra apt packages to install (default: `screen curl htop ffmpeg git`) |
| `--apt-packages-file` | *None* | Path to a file containing extra apt packages to install |
| `--env` | *None* | Environment variables (`KEY=VALUE`, or RunPod secret references `KEY='{{ RUNPOD_SECRET_<NAME> }}'`) |
| `--env-file` | *None* | Path to a `.env` file containing environment variables |
| `--container-disk-size` | `30` | Container local disk size in GB |
| `--volume-mount-path` | `/workspace` | Path inside container where the volume is mounted |
| `--run-script` | *None* | Path to a local script to execute on the instance via SSH once initialized |
| `--script-args` | `""` | String arguments to pass to the script |
| `-d`, `--detach` | `False` | Run script in background without waiting / streaming |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |
| `--no-wait-for-setup` | `False` | Do not wait for container disk setup to complete before executing script |
| `--ssh-timeout` | `180` | Max seconds to wait for SSH and setup readiness |

#### RunPod-Specific Options
These options are registered dynamically when targeting RunPod (`xpush --provider runpod create ...`):

| Flag | Default | Description |
|---|---|---|
| `--template-id` | *None* | Pod Template ID to deploy (auto-resolves container image name) |
| `--volume-id` | *None* | Persistent Network Volume ID to mount |
| `--cloud-type` | `SECURE` | Type of cloud network (`SECURE`, `COMMUNITY`, or `ALL`) |
| `--ports` | `22/tcp` | Container ports to expose |
| `--docker-args` | *None* | Optional custom docker arguments |
| `--vcpu-count` | `4` | Minimum number of vCPUs to allocate |
| `--memory` | `8` | Minimum CPU RAM in GB to allocate |

#### Vast.ai-Specific Options
These options are registered dynamically when targeting Vast.ai (`xpush --provider vast create ...`):

| Flag | Default | Description |
|---|---|---|
| `--offer-id` | *None* | Direct Vast.ai offer/ask ID to rent (auto-switches provider to `vast`) |

#### Spheron-Specific Options
These options are registered dynamically when targeting Spheron (`xpush --provider spheron create ...`):

| Flag | Default | Description |
|---|---|---|
| `--offer-id` | *None* | Direct Spheron offer ID to deploy |
| `--ssh-key-id` | *None* | Spheron pre-registered SSH key ID (auto-switches provider to `spheron`) |
| `--region` | *None* | Target deployment region (optional) |

#### CloudRift-Specific Options
These options are registered dynamically when targeting CloudRift (`xpush --provider cloudrift create ...`):

| Flag | Default | Description |
|---|---|---|
| `--datacenter` | *None* | Target CloudRift datacenter (e.g. `us-east-1`, optional, auto-switches provider to `cloudrift`) |

#### Lium-Specific Options
These options are registered dynamically when targeting Lium (`xpush --provider lium create ...`):

| Flag | Default | Description |
|---|---|---|
| `--executor-id` | *None* | Target Lium executor node UUID (optional, auto-switches provider to `lium`) |

#### AWS-Specific Options
These options are registered dynamically when targeting AWS (`xpush --provider aws create ...`):

| Flag | Default | Description |
|---|---|---|
| `--region` | `AWS_REGION` / `us-east-1` | Target AWS region (e.g. `us-east-1`, `us-west-2`) |
| `--instance-type` | *Auto-selected from `--gpu-type`* | Explicit EC2 instance type (e.g. `g5.xlarge`, `p4d.24xlarge`; auto-switches provider to `aws`) |
| `--subnet-id` | *Default VPC* | VPC Subnet ID to launch the instance into (auto-switches provider to `aws`) |
| `--security-group-id` | *Auto-created `xpu-shell-ssh`* | Security Group ID to attach; if omitted, `xpush` creates/reuses an SSH (port 22) security group |
| `--aws-profile` | `AWS_PROFILE` / *default* | AWS CLI/SDK profile name (auto-switches provider to `aws`) |
| `--spot` | `False` | Request an EC2 Spot instance instead of On-Demand |

> [!NOTE]
> When `--image-name` is omitted on AWS, `xpush` automatically selects the latest AWS Deep Learning Ubuntu AMI (or Ubuntu 22.04 AMI) in your region and connects using the appropriate SSH user (e.g. `ubuntu` or `ec2-user`) automatically.

#### GCP-Specific Options
These options are registered dynamically when targeting Google Cloud (`xpush --provider gcp create ...`):

| Flag | Default | Description |
|---|---|---|
| `--project` | `GOOGLE_CLOUD_PROJECT` / ADC default | GCP project ID (auto-switches provider to `gcp`) |
| `--zone` | `GCP_ZONE` / `us-central1-a` | GCP compute zone (e.g. `us-central1-a`, `europe-west4-a`; auto-switches provider to `gcp`) |
| `--machine-type` | *Auto-selected for GPU* | Explicit GCE machine type (e.g. `n1-standard-8`, `g2-standard-4`, `a2-highgpu-1g`; auto-switches provider to `gcp`) |
| `--spot` | `False` | Launch a GCE Spot (preemptible) VM |

> [!NOTE]
> On Google Cloud, `xpush` automatically creates/reuses the `xpu-shell-allow-ssh` firewall rule for port 22, attaches your local SSH public key via instance metadata, and uses the appropriate non-root SSH user (e.g. `ubuntu` or `debian`) across `run`, `exec`, `cp`, `logs`, and `ssh`.

> [!NOTE]
> `xpu-shell` uses provider-driven argument parsing. Provider-specific flags (e.g. `--offer-id` for Vast or `--template-id` for RunPod) are only registered for their respective provider and will be rejected if passed to an incompatible provider. Run `xpush --provider <name> create --help` to inspect provider-specific help.

> [!TIP]
> Creating an instance automatically saves its ID and provider to `~/.config/xpu_shell/.last_pod_id` and `~/.config/xpu_shell/.last_provider`, so subsequent commands (`exec`, `ps`, `logs`, etc.) seamlessly target it without passing any flags.

---

### 2. `list`
Lists active and stopped instances associated with your account, showing Instance ID, Name, Status, GPU type, and SSH connection endpoint.

```bash
# List instances for default/current provider:
xpush list

# Or specify a provider explicitly:
xpush list --provider vast
xpush list --provider runpod
```


---

### 3. `info`
Shows detailed information about a specific pod or the last created/used pod (mimicking the RunPod dashboard "Details" tab). Displays hardware specifications (GPU model & VRAM, allocated vCPUs, RAM size, container & volume disk sizes), live utilization metrics (CPU, RAM, GPU compute & VRAM), uptime, cost, datacenter location, and direct SSH connection strings. Supports `--json` for automation.

```bash
# Show info for the last created pod
xpush info

# Specify a pod explicitly
xpush info <pod-id>
xpush info -p <pod-id>
xpush info --pod <pod-id>

# Output raw JSON
xpush info <pod-id> --json
```

| Argument / Flag | Default | Description |
|---|---|---|
| `pod-id` | *None* | Target pod ID (optional positional, defaults to last created pod) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `--json` | `False` | Output raw pod details in JSON format |

---

### 4. `templates`
Lists available templates and container / OS images across any supported provider (**RunPod**, **Vast.ai**, **Spheron**). Displays prefixed identifiers (`template:<id>` vs `image:<name>`) that can be directly passed to `create --template`. Supports optional regex filtering.

```bash
# List templates for default provider (or RunPod)
xpush templates

# List templates and images on Vast.ai
xpush --provider vast templates

# List OS images on Spheron
xpush --provider spheron templates

# Filter templates by pattern (case-insensitive regex)
xpush templates pytorch
xpush --provider vast templates pytorch
xpush templates -r "pytorch|cuda"
```

| Argument / Flag | Default | Description |
|---|---|---|
| `filter` | *None* | Optional regex pattern to filter templates by ID, Name, or Image (case-insensitive) |
| `-r`, `--regex`, `--filter` | *None* | Optional regex pattern to filter templates by ID, Name, or Image (case-insensitive) |

---

### 5. `stop`
Stops a running pod (releases GPU resources, but retains data on the persistent network volume). If `<pod-id>` is omitted, automatically targets the last created pod.

```bash
# Stop the last created pod
xpush stop

# Or specify a pod explicitly
xpush stop <pod-id>
xpush stop -p <pod-id>
xpush stop --pod <pod-id>
```

| Argument / Flag | Default | Description |
|---|---|---|
| `pod-id` | *None* | The ID of the pod to stop (optional positional, defaults to last created pod) |
| `-p`, `--pod` | *None* | The ID of the pod to stop (defaults to last created pod) |

---

### 6. `terminate`
Deletes a pod and releases all associated resources. If `<pod-id>` is omitted, automatically targets the last created pod. Also clears the cached `.last_pod_id` if it matches.

```bash
# Terminate the last created pod
xpush terminate

# Or specify a pod explicitly
xpush terminate <pod-id>
xpush terminate -p <pod-id>
xpush terminate --pod <pod-id>
```

| Argument / Flag | Default | Description |
|---|---|---|
| `pod-id` | *None* | The ID of the pod to terminate (optional positional, defaults to last created pod) |
| `-p`, `--pod` | *None* | The ID of the pod to terminate (defaults to last created pod) |

---

### 7. `gpus`
Retrieves and lists available GPU models, including display names, VRAM sizes, maximum GPU configurations, and hourly pricing. Supports optional regex filtering on GPU ID or Display Name (case-insensitive), as well as `-l` / `--expand` to inspect individual marketplace offerings (with Offer IDs, reliability, download/upload speeds, disk space, and location on Vast.ai).

```bash
# List all GPUs
xpush gpus

# Filter by regex (positional or --regex/-r/--filter flag)
xpush gpus 4090
xpush gpus "A100|H100"
xpush gpus -r "RTX 40\d0"

# Expand individual marketplace offerings on Vast.ai (shows Offer ID, reliability, speeds, etc.)
xpush gpus --provider vast 4090 -l
```

| Argument / Flag | Default | Description |
|---|---|---|
| `filter` | *None* | Optional regex pattern to filter GPUs by ID or Display Name (case-insensitive) |
| `-r`, `--regex`, `--filter` | *None* | Optional regex pattern to filter GPUs by ID or Display Name (case-insensitive) |
| `-l`, `--expand` | `False` | Expand list to show individual marketplace offerings (e.g. for Vast.ai) |

---

### 8. `exec`
Uploads and executes an arbitrary local script on an active instance via SSH. Supports foreground streaming or detached background execution, in-memory environment variable injection, and default instance resolution. Automatically remembers the executed Job ID in `~/.config/xpu_shell/.last_job_id` when detached (`-d`/`--detach`).

```bash
# Execute on the last created instance
xpush exec <script-path> [OPTIONS]

# Specify instance ID explicitly
xpush exec <instance-id> <script-path> [OPTIONS]
xpush exec -p <instance-id> <script-path> [OPTIONS]
```

| Argument / Flag | Default | Description |
|---|---|---|
| `script-path` | *Required* | Path to the local script to run (or 2nd positional if instance ID is given first) |
| `pod-id` | *None* | Optional target instance ID if passed as the first positional argument |
| `-p`, `--pod` | *None* | Target instance ID (defaults to last created instance) |
| `-e`, `--env` | *None* | Environment variable to inject into the remote process in-memory (`KEY=VALUE` or `KEY` to inherit value from local environment). Can accept multiple variables or be repeated. |
| `--env-file`, `--env_file` | *None* | Path to local `.env` file to inject into the remote process in-memory without persisting credentials to remote disk. Can be specified multiple times. |
| `--script-args` | `""` | String arguments to pass to the script |
| `-d`, `--detach` | `False` | Run script in background without waiting / streaming |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |
| `--no-wait-for-setup` | `False` | Do not wait for container disk setup to complete |
| `--ssh-timeout` | `180` | Max seconds to wait for SSH and setup readiness |
| `-v`, `--verbose` | `False` | Show detailed job information and connection progress |

---

### 9. `run`
Executes an arbitrary command line directly (binary + args) on an active instance via SSH. Supports foreground streaming or detached background execution, in-memory environment variable injection, and default instance resolution. Automatically remembers the executed Job ID in `~/.config/xpu_shell/.last_job_id` when detached (`-d`/`--detach`).


```bash
# Run command on the last created pod
xpush run python3 -c "print('hello')"
xpush run nvidia-smi

# Pass arguments and options to the remote command
xpush run python train.py --epochs 10 --batch-size 32

# Run via remote shell (enables wildcards, pipes, redirections, and command chaining)
xpush run -s mv '/workspace/temp/co*' /workspace/
xpush run --shell "cat /workspace/data.jsonl | grep ERROR > /workspace/errors.log"

# Run detached in background on a specific pod
xpush run -p <pod-id> -d python train.py
```

| Argument / Flag | Default | Description |
|---|---|---|
| `cmd` | *Required* | Command line to execute directly on the remote pod (binary + args) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `-s`, `--shell` | `False` | Execute command within a remote shell (enables wildcards, pipes, redirections) |
| `-d`, `--detach` | `False` | Run command in background without waiting / streaming |
| `-e`, `--env` | *None* | Environment variable to inject into the remote process in-memory (`KEY=VALUE` or `KEY` to inherit value from local environment). Can accept multiple variables or be repeated. |
| `--env-file`, `--env_file` | *None* | Path to local `.env` file to inject into the remote process in-memory without persisting credentials to remote disk. Can be specified multiple times. |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |
| `--no-wait-for-setup` | `False` | Do not wait for container disk setup to complete |
| `--ssh-timeout` | `180` | Max seconds to wait for SSH and setup readiness |
| `-v`, `--verbose` | `False` | Show detailed job information and connection progress |

---

### 10. `ps`
Lists remote processes and background jobs managed by `xpush` on the pod, including Job ID, PID, running/completed/failed status, start time, duration, and log file path. If `<pod-id>` is omitted, automatically targets the last created pod.

```bash
# List jobs on the last created pod
xpush ps

# Or specify a pod explicitly
xpush ps <pod-id>
xpush ps -p <pod-id>
xpush ps --pod <pod-id>
```

| Argument / Flag | Default | Description |
|---|---|---|
| `pod-id` | *None* | Target pod ID (optional positional, defaults to last created pod) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |

---

### 11. `logs`
Inspects remote execution logs with full display (`cat`), tailing the last N lines, or live streaming (`-f`). If `-p`/`--pod` or `<pod-id>` is omitted, automatically targets the last created pod. If `-j`/`--job` or `<job-id>` is omitted, automatically targets the last executed job.

```bash
# Follow logs on the last executed job on the default pod
xpush logs -f

# View full logs of a specific job on the default pod
xpush logs -j <job-id>
xpush logs <job-id>

# Show last 100 lines for a specific pod and job
xpush logs -p <pod-id> -j <job-id> -n 100
xpush logs -p <pod-id> -j <job-id> -f
```

| Argument / Flag | Default | Description |
|---|---|---|
| `-j`, `--job` | *None* | Target Job ID or PID (defaults to last executed job ID) |
| `job-id` | *None* | Target Job ID or PID (optional positional; defaults to last executed job ID) |
| `pod-id` | *None* | Target pod ID (optional positional, defaults to last created pod) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `-n`, `--tail` | *None* | Number of lines to display from end of log |
| `-f`, `--follow` | `False` | Follow log output in real-time |
| `-v`, `--verbose` | `False` | Show detailed job information |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |

---

### 12. `kill`
Terminates a remote job and its entire process group. By default, sends `SIGTERM` first, monitors process termination, and escalates to `SIGKILL` if the job has not exited within `--timeout` seconds. If `-p`/`--pod` or `<pod-id>` is omitted, automatically targets the last created pod. If `-j`/`--job` or `<job-id>` is omitted, automatically targets the last executed job.

```bash
# Kill the last executed job on the last created pod
xpush kill

# Kill a specific job on the default pod
xpush kill -j <job-id-or-pid> [OPTIONS]
xpush kill <job-id-or-pid> [OPTIONS]

# Specify pod ID and job ID explicitly
xpush kill -p <pod-id> -j <job-id-or-pid> [OPTIONS]
```

| Argument / Flag | Default | Description |
|---|---|---|
| `-j`, `--job` | *None* | Target Job ID or PID to kill (defaults to last executed job ID) |
| `job-id-or-pid` | *None* | Target Job ID or PID to kill (optional positional, defaults to last executed job ID) |
| `pod-id` | *None* | Target pod ID (optional positional if specified before target job/PID) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `-s`, `--signal` | `SIGTERM` | Initial signal to send (e.g. `SIGTERM`, `SIGKILL`) |
| `-t`, `--timeout` | `30.0` | Timeout in seconds to wait before escalating from SIGTERM to SIGKILL |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |

---

### 13. `cp`
Copies files or directories between the local host and an active instance using `scp` or `rsync`. Supports automatic SSH port and key detection, directory recursion (`-r`), attribute preservation (`-P`), and remote path resolution using `:` or `<pod-id>:`.

Use `xpush rsync` or `xpush cp --rsync` for high-speed incremental synchronization, on-the-wire compression (`-z`), delta-transfers, and exclusion rules (`--exclude`).

Remote paths are distinguished by a colon (`:`):
* `:/remote/path` — Targets the path on the default pod (or the pod specified by `-p`/`--pod`).
* `<pod_id>:/remote/path` — Targets the path on a specific pod ID.
* Local paths contain no colon.

```bash
# High-speed directory synchronization via rsync (archive mode, compressed, incremental):
xpush rsync ./src/ :/workspace/src/

# Sync with deletion and exclusions:
xpush rsync --delete --exclude '*.pyc' ./data/ :/workspace/data/

# Or use --rsync with cp:
xpush cp -r --rsync ./checkpoints/ :/workspace/checkpoints/

# Copy local file to the default pod's /workspace via SCP:
xpush cp myfile.tar.gz :/workspace/

# Copy a file from a specific pod to the current local directory:
xpush cp <pod-id>:/workspace/results.csv ./

# Recursively copy a remote directory to local via SCP:
xpush cp -r :/workspace/checkpoints/ ./checkpoints/

# Copy matching files using remote wildcards (quote to prevent local expansion)
xpush cp ':/workspace/temp/co*' ./
```

| Argument / Flag | Default | Description |
|---|---|---|
| `paths` | *Required* | Source and destination paths (e.g. `local.txt :/workspace/` or `:/workspace/data.csv ./`) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod if not specified in path prefix) |
| `-r`, `-R`, `--recursive` | `False` | Recursively copy entire directories |
| `--rsync`, `--sync` | `False` | Use rsync over SSH instead of SCP (`cp` command) |
| `-a`, `--archive` | `True` (for `rsync`) | Archive mode; equals `-rlptgoD` |
| `-z`, `--compress` | `True` | Compress file data during transfer (rsync mode) |
| `--delete` | `False` | Delete extraneous files from destination (rsync mode) |
| `--exclude` | *None* | Exclude files matching pattern (rsync mode, can be repeated) |
| `-n`, `--dry-run` | `False` | Perform a trial run with no changes made (rsync mode) |
| `-P`, `--preserve` | `False` | Preserves modification times, access times, and modes from original file |
| `-q`, `--quiet` | `False` | Quiet mode: disables progress meter and non-fatal messages |
| `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file (e.g. `/dev/null`, or `system`) |

---

### 14. `proxy`

Manage long-lived auth-injecting proxies and SSH reverse tunnels for XPU instances. Protects sensitive API keys and tokens from untrusted remote GPU hosts by keeping secrets on your local machine and dynamically signing requests in-flight.

```bash
xpush proxy <start|stop|status|list> [OPTIONS]
```

| Argument / Flag | Default | Description |
|---|---|---|
| `proxy_action` | *Required* | Action to perform (`start`, `stop`, `status`, `list`) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `--remote-port` | `8080` | Port on the remote instance for the reverse tunnel |
| `--allow-write` | *None* | Semicolon-separated bucket or path patterns permitted for write operations (e.g. `s3://my-bucket/checkpoints/*`) |
| `-i`, `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file |
| `-v`, `--verbose` | `False` | Show detailed proxy and connection progress |

When an auth proxy is active for a pod:
* `xpush run` and `xpush exec` automatically inject the redirected endpoints (`HF_ENDPOINT`, `AWS_ENDPOINT_URL`, etc.).
* `/etc/profile.d/xpu_proxy.sh` is automatically maintained on the pod for interactive SSH sessions.
* The proxy daemon cleanly stops when `xpush stop`, `xpush terminate`, or `xpush proxy stop` is executed.

---

### 15. `tunnel`

Manage long-lived SSH port-forwarding tunnels (`-L` local-to-VM and `-R` VM-to-local) for XPU instances as supervised background daemons.

```bash
xpush tunnel <start|stop|status|list> [OPTIONS]
```

| Argument / Flag | Default | Description |
|---|---|---|
| `tunnel_action` | *Required* | Action to perform (`start`, `stop`, `status`, `list`) |
| `-p`, `--pod` | *None* | Target pod ID (defaults to last created pod) |
| `-d`, `--direction` | `local` | Tunnel direction: `local` (`-L`, workstation -> VM) or `remote` (`-R`, VM -> workstation) |
| `-l`, `--local-port` | *None* | Port on the local workstation |
| `-r`, `--remote-port` | *None* | Port on the remote VM |
| `-L`, `--forward-local` | *None* | SSH local-to-remote spec (`LOCAL_PORT:REMOTE_PORT` or `LOCAL_PORT:HOST:REMOTE_PORT`) |
| `-R`, `--forward-remote` | *None* | SSH remote-to-local spec (`REMOTE_PORT:LOCAL_PORT` or `REMOTE_PORT:HOST:LOCAL_PORT`) |
| `--bind-address` | `127.0.0.1` | Bind address for the listening side of the tunnel |
| `-i`, `--ssh-private-key-path` | *None* | Path to private SSH key (auto-detected if omitted) |
| `--ssh-config` | *None* (or `$RUNPOD_SSH_CONFIG`) | Path to custom SSH config file |
| `-v`, `--verbose` | `False` | Show detailed tunnel and connection progress |

* Multiple concurrent tunnels can be active on the same pod.
* Active tunnels are automatically stopped when `xpush stop`, `xpush terminate`, or `xpush tunnel stop` is executed.

---

### Examples

### Launch on RunPod (default)
```bash
xpush create
# The newly created instance ID is automatically remembered!
```

### Launch on Vast.ai
```bash
# Search available GPU offers and pricing on Vast.ai:
xpush gpus --provider vast -r 4090

# Auto-rent the cheapest available RTX 4090 offer on Vast.ai:
xpush create --provider vast --gpu-type 4090

# Or rent a specific Vast.ai offer ID directly:
xpush create --provider vast --offer-id 1234567
```

### Launch on AWS (EC2)
```bash
# Browse available GPU instance types and On-Demand pricing in your region:
xpush gpus --provider aws -e A10G

# Launch an EC2 GPU instance (auto-selects Deep Learning AMI, SSH key, and security group):
xpush create --provider aws --gpu-type A10G --name my-ec2-worker

# Or specify an exact EC2 instance type and Spot pricing:
xpush create --provider aws --instance-type g5.xlarge --region us-west-2 --spot
```

### Launch on Google Cloud (GCP)
```bash
# Browse available GPU accelerators in your zone:
xpush gpus --provider gcp --zone us-central1-a

# Launch a GCE GPU VM (auto-configures SSH firewall rule & Deep Learning VM image):
xpush create --provider gcp --gpu-type L4 --zone us-central1-a --name my-gcp-vm

# Or launch a Spot A100 VM with an explicit machine type:
xpush create --provider gcp --machine-type a2-highgpu-1g --gpu-type A100 --spot
```

### Launch using a Template or Image
```bash
# Search for templates on any provider
xpush --provider vast templates pytorch
xpush --provider runpod templates pytorch

# Create instance from template
xpush create --template "template:c21f8a" --gpu-type 4090

# Create instance from container image
xpush --provider vast create --template "image:pytorch/pytorch:latest" --gpu-type 4090
```

### Launch attaching a Network Volume and Python requirements
```bash
xpush create --volume-id "vol-abc123xyz" --requirements-path requirements.txt
```

### Run commands or scripts with in-memory secrets and monitor jobs
```bash
# Execute a command directly in the background with in-memory credentials:
# (Works seamlessly on both RunPod and Vast.ai!)
xpush run -d -e R2_TOKEN R2_ACCESS_KEY_ID python train.py --epochs 50

# Or upload and run a local script
xpush exec -d ./train.py

# Check process status on default instance
xpush ps

# Follow logs in real-time (automatically targets the last job ID on default instance)
xpush logs -f

# Or view logs for a specific job explicitly
xpush logs -j job-1788613220-1817e4 -f

# Terminate gracefully (automatically targets the last job ID, or specify with -j)
xpush kill
```

### Secure Untrusted Hosts with Auth Proxy
```bash
# Start an auth-injecting proxy for the active pod (keeps HF, AWS, R2, WandB keys local):
xpush proxy start --allow-write "s3://my-bucket/checkpoints/*"

# Any run or exec command automatically uses the secure endpoints with zero keys on the remote host:
xpush run python train.py --model meta-llama/Llama-3-8B

# Check status of the active proxy tunnel:
xpush proxy status

# When finished or when the pod is stopped, the proxy is cleanly torn down:
xpush proxy stop
```

### Port Forwarding with SSH Tunnels
```bash
# Forward local workstation port 8888 to remote VM port 8888 (-L):
xpush tunnel start -L 8888:8888

# Forward remote VM port 8080 to a service running on local port 3000 (-R):
xpush tunnel start -R 8080:3000

# Check active tunnels for the current pod or across all pods:
xpush tunnel status
xpush tunnel list

# Stop a specific tunnel or all tunnels for the pod:
xpush tunnel stop -R 8080:3000
xpush tunnel stop
```

### Fully customized creation
```bash
xpush create \
  --image-name "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-ubuntu22.04" \
  --gpu-type "NVIDIA RTX A6000" \
  --gpu-count 2 \
  --env-file secrets.env \
  --pip-packages torchinfo matplotlib
```

### Running inside a Bubblewrap Sandbox or Container
When running inside unprivileged user namespaces or Bubblewrap sandboxes, host system files under `/etc/ssh/ssh_config.d/` can trigger OpenSSH `Bad owner or permissions` errors. You can bypass them either globally:

```bash
export RUNPOD_SSH_CONFIG="/dev/null"
xpush exec ./train.py
```

Or per-command using `--ssh-config`:

```bash
xpush exec ./train.py --ssh-config /dev/null
```

