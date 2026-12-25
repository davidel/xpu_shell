import argparse
import configparser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional


AWS_EC2_POLICY_NAME = "XpuShellEC2Policy"
AWS_DEFAULT_REGION = "us-east-1"
GCP_DEFAULT_ZONE = "us-central1-a"


def build_aws_ec2_policy(tag_scoped: bool = False) -> Dict[str, Any]:
  read_and_launch = [
      "ec2:DescribeInstances",
      "ec2:RunInstances",
      "ec2:DescribeInstanceTypes",
      "ec2:DescribeImages",
      "ec2:DescribeSecurityGroups",
      "ec2:CreateSecurityGroup",
      "ec2:AuthorizeSecurityGroupIngress",
      "ec2:DescribeKeyPairs",
      "ec2:ImportKeyPair",
      "ec2:CreateTags",
      "ec2:DescribeRegions",
      "ec2:DescribeSubnets",
      "pricing:GetProducts",
      "servicequotas:GetServiceQuota",
  ]
  lifecycle_actions = [
      "ec2:StopInstances",
      "ec2:StartInstances",
      "ec2:TerminateInstances",
  ]

  statements: List[Dict[str, Any]] = [{
      "Sid": "XpuShellEC2AndPricing",
      "Effect": "Allow",
      "Action": read_and_launch,
      "Resource": "*",
  }]

  if tag_scoped:
    statements.append({
        "Sid": "XpuShellManagedLifecycle",
        "Effect": "Allow",
        "Action": lifecycle_actions,
        "Resource": "*",
        "Condition": {
            "StringEquals": {
                "aws:ResourceTag/managed-by": "xpu-shell"
            }
        }
    })
  else:
    statements[0]["Action"].extend(lifecycle_actions)

  return {
      "Version": "2012-10-17",
      "Statement": statements,
  }


def _run_cli(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
  res = subprocess.run(cmd, capture_output=True, text=True)
  if check and res.returncode != 0:
    err = res.stderr.strip() or res.stdout.strip() or f"Command failed: {' '.join(cmd)}"
    raise RuntimeError(err)
  return res


def _require_binary(name: str, install_hint: str) -> None:
  if not shutil.which(name):
    raise RuntimeError(f"Required CLI '{name}' not found in PATH. {install_hint}")


def _write_aws_profile_files(profile_name: str, access_key_id: str, secret_access_key: str, region: str) -> None:
  aws_dir = Path.home() / ".aws"
  aws_dir.mkdir(parents=True, exist_ok=True)

  creds_path = aws_dir / "credentials"
  creds = configparser.ConfigParser()
  if creds_path.is_file():
    creds.read(creds_path)
  if not creds.has_section(profile_name):
    creds.add_section(profile_name)
  creds.set(profile_name, "aws_access_key_id", access_key_id)
  creds.set(profile_name, "aws_secret_access_key", secret_access_key)
  with creds_path.open("w") as f:
    creds.write(f)
  try:
    os.chmod(creds_path, 0o600)
  except Exception:
    pass

  cfg_path = aws_dir / "config"
  cfg = configparser.ConfigParser()
  if cfg_path.is_file():
    cfg.read(cfg_path)
  section_name = f"profile {profile_name}" if profile_name != "default" else "default"
  if not cfg.has_section(section_name):
    cfg.add_section(section_name)
  cfg.set(section_name, "region", region)
  with cfg_path.open("w") as f:
    cfg.write(f)


def _aws_base_cmd(admin_profile: Optional[str]) -> List[str]:
  cmd = ["aws"]
  if admin_profile:
    cmd.extend(["--profile", admin_profile])
  return cmd


def _ensure_aws_policy(base_cmd: List[str], account_id: str, tag_scoped: bool, force: bool) -> str:
  policy_arn = f"arn:aws:iam::{account_id}:policy/{AWS_EC2_POLICY_NAME}"
  policy_doc = json.dumps(build_aws_ec2_policy(tag_scoped=tag_scoped))

  check = _run_cli(base_cmd + ["iam", "get-policy", "--policy-arn", policy_arn], check=False)
  if check.returncode == 0:
    if force:
      versions_res = _run_cli(base_cmd + ["iam", "list-policy-versions", "--policy-arn", policy_arn, "--output", "json"], check=False)
      if versions_res.returncode == 0:
        versions = json.loads(versions_res.stdout).get("Versions") or []
        for v in versions:
          if not v.get("IsDefaultVersion"):
            _run_cli(base_cmd + ["iam", "delete-policy-version", "--policy-arn", policy_arn, "--version-id", v["VersionId"]], check=False)
      _run_cli(base_cmd + ["iam", "create-policy-version", "--policy-arn", policy_arn, "--policy-document", policy_doc, "--set-as-default"])
    return policy_arn

  _run_cli(base_cmd + [
      "iam", "create-policy",
      "--policy-name", AWS_EC2_POLICY_NAME,
      "--policy-document", policy_doc,
      "--description", "Least-privilege EC2 and Pricing permissions for xpu-shell",
  ])
  return policy_arn


def _delete_aws_user(base_cmd: List[str], user_name: str) -> None:
  keys_res = _run_cli(base_cmd + ["iam", "list-access-keys", "--user-name", user_name, "--output", "json"], check=False)
  if keys_res.returncode == 0:
    for meta in json.loads(keys_res.stdout).get("AccessKeyMetadata") or []:
      _run_cli(base_cmd + ["iam", "delete-access-key", "--user-name", user_name, "--access-key-id", meta["AccessKeyId"]], check=False)

  pols_res = _run_cli(base_cmd + ["iam", "list-attached-user-policies", "--user-name", user_name, "--output", "json"], check=False)
  if pols_res.returncode == 0:
    for p in json.loads(pols_res.stdout).get("AttachedPolicies") or []:
      _run_cli(base_cmd + ["iam", "detach-user-policy", "--user-name", user_name, "--policy-arn", p["PolicyArn"]], check=False)

  _run_cli(base_cmd + ["iam", "delete-user", "--user-name", user_name])


def _ensure_aws_security_group(base_cmd: List[str], region: str) -> None:
  sg_check = _run_cli(base_cmd + [
      "ec2", "describe-security-groups",
      "--region", region,
      "--filters", "Name=group-name,Values=xpu-shell-ssh",
      "--output", "json"
  ], check=False)
  if sg_check.returncode == 0 and (json.loads(sg_check.stdout).get("SecurityGroups") or []):
    return

  create_res = _run_cli(base_cmd + [
      "ec2", "create-security-group",
      "--region", region,
      "--group-name", "xpu-shell-ssh",
      "--description", "Allow SSH access for xpu-shell managed instances",
      "--output", "json"
  ], check=False)
  if create_res.returncode == 0:
    sg_id = json.loads(create_res.stdout).get("GroupId")
    if sg_id:
      _run_cli(base_cmd + [
          "ec2", "authorize-security-group-ingress",
          "--region", region,
          "--group-id", sg_id,
          "--protocol", "tcp",
          "--port", "22",
          "--cidr", "0.0.0.0/0"
      ], check=False)


def _check_aws_gpu_quota(base_cmd: List[str], region: str) -> Optional[float]:
  res = _run_cli(base_cmd + [
      "service-quotas", "get-service-quota",
      "--region", region,
      "--service-code", "ec2",
      "--quota-code", "L-DB2E81BA",
      "--output", "json"
  ], check=False)
  if res.returncode == 0:
    try:
      return float(json.loads(res.stdout)["Quota"]["Value"])
    except Exception:
      pass
  return None


def setup_aws(
    name: str = "xpu-shell",
    region: str = AWS_DEFAULT_REGION,
    admin_profile: Optional[str] = None,
    tag_scoped: bool = False,
    force: bool = False
) -> None:
  _require_binary("aws", "Install the AWS CLI and run 'aws configure' or 'aws sso login' first.")
  base_cmd = _aws_base_cmd(admin_profile)

  ident_res = _run_cli(base_cmd + ["sts", "get-caller-identity", "--output", "json"])
  account_id = json.loads(ident_res.stdout)["Account"]

  user_check = _run_cli(base_cmd + ["iam", "get-user", "--user-name", name], check=False)
  user_exists = user_check.returncode == 0

  policy_arn = _ensure_aws_policy(base_cmd, account_id, tag_scoped=tag_scoped, force=force)

  if user_exists and not force:
    _run_cli(base_cmd + ["iam", "attach-user-policy", "--user-name", name, "--policy-arn", policy_arn], check=False)
    _ensure_aws_security_group(base_cmd, region)
    print(f"AWS IAM user '{name}' already exists (use --force to recreate).")
  else:
    if user_exists and force:
      print(f"Recreating AWS IAM user '{name}' (--force)...")
      _delete_aws_user(base_cmd, name)
    else:
      print(f"Creating AWS IAM user '{name}'...")

    _run_cli(base_cmd + ["iam", "create-user", "--user-name", name])
    _run_cli(base_cmd + ["iam", "attach-user-policy", "--user-name", name, "--policy-arn", policy_arn])
    key_res = _run_cli(base_cmd + ["iam", "create-access-key", "--user-name", name, "--output", "json"])
    ak = json.loads(key_res.stdout)["AccessKey"]
    _write_aws_profile_files(name, ak["AccessKeyId"], ak["SecretAccessKey"], region)
    _ensure_aws_security_group(base_cmd, region)
    print(f"Wrote AWS profile '{name}' to ~/.aws/credentials and ~/.aws/config.")

  quota = _check_aws_gpu_quota(base_cmd, region)
  if quota is not None:
    print(f"EC2 On-Demand G/VT vCPU quota in {region}: {int(quota)}")
    if quota <= 0:
      print("Warning: GPU vCPU quota is 0. Request an increase in AWS Service Quotas before launching GPU instances.")

  print("\nAdd these exports to your shell:")
  print(f"export AWS_PROFILE={name}")
  print(f"export AWS_REGION={region}")


def _zone_to_region(zone: str) -> str:
  parts = zone.split("-")
  return f"{parts[0]}-{parts[1]}" if len(parts) >= 2 else zone


def _resolve_gcp_billing_account(explicit_billing: Optional[str]) -> Optional[str]:
  if explicit_billing:
    return explicit_billing
  res = _run_cli(["gcloud", "billing", "accounts", "list", "--filter=open=true", "--format=json"], check=False)
  if res.returncode == 0:
    try:
      accounts = json.loads(res.stdout)
      if accounts:
        raw_name = accounts[0].get("name") or ""
        return raw_name.split("/")[-1]
    except Exception:
      pass
  return None


def _ensure_gcp_service_account(project: str, sa_name: str, force: bool) -> Path:
  sa_email = f"{sa_name}@{project}.iam.gserviceaccount.com"
  cfg_dir = Path(os.environ.get("XPU_SHELL_CONFIG_DIR") or (Path.home() / ".config" / "xpu_shell"))
  key_path = cfg_dir / f"{project}-gcp-key.json"

  sa_check = _run_cli(["gcloud", "iam", "service-accounts", "describe", sa_email, "--project", project], check=False)
  sa_exists = sa_check.returncode == 0

  if sa_exists and force:
    print(f"Recreating GCP service account '{sa_email}' (--force)...")
    _run_cli(["gcloud", "iam", "service-accounts", "delete", sa_email, "--project", project, "--quiet"])
    sa_exists = False

  if not sa_exists:
    _run_cli([
        "gcloud", "iam", "service-accounts", "create", sa_name,
        "--project", project,
        "--display-name", "xpu-shell Compute Runner"
    ])

  for role in ("roles/compute.instanceAdmin.v1", "roles/compute.securityAdmin"):
    _run_cli([
        "gcloud", "projects", "add-iam-policy-binding", project,
        "--member", f"serviceAccount:{sa_email}",
        "--role", role,
        "--quiet"
    ])

  if force or not key_path.is_file():
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
      key_path.unlink()
    _run_cli([
        "gcloud", "iam", "service-accounts", "keys", "create", str(key_path),
        "--iam-account", sa_email,
        "--project", project
    ])
    print(f"Wrote service account key to {key_path}")

  return key_path


def _ensure_gcp_firewall(project: str, force: bool) -> None:
  rule_name = "xpu-shell-allow-ssh"
  fw_check = _run_cli(["gcloud", "compute", "firewall-rules", "describe", rule_name, "--project", project], check=False)
  if fw_check.returncode == 0:
    if not force:
      return
    _run_cli(["gcloud", "compute", "firewall-rules", "delete", rule_name, "--project", project, "--quiet"], check=False)

  _run_cli([
      "gcloud", "compute", "firewall-rules", "create", rule_name,
      "--project", project,
      "--allow", "tcp:22",
      "--source-ranges", "0.0.0.0/0",
      "--target-tags", rule_name,
      "--description", "Allow SSH access for xpu-shell managed VMs"
  ], check=False)


def _check_gcp_gpu_quota(project: str, region: str) -> Optional[float]:
  res = _run_cli(["gcloud", "compute", "regions", "describe", region, "--project", project, "--format=json"], check=False)
  if res.returncode == 0:
    try:
      quotas = json.loads(res.stdout).get("quotas") or []
      for q in quotas:
        if q.get("metric") == "GPUS_ALL_REGIONS":
          return float(q.get("limit", 0))
    except Exception:
      pass
  return None


def setup_gcp(
    name: str = "xpu-shell",
    zone: str = GCP_DEFAULT_ZONE,
    billing_account: Optional[str] = None,
    service_account: bool = False,
    force: bool = False
) -> None:
  _require_binary("gcloud", "Install the Google Cloud CLI (gcloud) and run 'gcloud auth login' first.")

  auth_res = _run_cli(["gcloud", "auth", "list", "--filter=status:ACTIVE", "--format=json"])
  active = json.loads(auth_res.stdout)
  if not active:
    raise RuntimeError("No active gcloud login found. Run 'gcloud auth login' first.")

  proj_check = _run_cli(["gcloud", "projects", "describe", name, "--format=json"], check=False)
  if proj_check.returncode == 0:
    proj_info = json.loads(proj_check.stdout)
    if proj_info.get("lifecycleState") == "DELETE_REQUESTED":
      raise RuntimeError(
          f"GCP project '{name}' is currently pending deletion and cannot be reused. "
          "Choose a different --name."
      )
    print(f"GCP project '{name}' already exists.")
  else:
    print(f"Creating GCP project '{name}'...")
    _run_cli(["gcloud", "projects", "create", name, "--name", name])

  billing_id = _resolve_gcp_billing_account(billing_account)
  if billing_id:
    _run_cli(["gcloud", "billing", "projects", "link", name, "--billing-account", billing_id])
  else:
    print("Warning: No open billing account found/specified; link billing in GCP Console if APIs fail to enable.", file=sys.stderr)

  print(f"Ensuring Compute Engine and Cloud Billing APIs are enabled on '{name}'...")
  _run_cli(["gcloud", "services", "enable", "compute.googleapis.com", "cloudbilling.googleapis.com", "--project", name])

  _ensure_gcp_firewall(name, force=force)

  key_path = None
  if service_account:
    key_path = _ensure_gcp_service_account(name, f"{name}-sa", force=force)
  else:
    _run_cli(["gcloud", "auth", "application-default", "set-quota-project", name], check=False)

  region = _zone_to_region(zone)
  gpu_quota = _check_gcp_gpu_quota(name, region)
  if gpu_quota is not None:
    print(f"GCP GPUS_ALL_REGIONS quota in {region}: {int(gpu_quota)}")
    if gpu_quota <= 0:
      print(
          f"Warning: GPU quota is 0. Request GPU quota in GCP Console: "
          f"https://console.cloud.google.com/iam-admin/quotas?project={name}"
      )

  print("\nAdd these exports to your shell:")
  print(f"export GOOGLE_CLOUD_PROJECT={name}")
  print(f"export GCP_ZONE={zone}")
  if key_path:
    print(f"export GOOGLE_APPLICATION_CREDENTIALS={key_path}")
  else:
    print("# (Ensure ADC is logged in: gcloud auth application-default login)")


def main(raw_args: Optional[List[str]] = None) -> None:
  parser = argparse.ArgumentParser(
      prog="xpush_setup",
      description="Bootstrap an isolated AWS IAM user or GCP project for xpu-shell."
  )
  subparsers = parser.add_subparsers(dest="provider", required=True, help="Cloud provider to configure")

  aws_p = subparsers.add_parser("aws", help="Create or verify an AWS IAM user & profile for xpu-shell")
  aws_p.add_argument("--name", default="xpu-shell", help="IAM user and ~/.aws/credentials profile name (default: %(default)s)")
  aws_p.add_argument("--region", default=AWS_DEFAULT_REGION, help="Default AWS region (default: %(default)s)")
  aws_p.add_argument("--admin-profile", dest="admin_profile", default=None, help="Admin AWS CLI profile to run IAM setup with")
  aws_p.add_argument("--tag-scoped", dest="tag_scoped", action="store_true", default=False, help="Restrict stop/start/terminate to instances tagged managed-by=xpu-shell")
  aws_p.add_argument("--force", action="store_true", default=False, help="Delete and recreate the IAM user, keys, and profile")

  gcp_p = subparsers.add_parser("gcp", help="Create or verify a GCP project, APIs, and credentials for xpu-shell")
  gcp_p.add_argument("--name", default="xpu-shell", help="GCP project ID (default: %(default)s)")
  gcp_p.add_argument("--zone", default=GCP_DEFAULT_ZONE, help="Default GCP compute zone (default: %(default)s)")
  gcp_p.add_argument("--billing-account", dest="billing_account", default=None, help="GCP billing account ID to link (auto-detected if omitted)")
  gcp_p.add_argument("--service-account", dest="service_account", action="store_true", default=False, help="Create a dedicated service account and JSON key")
  gcp_p.add_argument("--force", action="store_true", default=False, help="Recreate service account/key and firewall rule")

  args = parser.parse_args(raw_args)
  try:
    if args.provider == "aws":
      setup_aws(
          name=args.name,
          region=args.region,
          admin_profile=args.admin_profile,
          tag_scoped=args.tag_scoped,
          force=args.force
      )
    elif args.provider == "gcp":
      setup_gcp(
          name=args.name,
          zone=args.zone,
          billing_account=args.billing_account,
          service_account=args.service_account,
          force=args.force
      )
  except Exception as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
  main()
