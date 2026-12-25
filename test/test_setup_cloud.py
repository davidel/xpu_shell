import configparser
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from xpu_shell.setup_cloud import (
    AWS_EC2_POLICY_NAME,
    build_aws_ec2_policy,
    main as setup_main
)


def _ok(stdout="", stderr=""):
  m = MagicMock()
  m.returncode = 0
  m.stdout = stdout
  m.stderr = stderr
  return m


def _err(stderr="NotFound"):
  m = MagicMock()
  m.returncode = 1
  m.stdout = ""
  m.stderr = stderr
  return m


class TestSetupAWS:

  def test_policy_tag_scoped(self):
    pol = build_aws_ec2_policy(tag_scoped=True)
    assert len(pol["Statement"]) == 2
    assert pol["Statement"][1]["Condition"]["StringEquals"]["aws:ResourceTag/managed-by"] == "xpu-shell"

  def test_setup_aws_create_and_idempotent(self, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text("[default]\naws_access_key_id = OLD\naws_secret_access_key = OLDSEC\n")

    user_exists = False

    def fake_run(cmd, capture_output=True, text=True):
      nonlocal user_exists
      if cmd[:3] == ["aws", "sts", "get-caller-identity"]:
        return _ok(json.dumps({"Account": "123456789012"}))
      if cmd[:3] == ["aws", "iam", "get-user"]:
        return _ok("{}") if user_exists else _err("NoSuchEntity")
      if cmd[:3] == ["aws", "iam", "get-policy"]:
        return _ok("{}") if user_exists else _err("NoSuchEntity")
      if cmd[:3] == ["aws", "iam", "create-user"]:
        user_exists = True
        return _ok("{}")
      if cmd[:3] == ["aws", "iam", "create-access-key"]:
        return _ok(json.dumps({"AccessKey": {"AccessKeyId": "AKIA_NEW", "SecretAccessKey": "SEC_NEW"}}))
      if cmd[:3] == ["aws", "ec2", "describe-security-groups"]:
        return _ok(json.dumps({"SecurityGroups": [{"GroupId": "sg-1"}]}))
      if cmd[:3] == ["aws", "service-quotas", "get-service-quota"]:
        return _ok(json.dumps({"Quota": {"Value": 16}}))
      return _ok("{}")

    with patch("shutil.which", return_value="/usr/bin/aws"), \
         patch("subprocess.run", side_effect=fake_run):
      setup_main(["aws", "--name", "xpu-test", "--region", "us-west-2"])

    out = capsys.readouterr().out
    assert "export AWS_PROFILE=xpu-test" in out
    assert "export AWS_REGION=us-west-2" in out

    cp = configparser.ConfigParser()
    cp.read(tmp_path / ".aws" / "credentials")
    assert cp.get("default", "aws_access_key_id") == "OLD"
    assert cp.get("xpu-test", "aws_access_key_id") == "AKIA_NEW"

    # Second run is idempotent and does not call create-access-key again
    calls = []

    def fake_run_idemp(cmd, capture_output=True, text=True):
      calls.append(cmd)
      return fake_run(cmd, capture_output, text)

    with patch("shutil.which", return_value="/usr/bin/aws"), \
         patch("subprocess.run", side_effect=fake_run_idemp):
      setup_main(["aws", "--name", "xpu-test", "--region", "us-west-2"])

    out2 = capsys.readouterr().out
    assert "already exists" in out2
    assert "export AWS_PROFILE=xpu-test" in out2
    assert not any(c[:3] == ["aws", "iam", "create-access-key"] for c in calls)

  def test_setup_aws_force_recreates(self, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
      calls.append(cmd)
      if cmd[:3] == ["aws", "sts", "get-caller-identity"]:
        return _ok(json.dumps({"Account": "123456789012"}))
      if cmd[:3] == ["aws", "iam", "get-user"]:
        return _ok("{}")
      if cmd[:3] == ["aws", "iam", "get-policy"]:
        return _ok("{}")
      if cmd[:3] == ["aws", "iam", "list-policy-versions"]:
        return _ok(json.dumps({"Versions": [{"VersionId": "v1", "IsDefaultVersion": True}]}))
      if cmd[:3] == ["aws", "iam", "list-access-keys"]:
        return _ok(json.dumps({"AccessKeyMetadata": [{"AccessKeyId": "AKIA_OLD"}]}))
      if cmd[:3] == ["aws", "iam", "list-attached-user-policies"]:
        return _ok(json.dumps({"AttachedPolicies": [{"PolicyArn": f"arn:aws:iam::123456789012:policy/{AWS_EC2_POLICY_NAME}"}]}))
      if cmd[:3] == ["aws", "iam", "create-access-key"]:
        return _ok(json.dumps({"AccessKey": {"AccessKeyId": "AKIA_FRESH", "SecretAccessKey": "SEC_FRESH"}}))
      if cmd[:3] == ["aws", "ec2", "describe-security-groups"]:
        return _ok(json.dumps({"SecurityGroups": [{"GroupId": "sg-1"}]}))
      return _ok("{}")

    with patch("shutil.which", return_value="/usr/bin/aws"), \
         patch("subprocess.run", side_effect=fake_run):
      setup_main(["aws", "--name", "xpu-test", "--force"])

    assert any(c[:3] == ["aws", "iam", "delete-user"] for c in calls)
    assert any(c[:3] == ["aws", "iam", "create-user"] for c in calls)
    assert any(c[:3] == ["aws", "iam", "delete-access-key"] for c in calls)


class TestSetupGCP:

  def test_setup_gcp_create_and_idempotent(self, capsys):
    proj_exists = False
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
      nonlocal proj_exists
      calls.append(cmd)
      if cmd[:3] == ["gcloud", "auth", "list"]:
        return _ok(json.dumps([{"account": "user@example.com"}]))
      if cmd[:3] == ["gcloud", "projects", "describe"]:
        return _ok(json.dumps({"lifecycleState": "ACTIVE"})) if proj_exists else _err("NOT_FOUND")
      if cmd[:3] == ["gcloud", "projects", "create"]:
        proj_exists = True
        return _ok("{}")
      if cmd[:4] == ["gcloud", "billing", "accounts", "list"]:
        return _ok(json.dumps([{"name": "billingAccounts/012345-ABCDEF"}]))
      if cmd[:4] == ["gcloud", "compute", "firewall-rules", "describe"]:
        return _ok("{}")
      if cmd[:4] == ["gcloud", "compute", "regions", "describe"]:
        return _ok(json.dumps({"quotas": [{"metric": "GPUS_ALL_REGIONS", "limit": 1}]}))
      return _ok("{}")

    with patch("shutil.which", return_value="/usr/bin/gcloud"), \
         patch("subprocess.run", side_effect=fake_run):
      setup_main(["gcp", "--name", "my-xpu-proj", "--zone", "us-central1-a"])

    out = capsys.readouterr().out
    assert "export GOOGLE_CLOUD_PROJECT=my-xpu-proj" in out
    assert "export GCP_ZONE=us-central1-a" in out
    assert any(c[:4] == ["gcloud", "billing", "projects", "link"] for c in calls)

    # Idempotent rerun does not call projects create
    calls.clear()
    with patch("shutil.which", return_value="/usr/bin/gcloud"), \
         patch("subprocess.run", side_effect=fake_run):
      setup_main(["gcp", "--name", "my-xpu-proj", "--zone", "us-central1-a"])

    out2 = capsys.readouterr().out
    assert "already exists" in out2
    assert not any(c[:3] == ["gcloud", "projects", "create"] for c in calls)

  def test_setup_gcp_service_account_force(self, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XPU_SHELL_CONFIG_DIR", str(tmp_path))
    calls = []

    def fake_run(cmd, capture_output=True, text=True):
      calls.append(cmd)
      if cmd[:3] == ["gcloud", "auth", "list"]:
        return _ok(json.dumps([{"account": "user@example.com"}]))
      if cmd[:3] == ["gcloud", "projects", "describe"]:
        return _ok(json.dumps({"lifecycleState": "ACTIVE"}))
      if cmd[:4] == ["gcloud", "billing", "accounts", "list"]:
        return _ok(json.dumps([{"name": "billingAccounts/012345-ABCDEF"}]))
      if cmd[:4] == ["gcloud", "iam", "service-accounts", "describe"]:
        return _ok("{}")
      if cmd[:4] == ["gcloud", "compute", "firewall-rules", "describe"]:
        return _ok("{}")
      return _ok("{}")

    with patch("shutil.which", return_value="/usr/bin/gcloud"), \
         patch("subprocess.run", side_effect=fake_run):
      setup_main(["gcp", "--name", "my-xpu-proj", "--service-account", "--force"])

    out = capsys.readouterr().out
    assert "export GOOGLE_APPLICATION_CREDENTIALS=" in out
    assert any(c[:4] == ["gcloud", "iam", "service-accounts", "delete"] for c in calls)
    assert any(c[:4] == ["gcloud", "iam", "service-accounts", "create"] for c in calls)
