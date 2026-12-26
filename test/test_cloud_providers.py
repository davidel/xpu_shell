import argparse
import datetime
import json
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

import xpu_shell.cli as cli
import xpu_shell.cli_utils as cli_utils
import xpu_shell.state as state
from xpu_shell.providers import (
    get_provider,
    parse_instance_identifier,
    resolve_provider
)
from xpu_shell.providers.aws_provider import AWSProvider, infer_aws_ssh_user, normalize_aws_status
from xpu_shell.providers.base import Instance
from xpu_shell.providers.gcp_provider import GCPProvider, infer_gcp_ssh_user, normalize_gcp_status
import xpu_shell.ssh_runner as ssh_runner


class TestCloudProviderRouting:

  def test_get_provider_aliases(self):
    assert isinstance(get_provider("aws"), AWSProvider)
    assert isinstance(get_provider("ec2"), AWSProvider)
    assert isinstance(get_provider("gcp"), GCPProvider)
    assert isinstance(get_provider("gce"), GCPProvider)
    assert isinstance(get_provider("google"), GCPProvider)

  def test_parse_instance_identifier(self):
    assert parse_instance_identifier("aws:i-0123456789abcdef0") == ("aws", "i-0123456789abcdef0")
    assert parse_instance_identifier("gcp:my-gpu-vm") == ("gcp", "my-gpu-vm")

  def test_resolve_provider_heuristics(self):
    prov = resolve_provider(instance_id="i-0123456789abcdef0")
    assert prov.name == "aws"

    aws_args = argparse.Namespace(instance_type="g5.xlarge")
    assert resolve_provider(args=aws_args).name == "aws"

    gcp_args = argparse.Namespace(zone="us-central1-a", project="my-proj")
    assert resolve_provider(args=gcp_args).name == "gcp"


class TestAWSProvider:

  def test_status_and_ssh_user_helpers(self):
    assert normalize_aws_status("running") == "RUNNING"
    assert normalize_aws_status("pending") == "INITIALIZING"
    assert normalize_aws_status("stopped") == "STOPPED"
    assert normalize_aws_status("terminated") == "TERMINATED"

    assert infer_aws_ssh_user("Deep Learning AMI Ubuntu 22.04") == "ubuntu"
    assert infer_aws_ssh_user("amzn2-ami-ecs-gpu") == "ec2-user"
    assert infer_aws_ssh_user("debian-12-amd64") == "admin"

  def test_list_and_get_instance(self):
    mock_ec2 = MagicMock()
    mock_paginator = MagicMock()
    mock_paginator.paginate.return_value = [{
        "Reservations": [{
            "Instances": [{
                "InstanceId": "i-0abc123456789def0",
                "InstanceType": "g5.xlarge",
                "State": {"Name": "running"},
                "PublicIpAddress": "54.1.2.3",
                "ImageId": "ami-123",
                "LaunchTime": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
                "Tags": [
                    {"Key": "Name", "Value": "train-node"},
                    {"Key": "xpu-shell:ssh-user", "Value": "ubuntu"},
                    {"Key": "xpu-shell:gpu-name", "Value": "NVIDIA A10G"},
                    {"Key": "xpu-shell:gpu-count", "Value": "1"},
                ]
            }]
        }]
    }]
    mock_ec2.get_paginator.return_value = mock_paginator
    mock_ec2.describe_instances.return_value = {
        "Reservations": [{
            "Instances": [{
                "InstanceId": "i-0abc123456789def0",
                "InstanceType": "g5.xlarge",
                "State": {"Name": "running"},
                "PublicIpAddress": "54.1.2.3",
                "Tags": [{"Key": "xpu-shell:ssh-user", "Value": "ubuntu"}]
            }]
        }]
    }
    mock_ec2.describe_instance_types.return_value = {
        "InstanceTypes": [{
            "InstanceType": "g5.xlarge",
            "VCpuInfo": {"DefaultVCpus": 4},
            "MemoryInfo": {"SizeInMiB": 16384},
            "GpuInfo": {"Gpus": [{"Manufacturer": "NVIDIA", "Name": "A10G", "Count": 1}]}
        }]
    }

    prov = AWSProvider(region="us-east-1")
    with patch.object(prov, "_get_ec2_client", return_value=mock_ec2):
      items = prov.list_instances()
      assert len(items) == 1
      assert items[0].id.startswith("xpu-")
      assert items[0].raw["provider_instance_id"] == "i-0abc123456789def0"
      assert items[0].ssh_host == "54.1.2.3"
      assert items[0].ssh_port == 22
      assert items[0].ssh_user == "ubuntu"
      assert items[0].gpu_name == "NVIDIA A10G"

      one = prov.get_instance(items[0].id)
      assert one.id == items[0].id
      assert one.gpu_name == "NVIDIA A10G"
      assert one.vcpu_count == 4
      assert one.memory_gb == 16.0

  def test_create_stop_start_terminate(self):
    mock_ec2 = MagicMock()
    mock_ec2.describe_security_groups.return_value = {"SecurityGroups": []}
    mock_ec2.create_security_group.return_value = {"GroupId": "sg-999"}
    mock_ec2.describe_key_pairs.side_effect = Exception("NotFound")
    mock_ec2.describe_images.return_value = {
        "Images": [{"ImageId": "ami-ubuntu-dl", "Name": "Deep Learning AMI Ubuntu 22.04", "CreationDate": "2026-01-01"}]
    }
    mock_ec2.describe_instance_types.return_value = {
        "InstanceTypes": [{
            "InstanceType": "g5.xlarge",
            "GpuInfo": {"Gpus": [{"Manufacturer": "NVIDIA", "Name": "A10G", "Count": 1}]}
        }]
    }
    mock_ec2.run_instances.return_value = {
        "Instances": [{
            "InstanceId": "i-0new12345678",
            "InstanceType": "g5.xlarge",
            "State": {"Name": "pending"},
            "ImageId": "ami-ubuntu-dl",
            "Tags": [
                {"Key": "Name", "Value": "worker-1"},
                {"Key": "xpu-shell:ssh-user", "Value": "ubuntu"},
                {"Key": "xpu-shell:gpu-name", "Value": "NVIDIA A10G"},
            ]
        }]
    }
    mock_ec2.describe_instances.return_value = {
        "Reservations": [{
            "Instances": [{
                "InstanceId": "i-0new12345678",
                "InstanceType": "g5.xlarge",
                "State": {"Name": "running"},
                "Tags": [{"Key": "xpu-shell:ssh-user", "Value": "ubuntu"}]
            }]
        }]
    }

    prov = AWSProvider(region="us-east-1")
    with patch.object(prov, "_get_ec2_client", return_value=mock_ec2):
      inst = prov.create_instance(
          name="worker-1",
          instance_type="g5.xlarge",
          disk_gb=100,
          env={"FOO": "bar"},
          ssh_public_key="ssh-ed25519 AAAA test@host",
          spot=True
      )
      assert inst.id.startswith("xpu-")
      assert inst.raw["provider_instance_id"] == "i-0new12345678"
      assert inst.ssh_user == "ubuntu"
      assert inst.status == "INITIALIZING"

      call_kwargs = mock_ec2.run_instances.call_args.kwargs
      assert call_kwargs["InstanceType"] == "g5.xlarge"
      assert call_kwargs["SecurityGroupIds"] == ["sg-999"]
      assert call_kwargs["InstanceMarketOptions"] == {"MarketType": "spot"}
      assert "UserData" in call_kwargs
      assert call_kwargs["BlockDeviceMappings"][0]["Ebs"]["VolumeSize"] == 100

      prov.stop_instance(inst.id)
      mock_ec2.stop_instances.assert_called_once_with(InstanceIds=["i-0new12345678"])

      prov.start_instance(inst.id)
      mock_ec2.start_instances.assert_called_once_with(InstanceIds=["i-0new12345678"])

      prov.terminate_instance(inst.id)
      mock_ec2.terminate_instances.assert_called_once_with(InstanceIds=["i-0new12345678"])

  def test_list_gpus_with_pricing(self):
    mock_ec2 = MagicMock()
    mock_paginator = MagicMock()
    mock_paginator.paginate.return_value = [{
        "InstanceTypes": [{
            "InstanceType": "g5.xlarge",
            "VCpuInfo": {"DefaultVCpus": 4},
            "MemoryInfo": {"SizeInMiB": 16384},
            "GpuInfo": {"Gpus": [{"Manufacturer": "NVIDIA", "Name": "A10G", "Count": 1, "MemoryInfo": {"SizeInMiB": 24576}}]}
        }]
    }]
    mock_ec2.get_paginator.return_value = mock_paginator

    mock_pricing = MagicMock()
    mock_pricing.get_products.return_value = {
        "PriceList": [json.dumps({
            "terms": {
                "OnDemand": {
                    "t1": {
                        "priceDimensions": {
                            "d1": {"pricePerUnit": {"USD": "1.006"}}
                        }
                    }
                }
            }
        })]
    }

    prov = AWSProvider(region="us-east-1")
    with patch.object(prov, "_get_ec2_client", return_value=mock_ec2), \
         patch.object(prov, "_get_pricing_client", return_value=mock_pricing):
      expanded = prov.list_gpus(filter_pattern="A10G", expand=True)
      assert len(expanded) == 1
      assert expanded[0]["id"] == "g5.xlarge"
      assert expanded[0]["dph_total"] == 1.006
      assert expanded[0]["gpu_ram"] == 24

      grouped = prov.list_gpus(filter_pattern="A10G", expand=False)
      assert len(grouped) == 1
      assert grouped[0]["displayName"] == "NVIDIA A10G"
      assert grouped[0]["minPrice"] == 1.006


def _make_fake_gcp_modules():
  fake_compute = types.ModuleType("google.cloud.compute_v1")
  fake_auth = types.ModuleType("google.auth")
  fake_auth.default = MagicMock(return_value=(MagicMock(), "my-gcp-project"))
  fake_billing = types.ModuleType("google.cloud.billing_v1")

  class _SimpleObj:
    def __init__(self, **kwargs):
      for k, v in kwargs.items():
        setattr(self, k, v)

  fake_compute.Items = _SimpleObj
  fake_compute.Allowed = _SimpleObj
  fake_compute.Firewall = _SimpleObj
  fake_compute.AttachedDiskInitializeParams = _SimpleObj
  fake_compute.AttachedDisk = _SimpleObj
  fake_compute.AccessConfig = _SimpleObj
  fake_compute.NetworkInterface = _SimpleObj
  fake_compute.Metadata = _SimpleObj
  fake_compute.Tags = _SimpleObj
  fake_compute.Scheduling = _SimpleObj
  fake_compute.AcceleratorConfig = _SimpleObj
  fake_compute.Instance = _SimpleObj

  fake_compute.InstancesClient = MagicMock()
  fake_compute.FirewallsClient = MagicMock()
  fake_compute.AcceleratorTypesClient = MagicMock()
  fake_compute.ImagesClient = MagicMock()
  fake_billing.CloudCatalogClient = MagicMock()

  fake_google = types.ModuleType("google")
  fake_google_cloud = types.ModuleType("google.cloud")
  fake_google.auth = fake_auth
  fake_google.cloud = fake_google_cloud
  fake_google_cloud.compute_v1 = fake_compute
  fake_google_cloud.billing_v1 = fake_billing

  return {
      "google": fake_google,
      "google.auth": fake_auth,
      "google.cloud": fake_google_cloud,
      "google.cloud.compute_v1": fake_compute,
      "google.cloud.billing_v1": fake_billing,
  }, fake_compute, fake_billing


class TestGCPProvider:

  def test_status_and_ssh_user_helpers(self):
    assert normalize_gcp_status("RUNNING") == "RUNNING"
    assert normalize_gcp_status("STAGING") == "INITIALIZING"
    assert normalize_gcp_status("SUSPENDED") == "STOPPED"
    assert normalize_gcp_status("TERMINATED") == "TERMINATED"

    assert infer_gcp_ssh_user("projects/deeplearning-platform-release/global/images/family/common-cu121-ubuntu-2204") == "ubuntu"
    assert infer_gcp_ssh_user("projects/debian-cloud/global/images/family/debian-12") == "debian"

  def test_list_get_create_lifecycle(self):
    modules, fake_compute, fake_billing = _make_fake_gcp_modules()

    fake_inst = MagicMock()
    fake_inst.id = 999
    fake_inst.name = "gcp-gpu-1"
    fake_inst.zone = "https://www.googleapis.com/compute/v1/projects/my-gcp-project/zones/us-central1-a"
    fake_inst.status = "RUNNING"
    fake_inst.machine_type = "zones/us-central1-a/machineTypes/n1-standard-4"
    fake_inst.labels = {"managed-by": "xpu-shell"}
    fake_inst.metadata = MagicMock(items=[
        MagicMock(key="xpu-shell-ssh-user", value="ubuntu"),
        MagicMock(key="xpu-shell-image", value="ubuntu-2204"),
    ])
    fake_inst.network_interfaces = [
        MagicMock(access_configs=[MagicMock(nat_i_p="34.56.78.90")], network_i_p="10.0.0.2")
    ]
    fake_inst.guest_accelerators = [
        MagicMock(accelerator_type="zones/us-central1-a/acceleratorTypes/nvidia-tesla-t4", accelerator_count=1)
    ]

    inst_client = fake_compute.InstancesClient.return_value
    inst_client.aggregated_list.return_value = [
        ("zones/us-central1-a", MagicMock(instances=[fake_inst]))
    ]
    inst_client.get.return_value = fake_inst
    inst_client.insert.return_value = MagicMock(result=MagicMock())
    inst_client.stop.return_value = MagicMock(result=MagicMock())
    inst_client.start.return_value = MagicMock(result=MagicMock())
    inst_client.delete.return_value = MagicMock(result=MagicMock())

    fw_client = fake_compute.FirewallsClient.return_value
    fw_client.get.side_effect = Exception("Not found")
    fw_client.insert.return_value = MagicMock(result=MagicMock())

    acc_client = fake_compute.AcceleratorTypesClient.return_value
    acc_client.list.return_value = [
        MagicMock(name="nvidia-tesla-t4", description="NVIDIA Tesla T4")
    ]
    acc_client.list.return_value[0].name = "nvidia-tesla-t4"

    with patch.dict(sys.modules, modules):
      prov = GCPProvider(project="my-gcp-project", zone="us-central1-a")
      listed = prov.list_instances()
      assert len(listed) == 1
      assert listed[0].id.startswith("xpu-")
      assert listed[0].raw["provider_instance_id"] == "gcp-gpu-1"
      assert listed[0].ssh_host == "34.56.78.90"
      assert listed[0].ssh_user == "ubuntu"
      assert listed[0].gpu_name == "nvidia-tesla-t4"

      created = prov.create_instance(
          name="gcp-gpu-1",
          gpu_name="T4",
          ssh_public_key="ssh-ed25519 AAAA test@host",
          env={"MY_VAR": "1"},
          spot=True
      )
      assert created.id == listed[0].id
      assert fw_client.insert.called
      inserted_res = inst_client.insert.call_args.kwargs["instance_resource"]
      assert inserted_res.scheduling.on_host_maintenance == "TERMINATE"
      assert inserted_res.scheduling.provisioning_model == "SPOT"
      assert len(inserted_res.guest_accelerators) == 1

      prov.stop_instance(created.id)
      inst_client.stop.assert_called_once()
      prov.start_instance(created.id)
      inst_client.start.assert_called_once()
      prov.terminate_instance(created.id)
      inst_client.delete.assert_called_once()

  def test_list_gpus_with_billing_catalog(self):
    modules, fake_compute, fake_billing = _make_fake_gcp_modules()

    acc_obj = MagicMock(description="NVIDIA L4")
    acc_obj.name = "nvidia-l4"
    fake_compute.AcceleratorTypesClient.return_value.list.return_value = [acc_obj]

    sku = MagicMock()
    sku.category = MagicMock(resource_family="Compute", resource_group="GPU", usage_type="OnDemand")
    sku.service_regions = ["us-central1"]
    sku.description = "Nvidia L4 GPU running in Americas"
    tier = MagicMock(unit_price=MagicMock(units=0, nanos=700000000))
    sku.pricing_info = [MagicMock(pricing_expression=MagicMock(tiered_rates=[tier]))]
    fake_billing.CloudCatalogClient.return_value.list_skus.return_value = [sku]

    with patch.dict(sys.modules, modules):
      prov = GCPProvider(project="my-gcp-project", zone="us-central1-a")
      offers = prov.list_gpus(expand=True)
      assert len(offers) == 1
      assert offers[0]["id"] == "nvidia-l4"
      assert offers[0]["gpu_ram"] == 24
      assert offers[0]["dph_total"] == pytest.approx(0.7)


class TestSSHUserPropagation:

  def test_ssh_runner_uses_ssh_user(self):
    cmd = ssh_runner.build_ssh_cmd("1.2.3.4", 22, "ls", ssh_user="ubuntu")
    assert "ubuntu@1.2.3.4" in cmd

    scp_cmd = ssh_runner.build_scp_cmd("/tmp/a", "/tmp/b", "1.2.3.4", 22, ssh_user="ec2-user")
    assert "ec2-user@1.2.3.4:/tmp/b" in scp_cmd

  @patch("xpu_shell.commands.jobs.find_ssh_private_key", return_value=None)
  @patch("xpu_shell.commands.jobs.execute_remote_command")
  def test_cli_run_passes_non_root_ssh_user(self, mock_exec_cmd, mock_find_key):
    mock_exec_cmd.return_value = {"job_id": "job-1", "pid": "10", "exit_code": 0}
    fake_prov = MagicMock()
    fake_prov.name = "aws"
    fake_prov.get_instance.return_value = Instance(
        id="i-0123456789abcdef0",
        name="aws-vm",
        provider="aws",
        status="RUNNING",
        ssh_host="54.1.2.3",
        ssh_port=22,
        ssh_user="ubuntu",
    )
    cli_utils._SSH_USER_CACHE.clear()

    with patch("xpu_shell.cli.resolve_provider", return_value=fake_prov), \
         patch("xpu_shell.cli_utils.resolve_provider", return_value=fake_prov), \
         patch.object(sys, "argv", ["cli.py", "run", "-p", "i-0123456789abcdef0", "nvidia-smi"]):
      cli.main()

    assert mock_exec_cmd.call_args.kwargs["ssh_user"] == "ubuntu"

  @patch("subprocess.run")
  @patch("xpu_shell.commands.files.find_ssh_private_key", return_value=None)
  def test_cli_cp_uses_non_root_ssh_user(self, mock_find_key, mock_subproc):
    mock_subproc.return_value = MagicMock(returncode=0)
    fake_prov = MagicMock()
    fake_prov.name = "gcp"
    fake_prov.get_instance.return_value = Instance(
        id="my-vm",
        name="my-vm",
        provider="gcp",
        status="RUNNING",
        ssh_host="34.56.78.90",
        ssh_port=22,
        ssh_user="debian",
    )

    with patch("xpu_shell.cli.resolve_provider", return_value=fake_prov), \
         patch("xpu_shell.commands.files.resolve_provider", return_value=fake_prov), \
         patch.object(sys, "argv", ["cli.py", "cp", "/tmp/local.txt", "my-vm:/tmp/remote.txt"]):
      cli.main()

    called_cmd = mock_subproc.call_args.args[0]
    assert "debian@34.56.78.90:/tmp/remote.txt" in called_cmd


class TestCrossRegionInstanceContext:

  def test_aws_remembers_instance_region_across_commands(self):
    ec2_west = MagicMock()
    ec2_west.describe_security_groups.return_value = {"SecurityGroups": [{"GroupId": "sg-1"}]}
    ec2_west.describe_images.return_value = {
        "Images": [{"ImageId": "ami-west", "Name": "Deep Learning AMI Ubuntu 22.04", "CreationDate": "2026-01-01"}]
    }
    ec2_west.describe_instance_types.return_value = {
        "InstanceTypes": [{"InstanceType": "g5.xlarge", "GpuInfo": {"Gpus": [{"Manufacturer": "NVIDIA", "Name": "A10G", "Count": 1}]}}]
    }
    ec2_west.run_instances.return_value = {
        "Instances": [{
            "InstanceId": "i-0west12345678",
            "InstanceType": "g5.xlarge",
            "State": {"Name": "running"},
            "PublicIpAddress": "52.1.2.3",
            "Tags": [{"Key": "xpu-shell:ssh-user", "Value": "ubuntu"}]
        }]
    }
    ec2_west.describe_instances.return_value = {
        "Reservations": [{
            "Instances": [{
                "InstanceId": "i-0west12345678",
                "InstanceType": "g5.xlarge",
                "State": {"Name": "running"},
                "PublicIpAddress": "52.1.2.3",
                "Tags": [{"Key": "xpu-shell:ssh-user", "Value": "ubuntu"}]
            }]
        }]
    }

    ec2_east = MagicMock()
    ec2_east.describe_instances.return_value = {"Reservations": []}

    def client_factory(region=None, profile=None):
      return ec2_west if region == "us-west-2" else ec2_east

    prov_create = AWSProvider(region="us-west-2")
    with patch.object(prov_create, "_get_ec2_client", side_effect=client_factory):
      inst = prov_create.create_instance(name="west-vm", instance_type="g5.xlarge")
      assert inst.id.startswith("xpu-")
      assert inst.raw["provider_instance_id"] == "i-0west12345678"

    # resolve_provider using only the xpu_id restores AWSProvider(region='us-west-2')
    resolved = resolve_provider(instance_id=inst.id)
    assert resolved.name == "aws"
    assert resolved._explicit_region == "us-west-2"

    # Subsequent command with no explicit --region checks saved region (us-west-2) first
    prov_default = AWSProvider()
    with patch.object(prov_default, "_get_ec2_client", side_effect=client_factory):
      fetched = prov_default.get_instance(inst.id)
      assert fetched.id == inst.id
      assert fetched.ssh_host == "52.1.2.3"
      assert ec2_west.describe_instances.called
      assert not ec2_east.describe_instances.called

    # Even if another region is explicitly active, it still finds the xpu_id in us-west-2
    prov_other = AWSProvider(region="us-east-1")
    with patch.object(prov_other, "_get_ec2_client", side_effect=client_factory):
      fetched2 = prov_other.get_instance(inst.id)
      assert fetched2.ssh_host == "52.1.2.3"

  def test_aws_falls_back_to_region_scan_when_uncached(self):
    ec2_eu = MagicMock()
    ec2_eu.describe_instances.return_value = {
        "Reservations": [{
            "Instances": [{
                "InstanceId": "i-0eu999888777",
                "InstanceType": "g5.xlarge",
                "State": {"Name": "running"},
                "PublicIpAddress": "18.1.2.3",
                "Tags": [{"Key": "xpu-shell:ssh-user", "Value": "ubuntu"}]
            }]
        }]
    }
    ec2_east = MagicMock()
    ec2_east.describe_instances.return_value = {"Reservations": []}
    ec2_east.describe_regions.return_value = {
        "Regions": [{"RegionName": "us-east-1"}, {"RegionName": "eu-west-1"}]
    }

    def client_factory(region=None, profile=None):
      return ec2_eu if region == "eu-west-1" else ec2_east

    prov = AWSProvider(region="us-east-1")
    with patch.object(prov, "_get_ec2_client", side_effect=client_factory):
      fetched = prov.get_instance("i-0eu999888777")
      assert fetched.ssh_host == "18.1.2.3"
      assert ec2_eu.describe_instances.called


class TestInstanceStack:

  def test_stack_push_promote_and_pop_on_terminate(self):
    state.save_last_pod_id("xpu-first")
    state.save_last_pod_id("xpu-second")
    state.save_last_pod_id("xpu-third")
    assert state.get_last_pod_id() == "xpu-third"

    # Explicitly specifying xpu-first in another command promotes it to top of stack
    args = argparse.Namespace(pod="xpu-first", pod_id=None)
    assert state.resolve_pod_id(args) == "xpu-first"
    assert state.get_last_pod_id() == "xpu-first"

    # Terminating top of stack pops it, making xpu-third the new top
    state.clear_last_pod_id_if_match("xpu-first")
    assert state.get_last_pod_id() == "xpu-third"

    # Terminating non-top removes it cleanly, keeping xpu-third on top
    state.clear_last_pod_id_if_match("xpu-second")
    assert state.get_last_pod_id() == "xpu-third"

    # Terminating last remaining item clears the stack
    state.clear_last_pod_id_if_match("xpu-third")
    assert state.get_last_pod_id() is None


class TestCloudProxyEndpoints:

  def test_aws_ec2_endpoint_override_appends_region(self, monkeypatch):
    mock_session = MagicMock()
    mock_boto3 = types.SimpleNamespace(Session=MagicMock(return_value=mock_session))
    monkeypatch.setenv("AWS_ENDPOINT_URL_EC2", "http://127.0.0.1:9400/ec2")

    prov = AWSProvider(region="us-west-2")
    with patch("xpu_shell.providers.aws_provider._import_boto3", return_value=mock_boto3):
      prov._get_ec2_client()
    mock_session.client.assert_called_with(
      "ec2",
      region_name="us-west-2",
      endpoint_url="http://127.0.0.1:9400/ec2/us-west-2",
    )

    # Already region-suffixed URL is preserved as-is.
    monkeypatch.setenv("AWS_ENDPOINT_URL_EC2", "http://127.0.0.1:9400/ec2/eu-central-1")
    with patch("xpu_shell.providers.aws_provider._import_boto3", return_value=mock_boto3):
      prov._get_ec2_client(region="eu-central-1")
    mock_session.client.assert_called_with(
      "ec2",
      region_name="eu-central-1",
      endpoint_url="http://127.0.0.1:9400/ec2/eu-central-1",
    )

  def test_gcp_compute_and_billing_endpoint_overrides(self, monkeypatch):
    pytest.importorskip("google.auth.credentials")
    import google.auth.credentials

    prov = GCPProvider(project="my-proj", zone="us-central1-a")
    mock_client_cls = MagicMock()
    monkeypatch.setenv("GCE_ENDPOINT", "http://127.0.0.1:9400/gce")
    prov._get_compute_client(mock_client_cls)
    assert mock_client_cls.call_count == 1
    kwargs = mock_client_cls.call_args.kwargs
    assert isinstance(kwargs["credentials"], google.auth.credentials.AnonymousCredentials)
    assert kwargs["client_options"] == {"api_endpoint": "http://127.0.0.1:9400/gce"}

    mock_billing_v1 = types.SimpleNamespace(CloudCatalogClient=MagicMock())
    monkeypatch.setenv("GCP_BILLING_ENDPOINT", "http://127.0.0.1:9400/gcp-billing")
    prov._get_billing_client(mock_billing_v1)
    assert mock_billing_v1.CloudCatalogClient.call_count == 1
    b_kwargs = mock_billing_v1.CloudCatalogClient.call_args.kwargs
    assert isinstance(b_kwargs["credentials"], google.auth.credentials.AnonymousCredentials)
    assert b_kwargs["client_options"] == {"api_endpoint": "http://127.0.0.1:9400/gcp-billing"}
    assert b_kwargs["transport"] == "rest"



