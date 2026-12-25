from xpu_shell.commands.catalog import cmd_gpus, cmd_templates, register_catalog_parsers
from xpu_shell.commands.files import cmd_cp, is_remote_path, register_file_parsers
from xpu_shell.commands.instances import (
    cmd_create,
    cmd_info,
    cmd_list,
    cmd_stop,
    cmd_terminate,
    cmd_wait,
    register_instance_parsers
)
from xpu_shell.commands.jobs import (
    cmd_exec,
    cmd_kill,
    cmd_logs,
    cmd_ps,
    cmd_run,
    register_job_parsers
)
from xpu_shell.commands.network import cmd_proxy, cmd_tunnel, register_network_parsers
