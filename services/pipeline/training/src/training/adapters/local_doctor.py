from __future__ import annotations

import csv
import os
from pathlib import Path

from training.adapters.commands import CommandResult, CommandRunner
from training.application.doctor import ProbeResult, RootProbe

_MIN_REPORTED_GPU_MEMORY_MIB = 2 * 1024


class LocalDoctorHost:
    def __init__(
        self,
        runner: CommandRunner,
        gpu_device_ids: tuple[str, ...] | None = None,
        meminfo: Path = Path("/proc/meminfo"),
    ) -> None:
        self._runner = runner
        # Index or UUID, as docker device_ids accept; None means training may use every GPU
        self._gpu_device_ids = gpu_device_ids
        # A container's /proc/meminfo reports the host's RAM, not its own memory limit
        self._meminfo = meminfo

    def docker_access(self) -> ProbeResult:
        return self._probe(["docker", "version", "--format", "{{.Server.Version}}"])

    def gpu_consumers(self) -> ProbeResult:
        inventory = self._runner.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if inventory.returncode != 0:
            return self._command_result(inventory)

        consumers = self._runner.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ]
        )
        if consumers.returncode != 0:
            return self._command_result(consumers)

        try:
            gpu_inventory = self._csv_rows(inventory.stdout, columns=4)
            consumers_by_gpu: dict[str, list[tuple[str, ...]]] = {row[1]: [] for row in gpu_inventory}
            for row in self._csv_rows(consumers.stdout, columns=4):
                # nvidia-smi prints [N/A] when it cannot attribute memory; an unknown consumer may be a large one
                if row[3].isdigit() and int(row[3]) < _MIN_REPORTED_GPU_MEMORY_MIB:
                    continue
                if row[0] not in consumers_by_gpu:
                    raise ValueError(f"consumer references unknown GPU {row[0]}")
                consumers_by_gpu[row[0]].append(row)
            training_gpus = [row for row in gpu_inventory if self._used_for_training(row)]
            evidence = tuple(
                self._format_gpu_status(row, consumers_by_gpu[row[1]], used_for_training=row in training_gpus)
                for row in gpu_inventory
            )
        except (TypeError, ValueError) as error:
            return ProbeResult(ok=False, evidence=(f"unexpected nvidia-smi output: {error}",))
        has_findings = any(consumers_by_gpu[row[1]] for row in training_gpus)
        return ProbeResult(ok=True, evidence=evidence, has_findings=has_findings)

    def _used_for_training(self, inventory: tuple[str, ...]) -> bool:
        index, uuid = inventory[0], inventory[1]
        return self._gpu_device_ids is None or index in self._gpu_device_ids or uuid in self._gpu_device_ids

    def training_containers(self) -> ProbeResult:
        return self._probe(
            [
                "docker",
                "ps",
                "--filter",
                "label=labs.training.job_id",
                "--format",
                "{{.Names}}\t{{.Status}}",
            ]
        )

    def host_memory_mib(self) -> int | None:
        try:
            lines = self._meminfo.read_text().splitlines()
        except OSError:
            return None
        for line in lines:
            name, _, value = line.partition(":")
            if name == "MemTotal" and value.split()[0].isdigit():
                return int(value.split()[0]) // 1024
        return None

    @staticmethod
    def root(path: str) -> RootProbe:
        root = Path(path)
        return RootProbe(
            path=path,
            exists=root.is_dir(),
            readable=os.access(root, os.R_OK),
            writable=os.access(root, os.W_OK),
        )

    def _probe(self, argv: list[str]) -> ProbeResult:
        return self._command_result(self._runner.run(argv))

    @staticmethod
    def _command_result(result: CommandResult) -> ProbeResult:
        output = result.stdout if result.returncode == 0 else result.stderr or result.stdout
        evidence = tuple(line for line in output.splitlines() if line)
        return ProbeResult(ok=result.returncode == 0, evidence=evidence)

    @staticmethod
    def _csv_rows(output: str, *, columns: int) -> tuple[tuple[str, ...], ...]:
        rows = tuple(tuple(value.strip() for value in row) for row in csv.reader(output.splitlines()) if row)
        if any(len(row) != columns for row in rows):
            raise ValueError(f"expected {columns} CSV columns")
        return rows

    @staticmethod
    def _format_gpu_status(
        inventory: tuple[str, ...], consumers: list[tuple[str, ...]], *, used_for_training: bool
    ) -> str:
        gpu_index, _gpu_uuid, free_memory_mib, total_memory_mib = inventory
        label = f"GPU {gpu_index}" if used_for_training else f"GPU {gpu_index} (not used for training)"
        capacity = f"{label}: {int(free_memory_mib) / 1024:.1f}/{int(total_memory_mib) / 1024:.1f} GiB free"
        if not consumers:
            return f"{capacity}; no processes >=2 GiB"
        processes = "; ".join(
            f"PID {pid}, process={process_name}, memory={_gib(memory_mib)}"
            for _gpu_uuid, pid, process_name, memory_mib in consumers
        )
        return f"{capacity}; {processes}"


def _gib(memory_mib: str) -> str:
    return f"{int(memory_mib) / 1024:.1f} GiB" if memory_mib.isdigit() else "unknown"
