from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from training.application.doctor import LocalDoctorEnvironment
from training.cli.client import HttpTrainingClient as TrainingClient
from training.cli.doctor import run_local_doctor, run_service_doctor
from training.cli.output import OutputKind, format_doctor, format_progress_csv, format_record, render_result
from training.cli.polling import follow_logs, watch_job
from training.cli.ports import JsonValue
from training.cli.ports import TrainingClient as TrainingClientPort
from training.cli.requests import OVERRIDE_FLAGS, RESOURCE_FLAGS, compact_request

__all__ = [
    "TrainingClient",
    "build_parser",
    "execute",
    "follow_logs",
    "format_doctor",
    "format_progress_csv",
    "format_record",
    "run_local_doctor",
    "watch_job",
]


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print the unmodified HTTP response")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labs-train")
    parser.add_argument("--url", default=os.getenv("TRAINING_URL", "http://localhost:3003"))
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("request", type=Path)
    _add_json_flag(submit)
    for name, backend in (("submit-local", "the local station"), ("submit-s3", "AWS Batch")):
        compact = commands.add_parser(name, help=f"submit a preset file to {backend}")
        compact.add_argument("request", type=Path)
        for field, flag in OVERRIDE_FLAGS.items():
            compact.add_argument(flag, dest=field, help=f"overrides the file's {field}")
        for field, flag in RESOURCE_FLAGS.items():
            compact.add_argument(flag, dest=field, type=int, help=f"overrides the file's resources.{field}")
        compact.add_argument("--smoke", action="store_true", help="capped run of the same file")
        compact.add_argument("--dry-run", action="store_true")
        _add_json_flag(compact)
    list_command = commands.add_parser("list")
    list_command.add_argument("--state")
    list_command.add_argument("--recipe")
    list_command.add_argument("--backend")
    _add_json_flag(list_command)
    get = commands.add_parser("get")
    get.add_argument("job_id")
    _add_json_flag(get)
    watch = commands.add_parser("watch")
    watch.add_argument("job_id")
    watch.add_argument("--interval", type=float, default=2.0)
    _add_json_flag(watch)
    logs = commands.add_parser("logs")
    logs.add_argument("job_id")
    logs.add_argument("--cursor")
    logs.add_argument("--follow", action="store_true")
    logs.add_argument("--interval", type=float, default=2.0)
    _add_json_flag(logs)
    progress = commands.add_parser("progress", help="loss curve points from progress.jsonl")
    progress.add_argument("job_id")
    progress.add_argument("--csv", action="store_true")
    _add_json_flag(progress)
    datasets = commands.add_parser("datasets", help="datasets the service can train on, local and staged on S3")
    _add_json_flag(datasets)
    artifacts = commands.add_parser("artifacts")
    _add_json_flag(artifacts)
    artifact_commands = artifacts.add_subparsers(dest="artifacts_command", required=True)
    artifact_commands.add_parser("refs", help="published outputs, their producing job and who consumes them")
    cancel = commands.add_parser("cancel")
    cancel.add_argument("job_id")
    _add_json_flag(cancel)
    doctor = commands.add_parser("doctor")
    scope = doctor.add_mutually_exclusive_group(required=True)
    scope.add_argument("--local", action="store_true", help="probe this station's Docker, GPUs and roots")
    scope.add_argument("--service", action="store_true", help="control-plane credentials and stale jobs")
    _add_json_flag(doctor)
    _add_model_commands(commands)
    return parser


def _add_model_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models = commands.add_parser("models")
    _add_json_flag(models)
    model_commands = models.add_subparsers(dest="model_command", required=True)
    model_commands.add_parser("list")
    model_status = model_commands.add_parser("status")
    model_status.add_argument("recipe_id")
    model_fetch = model_commands.add_parser("fetch")
    model_fetch.add_argument("recipe_id")


def _request(client: TrainingClientPort, args: argparse.Namespace) -> tuple[JsonValue, OutputKind]:
    if args.command == "submit":
        return client.submit(cast(dict[str, object], json.loads(args.request.read_text()))), OutputKind.RECORD
    if args.command in {"submit-local", "submit-s3"}:
        overrides = {field: getattr(args, field) for field in OVERRIDE_FLAGS}
        resources = {field: getattr(args, field) for field in RESOURCE_FLAGS}
        try:
            request = compact_request(args.request.read_text(), overrides, smoke=args.smoke, resources=resources)
        except ValueError as error:
            raise SystemExit(f"{args.request}: {error}") from error
        submit = client.submit_local if args.command == "submit-local" else client.submit_s3
        return submit(request, dry_run=args.dry_run), OutputKind.RAW if args.dry_run else OutputKind.RECORD
    if args.command == "list":
        return client.list_jobs(args.state, args.recipe, args.backend), OutputKind.RECORDS
    if args.command == "get":
        return client.get_job(args.job_id), OutputKind.RECORD
    if args.command == "logs":
        return client.logs(args.job_id, args.cursor), OutputKind.LOGS
    if args.command == "progress":
        return client.progress(args.job_id), OutputKind.PROGRESS_CSV if args.csv else OutputKind.RAW
    if args.command == "datasets":
        return client.datasets(), OutputKind.DATASETS
    if args.command == "artifacts":
        return client.artifacts(), OutputKind.ARTIFACTS
    if args.command == "cancel":
        return client.cancel(args.job_id), OutputKind.RECORD
    if args.model_command == "list":
        return client.list_models(), OutputKind.RAW
    if args.model_command == "status":
        return client.model_status(args.recipe_id), OutputKind.RAW
    return client.stage_model(args.recipe_id), OutputKind.RAW


def is_local_doctor(args: argparse.Namespace) -> bool:
    return args.command == "doctor" and bool(args.local)


def execute(
    args: argparse.Namespace,
    *,
    client: TrainingClientPort | None = None,
    doctor_environment: LocalDoctorEnvironment | None = None,
    environ: Mapping[str, str],
) -> None:
    if is_local_doctor(args):
        if doctor_environment is None:
            raise ValueError("doctor environment is required")
        try:
            doctor_report = run_local_doctor(doctor_environment, environ)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(*render_result(doctor_report, OutputKind.DOCTOR, as_json=args.json), sep="\n")
        return
    if client is None:
        raise ValueError("training client is required")
    if args.command == "doctor":
        service_report = run_service_doctor(client.health())
        print(*render_result(service_report, OutputKind.DOCTOR, as_json=args.json), sep="\n")
        return
    if args.command == "watch":
        for record in watch_job(client, args.job_id, args.interval):
            print(*render_result(record, OutputKind.RECORD, as_json=args.json), sep="\n")
        return
    if args.command == "logs" and args.follow:
        for line in follow_logs(client, args.job_id, args.cursor, args.interval):
            print(json.dumps(line) if args.json else line)
        return
    result, output_kind = _request(client, args)
    print(*render_result(result, output_kind, as_json=args.json), sep="\n")
