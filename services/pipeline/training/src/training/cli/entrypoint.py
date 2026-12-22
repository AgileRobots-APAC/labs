from __future__ import annotations

import os

import httpx

from training.adapters.commands import SubprocessCommandRunner
from training.adapters.local_doctor import LocalDoctorHost
from training.adapters.operator_token import load_operator_token
from training.cli import build_parser, execute, is_local_doctor
from training.cli.client import HttpTrainingClient, TrainingApiError


def main() -> None:
    args = build_parser().parse_args()
    try:
        if is_local_doctor(args):
            execute(args, doctor_environment=LocalDoctorHost(SubprocessCommandRunner()), environ=os.environ)
            return
        try:
            token = load_operator_token(os.environ, required=False)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with httpx.Client(base_url=args.url, timeout=30, headers=headers) as http_client:
            execute(args, client=HttpTrainingClient(http_client), environ=os.environ)
    except TrainingApiError as error:
        raise SystemExit(str(error)) from None
