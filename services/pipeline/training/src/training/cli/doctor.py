from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from training.application.doctor import LocalDoctor, LocalDoctorEnvironment, service_doctor_report
from training.application.health import HealthReport
from training.cli.ports import JsonObject


def run_local_doctor(environment: LocalDoctorEnvironment, environ: Mapping[str, str]) -> JsonObject:
    root_names = ("TRAINING_DATASETS_ROOT", "TRAINING_ARTIFACTS_ROOT")
    missing = [name for name in root_names if not environ.get(name)]
    if missing:
        raise ValueError(f"set {', '.join(missing)}")
    report = LocalDoctor(environment, environ[root_names[0]], environ[root_names[1]]).run()
    return cast(JsonObject, report.model_dump(mode="json"))


def run_service_doctor(health: JsonObject) -> JsonObject:
    report = service_doctor_report(HealthReport.model_validate(health))
    return cast(JsonObject, report.model_dump(mode="json"))
