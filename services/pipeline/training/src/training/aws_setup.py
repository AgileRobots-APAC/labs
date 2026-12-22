"""Fill the IAM templates and print the deployment settings from one values file (.env)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

PLACEHOLDER = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
EXECUTION_ROLE = "BATCH_EXECUTION_ROLE_NAME"
# aws_batch config key -> .env name
BATCH_SETTINGS = {
    "job_queue": "TRAINING_AWS_BATCH_JOB_QUEUE",
    "job_definition_prefix": "TRAINING_AWS_BATCH_JOB_DEFINITION_PREFIX",
}
SECRET_SETTINGS = {
    "hf_token_secret_arn": "TRAINING_AWS_BATCH_HF_TOKEN_SECRET_ARN",
}
STORAGE_SETTINGS = {
    "private_bucket": "TRAINING_S3_PRIVATE_BUCKET",
    "private_runs_prefix": "TRAINING_S3_PRIVATE_RUNS_PREFIX",
    "private_launch_prefix": "TRAINING_S3_PRIVATE_LAUNCH_PREFIX",
    "published_bucket": "TRAINING_S3_PUBLISHED_BUCKET",
    "published_prefix": "TRAINING_S3_PUBLISHED_PREFIX",
}
OPTIONAL = frozenset({EXECUTION_ROLE, *SECRET_SETTINGS.values()})
EXECUTION_ROLE_FILE_PREFIX = "batch-execution-role-"


class SetupValuesError(ValueError):
    def __init__(self, names: Sequence[str], reason: str) -> None:
        self.names = sorted(set(names))
        super().__init__(f"{reason}: {', '.join(self.names)}")


def _value(values: Mapping[str, str], name: str) -> str:
    # The example's <...> text counts as unset, so a copied but unedited .env never reaches IAM
    value = values.get(name, "").strip()
    return "" if value.startswith("<") else value


def _require(values: Mapping[str, str], names: Sequence[str]) -> None:
    missing = [name for name in names if not _value(values, name)]
    if missing:
        raise SetupValuesError(missing, "unset or still the example value in .env")


def _placeholders(node: object) -> set[str]:
    return set(PLACEHOLDER.findall(json.dumps(node)))


def _fill(node: object, values: Mapping[str, str]) -> object:
    if isinstance(node, str):
        return PLACEHOLDER.sub(lambda match: _value(values, match.group(1)), node)
    if isinstance(node, list):
        return [_fill(item, values) for item in node]
    if isinstance(node, dict):
        return {key: _fill(item, values) for key, item in node.items()}
    return node


def render_policies(templates: Mapping[str, str], values: Mapping[str, str]) -> dict[str, str]:
    """Return each template filled in, without the optional statements and role files whose value is empty."""
    skipped = {name for name in OPTIONAL if not _value(values, name)}
    if EXECUTION_ROLE in skipped and set(SECRET_SETTINGS.values()) - skipped:
        raise SetupValuesError([EXECUTION_ROLE], "a secret ARN is set, so set the execution role that reads it")
    documents = {
        name: json.loads(text)
        for name, text in templates.items()
        if not (EXECUTION_ROLE in skipped and name.startswith(EXECUTION_ROLE_FILE_PREFIX))
    }
    for name, document in documents.items():
        dropped = _placeholders(document) & skipped
        document["Statement"] = [
            statement for statement in document["Statement"] if not _placeholders(statement) & skipped
        ]
        if not document["Statement"]:
            # IAM rejects an empty policy, and only at paste time
            raise SetupValuesError(sorted(dropped), f"{name} would keep no statement, so set")
    _require(values, sorted(set().union(*map(_placeholders, documents.values()))))
    return {name: json.dumps(_fill(document, values), indent=2) + "\n" for name, document in documents.items()}


def _settings(values: Mapping[str, str], names: Mapping[str, str]) -> dict[str, str]:
    return {key: _value(values, name) for key, name in names.items()}


def _role_arn(values: Mapping[str, str], role_name: str) -> str:
    return f"arn:aws:iam::{_value(values, 'AWS_ACCOUNT_ID')}:role/{_value(values, role_name)}"


def deployment_config(values: Mapping[str, str]) -> str:
    """Return the config_training.yml settings for AWS Batch, minus the image and base models other scripts print."""
    _require(
        values,
        [
            "AWS_REGION",
            "AWS_ACCOUNT_ID",
            "BATCH_JOB_ROLE_NAME",
            "DATASET_BUCKET",
            "DATASET_PREFIX",
            *BATCH_SETTINGS.values(),
            *STORAGE_SETTINGS.values(),
        ],
    )
    aws_batch: dict[str, Any] = {
        **_settings(values, BATCH_SETTINGS),
        "job_role_arn": _role_arn(values, "BATCH_JOB_ROLE_NAME"),
    }
    if _value(values, EXECUTION_ROLE):
        aws_batch["execution_role_arn"] = _role_arn(values, EXECUTION_ROLE)
    aws_batch |= {key: value for key, value in _settings(values, SECRET_SETTINGS).items() if value}
    aws_batch["storage"] = {
        **_settings(values, STORAGE_SETTINGS),
        "datasets": f"s3:{_value(values, 'DATASET_BUCKET')}/{_value(values, 'DATASET_PREFIX')}",
    }
    document = {"training": {"aws_region": _value(values, "AWS_REGION"), "backends": {"aws_batch": aws_batch}}}
    return yaml.safe_dump(document, sort_keys=False)


def service_profile(values: Mapping[str, str]) -> str:
    """Return the ~/.aws/config profile the training service runs as."""
    _require(
        values,
        ["TRAINING_SERVICE_PROFILE", "AWS_ACCOUNT_ID", "TRAINING_SERVICE_ROLE_NAME", "TRAINING_SERVICE_SOURCE_PROFILE"],
    )
    return (
        f"[profile {_value(values, 'TRAINING_SERVICE_PROFILE')}]\n"
        f"role_arn = {_role_arn(values, 'TRAINING_SERVICE_ROLE_NAME')}\n"
        f"source_profile = {_value(values, 'TRAINING_SERVICE_SOURCE_PROFILE')}\n"
        "role_session_name = training-control-plane\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iam-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    templates = {path.name: path.read_text() for path in sorted(arguments.iam_dir.glob("*.json"))}
    try:
        rendered = render_policies(templates, os.environ)
        config = deployment_config(os.environ)
        profile = service_profile(os.environ)
    except SetupValuesError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    for stale in arguments.out_dir.glob("*.json"):
        stale.unlink()
    for name, text in rendered.items():
        (arguments.out_dir / name).write_text(text)

    print(f"Wrote {len(rendered)} IAM policies to {arguments.out_dir}; paste each into its role (docs/aws-setup.md)\n")
    print("# config_training.yml: merge into training:, then add image and base_models\n" + config)
    print("# ~/.aws/config\n" + profile)
    print(f"# deployment .env\nTRAINING_SERVICE_PROFILE={_value(os.environ, 'TRAINING_SERVICE_PROFILE')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
