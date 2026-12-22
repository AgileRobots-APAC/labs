from __future__ import annotations

from datetime import UTC, datetime

import botocore.session
import pytest

from training.adapters.aws_credentials import CachedCredentialProbe, StsCredentialProbe, credential_source
from training.application.health import CredentialStatus

NOW = datetime(2026, 9, 23, 12, tzinfo=UTC)
PROFILES = {
    "default": {"aws_access_key_id": "AKIAEXAMPLE", "aws_secret_access_key": "secret"},
    "service": {"role_arn": "arn:aws:iam::123456789012:role/service", "source_profile": "default"},
    "service-mfa": {
        "role_arn": "arn:aws:iam::123456789012:role/service",
        "source_profile": "default",
        "mfa_serial": "x",
    },
    "sso-user": {"sso_session": "corp", "sso_account_id": "123456789012"},
    "service-via-sso": {"role_arn": "arn:aws:iam::123456789012:role/service", "source_profile": "sso-user"},
}


@pytest.mark.parametrize(
    ("method", "profile", "expected"),
    [
        ("env", None, ("static", False)),
        ("shared-credentials-file", "default", ("static", False)),
        ("assume-role", "service", ("assume-role", False)),
        ("assume-role", "service-mfa", ("assume-role", True)),
        ("assume-role", "service-via-sso", ("assume-role", True)),
        ("sso", "sso-user", ("sso", True)),
        ("iam-role", None, ("instance-role", False)),
        ("custom-process", "default", ("custom-process", False)),
    ],
)
def test_credential_source_names_the_kind_and_whether_refresh_needs_a_human(method, profile, expected) -> None:
    assert credential_source(method, profile, PROFILES) == expected


@pytest.fixture
def expired_snapshot(monkeypatch, tmp_path) -> botocore.session.Session:
    """The 2026-09-23 incident: an `export-credentials` snapshot whose session has ended"""
    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "token")
    monkeypatch.setenv("AWS_CREDENTIAL_EXPIRATION", "2026-09-23T09:00:00Z")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")
    return botocore.session.Session()


def test_an_expired_snapshot_fails_the_probe_with_its_source_expiry_and_error(expired_snapshot) -> None:
    probe = StsCredentialProbe(expired_snapshot, expired_snapshot.create_client("sts"), lambda: NOW)

    status = probe.probe()

    assert (status.ok, status.source, status.needs_human) == (False, "static", False)
    assert status.expires_at == datetime(2026, 9, 23, 9, tzinfo=UTC)
    assert "expired" in status.error
    assert status.checked_at == NOW


class RecordingSts:
    def __init__(self) -> None:
        self.calls = 0

    def get_caller_identity(self) -> dict[str, str]:
        self.calls += 1
        return {"Arn": "arn:aws:sts::123456789012:assumed-role/service/control-plane"}


def test_a_working_identity_passes_the_probe(expired_snapshot, monkeypatch) -> None:
    monkeypatch.delenv("AWS_CREDENTIAL_EXPIRATION")
    monkeypatch.delenv("AWS_SESSION_TOKEN")
    sts = RecordingSts()

    status = StsCredentialProbe(botocore.session.Session(), sts, lambda: NOW).probe()

    assert (status.ok, status.source, status.error) == (True, "static", None)
    assert sts.calls == 1


class CountingProbe:
    def __init__(self) -> None:
        self.calls = 0

    def probe(self) -> CredentialStatus:
        self.calls += 1
        return CredentialStatus(ok=True, source="static", checked_at=NOW)


def test_the_probe_runs_at_most_once_per_interval() -> None:
    clock = iter([0.0, 30.0, 59.9, 60.0, 61.0])
    inner = CountingProbe()
    probe = CachedCredentialProbe(inner, lambda: next(clock), interval_seconds=60)

    for _ in range(5):
        probe.probe()

    assert inner.calls == 2


class UnresolvableSession:
    def get_credentials(self) -> object:
        raise RuntimeError("Error when retrieving credentials from custom-process: exit status 1")


def test_credentials_that_fail_to_resolve_fail_the_probe_naming_the_error() -> None:
    sts = RecordingSts()

    status = StsCredentialProbe(UnresolvableSession(), sts, lambda: NOW).probe()

    assert (status.ok, status.source) == (False, "unresolved")
    assert status.error == "RuntimeError: Error when retrieving credentials from custom-process: exit status 1"
    assert sts.calls == 0


class CredentiallessSession:
    def get_credentials(self) -> None:
        return None


def test_missing_credentials_fail_the_probe_naming_the_env_setting() -> None:
    sts = RecordingSts()

    status = StsCredentialProbe(CredentiallessSession(), sts, lambda: NOW).probe()

    assert (status.ok, status.source) == (False, "none")
    assert status.error == (
        'no AWS credentials found: set up TRAINING_SERVICE_PROFILE as in the training README "Train on AWS Batch",'
        " then restart the deployment"
    )
    assert sts.calls == 0
