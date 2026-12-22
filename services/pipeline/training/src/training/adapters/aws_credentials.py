from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Protocol

import botocore.session  # type: ignore[import-untyped]

from training.application.health import CredentialProbe, CredentialStatus

_STATIC_METHODS = frozenset({"env", "explicit", "shared-credentials-file", "config-file"})
_INSTANCE_METHODS = frozenset({"iam-role", "container-role"})


class StsClient(Protocol):
    def get_caller_identity(self) -> object: ...


def credential_source(method: str, profile: str | None, profiles: Mapping[str, Mapping[str, Any]]) -> tuple[str, bool]:
    """(source kind, whether refreshing it needs a human) for a botocore credential method"""
    if method in _STATIC_METHODS:
        return "static", False
    if method in _INSTANCE_METHODS:
        return "instance-role", False
    if method == "sso":
        return "sso", True
    if method == "assume-role":
        return "assume-role", _source_chain_needs_human(profile, profiles)
    return method, False


def _source_chain_needs_human(profile: str | None, profiles: Mapping[str, Mapping[str, Any]]) -> bool:
    seen: set[str] = set()
    while profile is not None and profile not in seen:
        seen.add(profile)
        config = profiles.get(profile, {})
        if "mfa_serial" in config or any(key.startswith("sso_") for key in config):
            return True
        profile = config.get("source_profile")
    return False


class StsCredentialProbe:
    """Probes the session every AWS client is built from, so it sees the credentials they use"""

    def __init__(self, session: botocore.session.Session, sts: StsClient, now: Callable[[], datetime]) -> None:
        self._session = session
        self._sts = sts
        self._now = now

    def probe(self) -> CredentialStatus:
        try:
            # resolving runs the provider chain, e.g. a credential_process, which can fail on its own
            credentials = self._session.get_credentials()
        except Exception as caught:
            return CredentialStatus(ok=False, source="unresolved", error=_describe(caught), checked_at=self._now())
        if credentials is None:
            return CredentialStatus(
                ok=False,
                source="none",
                error=(
                    "no AWS credentials found: set up TRAINING_SERVICE_PROFILE as in the training README"
                    ' "Train on AWS Batch", then restart the deployment'
                ),
                checked_at=self._now(),
            )
        source, needs_human = credential_source(
            credentials.method, self._session.profile, self._session.full_config.get("profiles", {})
        )
        error = None
        try:
            self._sts.get_caller_identity()
        except Exception as caught:
            error = _describe(caught)
        return CredentialStatus(
            ok=error is None,
            source=source,
            needs_human=needs_human,
            # botocore exposes no public expiry; None for static keys and before the first refresh
            expires_at=getattr(credentials, "_expiry_time", None),
            error=error,
            checked_at=self._now(),
        )


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


class CachedCredentialProbe:
    def __init__(self, probe: CredentialProbe, clock: Callable[[], float], interval_seconds: float = 60) -> None:
        self._probe = probe
        self._clock = clock
        self._interval_seconds = interval_seconds
        self._lock = threading.Lock()
        self._cached: tuple[float, CredentialStatus] | None = None

    def probe(self) -> CredentialStatus:
        # the lock also keeps concurrent /health requests from probing in parallel
        with self._lock:
            now = self._clock()
            if self._cached is None or now - self._cached[0] >= self._interval_seconds:
                self._cached = (now, self._probe.probe())
            return self._cached[1]
