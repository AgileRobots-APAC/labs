from __future__ import annotations

from pathlib import Path

from pipeline_artifacts.refs import parse_ref
from pipeline_artifacts.resolvers import HubResolver, LocalResolver, Resolver, S3Resolver

_RESOLVERS: dict[str, Resolver] = {
    resolver.scheme: resolver
    for resolver in (
        LocalResolver(),
        HubResolver(),
        S3Resolver(),
    )
}


def resolve_artifact(ref: str, root: str | Path) -> str:
    parsed = parse_ref(ref)
    return _resolver(parsed.scheme).resolve(parsed.value, Path(root))


def staged_artifact(ref: str, root: str | Path) -> str | None:
    parsed = parse_ref(ref)
    return _resolver(parsed.scheme).staged(parsed.value, Path(root))


def _resolver(scheme: str) -> Resolver:
    try:
        return _RESOLVERS[scheme]
    except KeyError as error:
        known = ", ".join(repr(item) for item in sorted(_RESOLVERS))
        raise ValueError(f"Unknown checkpoint scheme {scheme!r}; known: {known}") from error
