from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, field_validator

from pipeline_artifacts.manifest import (
    ArtifactKind,
    CheckpointManifest,
    DatasetManifest,
    Sha256Digest,
    manifest_digest,
)

_PIN_SEPARATOR = "@sha256:"
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ArtifactRef:
    scheme: str
    value: str


def parse_ref(ref: str) -> ArtifactRef:
    scheme, separator, value = ref.partition(":")
    if not separator:
        return ArtifactRef(scheme="local", value=ref)
    if not scheme or not value:
        raise ValueError(f"invalid artifact ref {ref!r}; expected scheme:value")
    return ArtifactRef(scheme=scheme, value=value)


class CompactRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ArtifactKind
    uri: str
    # None only for legacy {scheme}:{value} records written before manifests existed
    manifest_digest: Sha256Digest | None = None

    @field_validator("uri")
    @classmethod
    def _plain_uri(cls, uri: str) -> str:
        if _PIN_SEPARATOR in uri:
            raise ValueError(f"uri {uri!r} carries a digest; pass it as manifest_digest")
        parse_ref(uri)
        return uri

    @classmethod
    def for_manifest(cls, uri: str, manifest: DatasetManifest | CheckpointManifest) -> CompactRef:
        return cls(kind=manifest.kind, uri=uri, manifest_digest=manifest_digest(manifest))

    @classmethod
    def parse(cls, text: str, kind: ArtifactKind) -> CompactRef:
        # rpartition on the full separator, because hub uris use "@" for their subdirectory
        uri, separator, hex_digest = text.rpartition(_PIN_SEPARATOR)
        if not separator:
            return cls(kind=kind, uri=text)
        if not uri or _SHA256_HEX.fullmatch(hex_digest) is None:
            raise ValueError(f"invalid pinned ref {text!r}; expected <uri>@sha256:<64 lowercase hex>")
        return cls(kind=kind, uri=uri, manifest_digest=f"sha256:{hex_digest}")

    def render(self) -> str:
        return self.uri if self.manifest_digest is None else f"{self.uri}@{self.manifest_digest}"
