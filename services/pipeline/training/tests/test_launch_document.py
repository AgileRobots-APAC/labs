from __future__ import annotations

import hashlib
import json

import pytest
from lerobot_fixture import HYPERPARAMS

from training.domain.models import JobSpec
from training.launch_document import LaunchDocument, LaunchDocumentRefused, encode_launch_document, read_launch_document


def make_spec() -> JobSpec:
    return JobSpec.model_validate(
        {
            "job_id": "job-01k4x4jj6f6n1w40e3y4gg7v9d",
            "recipe_id": "gr00t",
            "backend": "aws_batch",
            "dataset": {"type": "stored", "uri": "s3:bucket/datasets/run", "manifest_digest": "sha256:" + "d" * 64},
            "policy_interface_digest": "sha256:" + "e" * 64,
            "output": {"uri": "s3:bucket/published/model"},
            "hyperparams": HYPERPARAMS,
            "contract": {"content": {"state.joint_0": {"start": 0, "end": 1}}, "digest": "sha256:contract"},
            "image_digest": "registry.example/training@sha256:abc",
            "trainer_version": "lerobot==0.7.0",
        }
    )


def test_the_launch_document_round_trips_through_its_digest() -> None:
    document = LaunchDocument(spec=make_spec(), argv=("lerobot-train", "--steps=20"))

    content, sha256 = encode_launch_document(document)

    assert sha256 == hashlib.sha256(content).hexdigest()
    assert read_launch_document(content, sha256) == document


def test_encoding_is_deterministic() -> None:
    document = LaunchDocument(spec=make_spec(), argv=("lerobot-train",))

    assert encode_launch_document(document) == encode_launch_document(document)


def test_a_document_that_does_not_match_its_digest_is_refused() -> None:
    content, sha256 = encode_launch_document(LaunchDocument(spec=make_spec(), argv=("lerobot-train",)))
    tampered = content.replace(b"--", b"++") + b" "

    with pytest.raises(LaunchDocumentRefused, match=f"expected sha256 {sha256}"):
        read_launch_document(tampered, sha256)


def test_an_unknown_launch_version_is_refused() -> None:
    content, _ = encode_launch_document(LaunchDocument(spec=make_spec(), argv=("lerobot-train",)))
    newer = json.dumps(json.loads(content) | {"launch_version": 2}).encode()

    with pytest.raises(LaunchDocumentRefused, match="launch_version"):
        read_launch_document(newer, hashlib.sha256(newer).hexdigest())
