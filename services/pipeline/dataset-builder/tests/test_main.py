from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
from conftest import write_contract
from pipeline_artifacts.manifest import parse_manifest

import main
from models.build_result import BuildResult
from models.dataset_build_request import DatasetBuildRequest
from models.episode_metadata import EpisodeMetadata
from services.dataset_builder import DatasetBuilder, list_supported_formats


def _args(tmp_path: Path, contract_path: Path, output: Path) -> argparse.Namespace:
    mcap = tmp_path / "episode.mcap"
    mcap.write_bytes(b"")
    return argparse.Namespace(
        inputs=[mcap],
        dry_run=False,
        dataset_name="my-dataset",
        output=output,
        format="lerobot",
        policy_contract=contract_path,
        policy_type="gr00t",
    )


def _fake_build_dataset(written_file: bytes, format_version: str = "v3.0") -> DatasetBuilder:
    def build(request: DatasetBuildRequest) -> BuildResult:
        output_dir = request.output_dir
        (output_dir / "data" / "chunk-000").mkdir(parents=True)
        (output_dir / "data" / "chunk-000" / "file-000.parquet").write_bytes(written_file)
        episode = EpisodeMetadata(
            episode_index=0,
            frame_count=5,
            duration_seconds=0.25,
            start_timestamp_ns=0,
            end_timestamp_ns=1,
            tasks=["pick"],
            mcap_file=str(request.mcap_files[0]),
        )
        return BuildResult(episode_metadata=(episode,), format="lerobot", format_version=format_version)

    return build


def _parse(*argv: str) -> argparse.Namespace:
    return main.parse_args(["--dataset-name", "my-dataset", *argv])


def _parse_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit):
        _parse(*argv)
    return capsys.readouterr().err


def test_the_policy_type_selects_the_deployments_contract() -> None:
    args = _parse("--deployment-dir", "/deployment", "--policy-type", "pi05")

    assert args.policy_contract == Path("/deployment/config_contract_pi05.yml")


def test_an_explicit_contract_needs_no_deployment_dir() -> None:
    args = _parse("--policy-type", "pi05", "--policy-contract", "/contracts/pi05.yml")

    assert args.policy_contract == Path("/contracts/pi05.yml")


def test_a_missing_policy_type_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--policy-type" in _parse_error(capsys, "--deployment-dir", "/deployment")


def test_a_build_without_a_deployment_dir_or_contract_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--deployment-dir or --policy-contract is required" in _parse_error(capsys, "--policy-type", "gr00t")


@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_limit_that_is_not_positive_is_refused(capsys: pytest.CaptureFixture[str], value: str) -> None:
    error = _parse_error(capsys, "--deployment-dir", "/deployment", "--policy-type", "gr00t", "--limit", value)

    assert "positive whole number" in error


@pytest.mark.parametrize("flag", [("--include-failed",), ("--episodes-dir", "/episodes")])
def test_explicit_input_refuses_a_discovery_option(capsys: pytest.CaptureFixture[str], flag: tuple[str, ...]) -> None:
    error = _parse_error(
        capsys, "--deployment-dir", "/deployment", "--policy-type", "gr00t", "--input", "episode.mcap", *flag
    )

    assert "mutually exclusive" in error


def test_the_dataset_is_always_written_under_the_datasets_root_by_name() -> None:
    args = _parse("--deployment-dir", "/deployment", "--policy-type", "gr00t")

    assert args.output == main.DATASETS_ROOT / "lerobot" / "my-dataset"


def test_discovery_defaults_to_the_processed_episodes_root() -> None:
    args = _parse("--deployment-dir", "/deployment", "--policy-type", "gr00t")

    assert args.episodes_dir == main.DEFAULT_EPISODES_DIR


def test_lerobot_is_the_only_supported_format() -> None:
    assert list_supported_formats() == ("lerobot",)


def test_logging_session_flags_are_not_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _parse(
            "--deployment-dir", "/deployment", "--policy-type", "gr00t", "--task-id", "pick", "--robot-id", "fr3_duo"
        )

    assert "unrecognized arguments" in capsys.readouterr().err


def test_the_default_output_dir_is_rooted_under_the_target_format() -> None:
    expected = Path("/workspace/data/datasets/lerobot/my-dataset")
    assert main.default_output_dir("lerobot", "my-dataset") == expected


def test_a_successful_build_leaves_a_manifest_and_marker_at_the_final_path_with_no_tmp_left_over(
    tmp_path: Path, contract_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_path = write_contract(tmp_path, contract_data)
    output = tmp_path / "datasets" / "my-dataset"
    monkeypatch.setattr(main, "build_dataset", _fake_build_dataset(b"parquet-bytes"))

    main.run_build(_args(tmp_path, contract_path, output))

    assert (output / ".labs-manifest.json").is_file()
    assert (output / ".stage_complete").is_file()
    manifest = parse_manifest((output / ".labs-manifest.json").read_bytes())
    assert manifest.kind == "dataset"
    assert manifest.producer.service == "dataset-builder"
    assert [path.name for path in output.parent.iterdir()] == [output.name]


def test_the_manifest_records_the_format_the_builder_reports(
    tmp_path: Path, contract_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_path = write_contract(tmp_path, contract_data)
    output = tmp_path / "datasets" / "my-dataset"
    monkeypatch.setattr(main, "build_dataset", _fake_build_dataset(b"parquet-bytes", format_version="v9.9"))

    main.run_build(_args(tmp_path, contract_path, output))

    dataset = parse_manifest((output / ".labs-manifest.json").read_bytes()).dataset
    assert (dataset.format, dataset.codebase_version) == ("lerobot", "v9.9")


def test_a_failure_after_the_build_leaves_the_destination_untouched(
    tmp_path: Path, contract_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_manifest(*_: object) -> None:
        raise OSError("disk full")

    contract_path = write_contract(tmp_path, contract_data)
    output = tmp_path / "datasets" / "my-dataset"
    monkeypatch.setattr(main, "build_dataset", _fake_build_dataset(b"parquet-bytes"))
    monkeypatch.setattr(main, "build_dataset_manifest", fail_manifest)

    with pytest.raises(OSError, match="disk full"):
        main.run_build(_args(tmp_path, contract_path, output))

    assert not output.exists()
    assert list(output.parent.iterdir()) == []


def test_an_interrupted_build_removes_its_staging(
    tmp_path: Path, contract_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    contract_path = write_contract(tmp_path, contract_data)
    output = tmp_path / "datasets" / "my-dataset"
    monkeypatch.setattr(main, "build_dataset", _fake_build_dataset(b"parquet-bytes"))
    monkeypatch.setattr(main, "build_dataset_manifest", interrupt)

    with pytest.raises(KeyboardInterrupt):
        main.run_build(_args(tmp_path, contract_path, output))

    assert list(output.parent.iterdir()) == []


def test_a_failed_build_leaves_a_concurrent_builds_staging_alone(
    tmp_path: Path, contract_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_manifest(*_: object) -> None:
        raise OSError("disk full")

    contract_path = write_contract(tmp_path, contract_data)
    output = tmp_path / "datasets" / "my-dataset"
    concurrent = output.parent / f".{output.name}.other.partial"
    (concurrent / output.name).mkdir(parents=True)
    monkeypatch.setattr(main, "build_dataset", _fake_build_dataset(b"parquet-bytes"))
    monkeypatch.setattr(main, "build_dataset_manifest", fail_manifest)

    with pytest.raises(OSError, match="disk full"):
        main.run_build(_args(tmp_path, contract_path, output))

    assert list(output.parent.iterdir()) == [concurrent]
