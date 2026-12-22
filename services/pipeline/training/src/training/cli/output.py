from __future__ import annotations

import enum
import json
from typing import cast

from training.cli.ports import JsonObject, JsonValue


class OutputKind(enum.StrEnum):
    RECORD = "record"
    RECORDS = "records"
    LOGS = "logs"
    DOCTOR = "doctor"
    DATASETS = "datasets"
    ARTIFACTS = "artifacts"
    PROGRESS_CSV = "progress_csv"
    RAW = "raw"


def render_result(result: JsonValue, kind: OutputKind, *, as_json: bool = False) -> list[str]:
    if as_json:
        return json.dumps(result, indent=2).splitlines()
    if kind is OutputKind.RECORD:
        return [format_record(cast(JsonObject, result))]
    if kind is OutputKind.RECORDS:
        return [format_record(cast(JsonObject, item)) for item in cast(list[object], result)]
    if kind is OutputKind.LOGS:
        return cast(list[str], cast(JsonObject, result)["lines"])
    if kind is OutputKind.DOCTOR:
        return format_doctor(cast(JsonObject, result))
    if kind is OutputKind.DATASETS:
        return format_datasets(cast(JsonObject, result))
    if kind is OutputKind.ARTIFACTS:
        return format_artifacts(cast(JsonObject, result))
    if kind is OutputKind.PROGRESS_CSV:
        return format_progress_csv(cast(list[JsonObject], result))
    return json.dumps(result, indent=2).splitlines()


def format_record(record: JsonObject) -> str:
    spec = cast(JsonObject, record["spec"])
    parts = [str(spec["job_id"]), str(record["state"]), f"{spec['recipe_id']}/{spec['backend']}"]
    progress = record.get("progress")
    if isinstance(progress, dict):
        # while publishing, current/total count bytes and the message carries them readably
        if record["state"] != "PUBLISHING":
            total = progress.get("total")
            parts.append(f"step={progress['current']}/{total if total is not None else '?'}")
        if progress.get("message"):
            parts.append(str(progress["message"]))
    if record.get("stale"):
        parts.append(f"STALE since {record.get('updated_at') or record.get('created_at')}")
    if record.get("reason"):
        parts.append(f"reason={record['reason']}")
    return " ".join(parts)


_PROGRESS_COLUMNS = ("event", "step", "total", "loss", "lr", "grad_norm", "epoch")


def format_progress_csv(events: list[JsonObject]) -> list[str]:
    rows = [",".join(_PROGRESS_COLUMNS)]
    for event in events:
        rows.append(",".join("" if event.get(column) is None else str(event[column]) for column in _PROGRESS_COLUMNS))
    return rows


def format_datasets(catalog: JsonObject) -> list[str]:
    lines = []
    for entry in cast(list[JsonObject], catalog["datasets"]):
        episodes = "?" if entry.get("episodes") is None else entry["episodes"]
        digest = entry.get("manifest_digest")
        parts = [_compact_ref(str(entry["uri"]), digest), f"episodes={episodes}"]
        parts.append(f"version={entry.get('codebase_version') or '?'}")
        parts.append(f"backends={','.join(cast(list[str], entry['backends']))}")
        parts.append(f"producer={entry.get('producer') or '?'}" if digest else "manifest=none")
        if entry.get("problem"):
            parts.append(f"problem={entry['problem']}")
        lines.append(" ".join(parts))
    lines += [f"UNAVAILABLE {source}" for source in cast(list[str], catalog.get("unavailable", []))]
    return lines


def format_artifacts(report: JsonObject) -> list[str]:
    lines = []
    for item in cast(list[JsonObject], report["outputs"]):
        output = cast(JsonObject, item["output"])
        parts = [_compact_ref(str(output["uri"]), output.get("manifest_digest")), f"job={item['job_id']}"]
        parts.append(f"recipe={item['recipe_id']}")
        dataset = item.get("dataset")
        if isinstance(dataset, dict):
            parts.append(f"dataset={_compact_ref(str(dataset['uri']), dataset.get('manifest_digest'))}")
        parts.append(f"inference={_inference_use(item.get('inference'))}")
        if item.get("base_of"):
            parts.append(f"base_of={','.join(cast(list[str], item['base_of']))}")
        lines.append(" ".join(parts))
    if report.get("inference_unavailable"):
        lines.append(f"UNKNOWN inference use: {report['inference_unavailable']}")
    return lines


def _inference_use(use: object) -> str:
    if not isinstance(use, dict):
        return "unknown"
    held = [name for name in ("staged", "loaded") if use.get(name)]
    return ",".join(held) or "unused"


def _compact_ref(uri: str, manifest_digest: object) -> str:
    return f"{uri}@{manifest_digest}" if manifest_digest else uri


def format_doctor(report: JsonObject) -> list[str]:
    checks = cast(list[JsonObject], report["checks"])
    lines = [f"{check['status']} {check['name']}: {'; '.join(cast(list[str], check['evidence']))}" for check in checks]
    if report.get("advisory_only"):
        lines.append("ADVISORY only; this does not reserve the station")
    return lines
