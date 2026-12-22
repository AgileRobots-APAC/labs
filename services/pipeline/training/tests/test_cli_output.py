from training.cli.output import OutputKind, render_result


def test_render_result_uses_explicit_kind_instead_of_field_presence() -> None:
    ambiguous = {
        "checks": [{"name": "wrong", "status": "FAIL", "evidence": ["wrong formatter"]}],
        "state": "RUNNING",
        "spec": {"job_id": "job-abc", "recipe_id": "gr00t", "backend": "local"},
    }

    assert render_result(ambiguous, OutputKind.RECORD) == ["job-abc RUNNING gr00t/local"]


def test_render_result_preserves_wire_json_when_requested() -> None:
    result = {"state": "SUCCEEDED", "spec": {"job_id": "job-abc"}}

    rendered = render_result(result, OutputKind.RECORD, as_json=True)

    assert rendered == ["{", '  "state": "SUCCEEDED",', '  "spec": {', '    "job_id": "job-abc"', "  }", "}"]
