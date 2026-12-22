from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from training.api.auth import operator_auth


def _client(token: str | None) -> TestClient:
    app = FastAPI()
    dependency = operator_auth(token)

    @app.get("/protected", dependencies=[Depends(dependency)] if dependency is not None else [])
    def protected() -> dict[str, str]:
        return {"status": "ok"}

    return TestClient(app)


def test_without_a_configured_token_routes_stay_open() -> None:
    assert operator_auth(None) is None
    assert _client(None).get("/protected").status_code == 200


def test_the_configured_bearer_token_is_accepted() -> None:
    response = _client("secret").get("/protected", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 200


def test_missing_wrong_scheme_and_wrong_token_fail_with_the_same_bearer_challenge() -> None:
    client = _client("secret")
    attempts = [{}, {"Authorization": "Basic secret"}, {"Authorization": "Bearer wrong"}, {"Authorization": "secret"}]

    responses = [client.get("/protected", headers=headers) for headers in attempts]

    assert [response.status_code for response in responses] == [401] * len(attempts)
    assert {response.headers["WWW-Authenticate"] for response in responses} == {"Bearer"}
    assert {response.json()["detail"] for response in responses} == {"invalid operator credentials"}


def test_a_non_ascii_token_is_rejected_not_a_server_error() -> None:
    client = _client("secret")

    response = client.get("/protected", headers={"Authorization": "Bearer s\u00e9cret".encode("latin-1")})

    assert response.status_code == 401


def test_openapi_advertises_the_bearer_scheme_on_protected_routes() -> None:
    schema = _client("secret").get("/openapi.json").json()

    assert schema["components"]["securitySchemes"] == {"HTTPBearer": {"type": "http", "scheme": "bearer"}}
    assert schema["paths"]["/protected"]["get"]["security"] == [{"HTTPBearer": []}]
