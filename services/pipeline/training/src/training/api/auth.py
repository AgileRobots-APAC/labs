from __future__ import annotations

import secrets
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# auto_error off so a missing and a wrong token fail alike, with one 401
_bearer = HTTPBearer(auto_error=False)


def operator_auth(expected_token: str | None) -> Callable[..., None] | None:
    if expected_token is None:
        return None

    def require_operator(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> None:
        # compare_digest rejects non-ASCII str; Starlette decodes headers as latin-1, so this recovers the raw bytes
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode("latin-1"), expected_token.encode()
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid operator credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return require_operator
