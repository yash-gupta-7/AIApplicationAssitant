"""FastAPI dependency for extracting the authenticated user from a bearer
JWT. Used by every authenticated route added in later tasks."""

from __future__ import annotations

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.auth.service import decode_access_token
from app.db.models import User
from app.db.session import get_db

_bearer_scheme = HTTPBearer()

_CREDENTIALS_ERROR = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Decode the bearer token, look up the user by its `sub` (email) claim,
    and return it. Raises 401 if the token is invalid/expired or the user no
    longer exists."""
    try:
        payload = decode_access_token(credentials.credentials)
    except jwt.PyJWTError as exc:
        raise _CREDENTIALS_ERROR from exc

    email = payload.get("sub")
    if email is None:
        raise _CREDENTIALS_ERROR

    user = db.query(User).filter(User.email == email).first()
    if user is None:
        raise _CREDENTIALS_ERROR

    return user
