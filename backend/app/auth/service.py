"""Password hashing and JWT issuance for authentication.

Kept free of FastAPI/HTTP concerns so it can be unit tested in isolation and
reused by both the auth routes and the ``get_current_user`` dependency.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
from passlib.context import CryptContext

from app.config import settings

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

_JWT_ALGORITHM = "HS256"
_ACCESS_TOKEN_EXPIRY = timedelta(hours=24)


def hash_password(password: str) -> str:
    """Hash a plaintext password for storage."""
    return _pwd_context.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    """Check a plaintext password against a stored bcrypt hash."""
    return _pwd_context.verify(password, hashed_password)


def create_access_token(sub: str) -> str:
    """Create a signed JWT with ``sub`` (the user's email) and a 24h expiry."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "iat": now,
        "exp": now + _ACCESS_TOKEN_EXPIRY,
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Decode and verify a JWT, raising ``jwt.PyJWTError`` on failure."""
    return jwt.decode(token, settings.JWT_SECRET, algorithms=[_JWT_ALGORITHM])
