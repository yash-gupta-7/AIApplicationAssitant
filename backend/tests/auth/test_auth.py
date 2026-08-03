"""Tests for signup/login auth endpoints and JWT issuance."""

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.db.session import Base, get_db
from app.main import app


@pytest.fixture()
def client() -> TestClient:
    """A TestClient wired to a fresh in-memory SQLite DB per test."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_signup_then_login_returns_token(client: TestClient) -> None:
    """A user can sign up, then log in with the same credentials and get a
    valid JWT whose `sub` claim is their email."""
    email = "jane@example.com"
    password = "correct-horse-battery-staple"

    signup_response = client.post(
        "/auth/signup", json={"email": email, "password": password}
    )
    assert signup_response.status_code == 201
    assert "access_token" in signup_response.json()

    login_response = client.post(
        "/auth/login", json={"email": email, "password": password}
    )
    assert login_response.status_code == 200
    token = login_response.json()["access_token"]
    assert token

    decoded = jwt.decode(token, settings.JWT_SECRET, algorithms=["HS256"])
    assert decoded["sub"] == email
