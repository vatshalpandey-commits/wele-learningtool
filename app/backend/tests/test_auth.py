"""ADR-0017: the session token, the sign-in link, and the security headers on every response."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import API_BASE, TEST_TOKEN
from fastapi.testclient import TestClient

from wele import auth
from wele.api.security import SECURITY_HEADERS, is_protected, session_cookie


def signed_out(client: TestClient) -> TestClient:
    client.headers.pop(auth.HEADER, None)
    client.cookies.clear()
    return client


# The token file ---------------------------------------------------------------------------------------------------------

def test_the_token_is_created_once_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "WeLe" / "api.token"
    assert auth.read_token(path) is None
    token = auth.load_or_create_token(path)
    assert len(token) >= 32 and auth.load_or_create_token(path) == token and auth.read_token(path) == token
    assert not list(path.parent.glob("*.tmp"))
    assert auth.reset_token(path) != token and auth.read_token(path) != token


def test_a_damaged_token_file_is_replaced_not_trusted(tmp_path: Path) -> None:
    path = tmp_path / "api.token"
    for junk in ("", "short", "has spaces " * 5, "x" * 500):
        path.write_text(junk, encoding="ascii")
        assert auth.read_token(path) is None
    assert auth.read_token(path) is None and len(auth.load_or_create_token(path)) >= 32


def test_the_default_place_is_the_users_profile_and_a_setting_can_move_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.undo()  # the real default_token_path, not the fixture's
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    assert auth.default_token_path() == tmp_path / "AppData" / "Local" / "WeLe" / "api.token"
    assert auth.token_path(None) == auth.default_token_path()

    class Chosen:
        token_file = tmp_path / "elsewhere.token"

    assert auth.token_path(Chosen()) == tmp_path / "elsewhere.token"


def test_comparison_never_accepts_an_empty_value() -> None:
    assert auth.same(TEST_TOKEN, TEST_TOKEN)
    assert not auth.same("", TEST_TOKEN) and not auth.same(None, TEST_TOKEN) and not auth.same(TEST_TOKEN + "x", TEST_TOKEN)
    assert not auth.same("tøken", TEST_TOKEN)  # non-ASCII input must not raise


# Nonces -----------------------------------------------------------------------------------------------------------------

def test_a_nonce_works_once_and_only_for_a_minute() -> None:
    now = [0.0]
    store = auth.NonceStore(clock=lambda: now[0])
    first = store.issue()
    assert store.redeem(first) and not store.redeem(first)  # single use
    late = store.issue()
    now[0] = 61.0
    assert not store.redeem(late)  # expired
    assert not store.redeem(None) and not store.redeem("") and not store.redeem("made-up")


def test_only_a_few_nonces_wait_at_a_time() -> None:
    store = auth.NonceStore()
    issued = [store.issue() for _ in range(auth.MAX_NONCES + 3)]
    assert [store.redeem(n) for n in issued[:3]] == [False, False, False]  # the oldest were dropped
    assert store.redeem(issued[-1])


# The API ----------------------------------------------------------------------------------------------------------------

def test_which_paths_need_the_token() -> None:
    for path in ("/api/v1/health", "/api/v1/videos", "/api", "/media/videos/x/play", "/media"):
        assert is_protected(path), path
    for path in ("/", "/index.html", "/assets/index-abc.js", "/favicon.svg", "/auth", "/auth/nonce", "/videos/123", "/apidocs"):
        assert not is_protected(path), path


def test_without_the_token_every_api_and_media_route_answers_401(api_client: TestClient) -> None:
    assert api_client.get("/api/v1/health").status_code == 200
    signed_out(api_client)
    for method, path in (("GET", "/api/v1/health"), ("GET", "/api/v1/videos"), ("GET", "/api/v1/settings"), ("GET", "/api/v1/events"),
                         ("PATCH", "/api/v1/settings"), ("DELETE", "/api/v1/videos/11111111-1111-4111-8111-111111111111"),
                         ("GET", "/media/videos/11111111-1111-4111-8111-111111111111/poster"), ("GET", "/api/v1/openapi.json"),
                         ("GET", "/api/v1/no-such-route")):
        response = api_client.request(method, path)
        assert response.status_code == 401, (method, path)
        assert response.json()["error"]["code"] == "E_UNAUTHORIZED"
        assert TEST_TOKEN not in response.text and response.headers["cache-control"] == "no-store"


def test_a_wrong_token_is_refused_in_the_header_and_in_the_cookie(api_client: TestClient) -> None:
    signed_out(api_client)
    assert api_client.get("/api/v1/health", headers={auth.HEADER: "wrong-" + "w" * 40}).status_code == 401
    api_client.cookies.set(auth.COOKIE, "wrong-" + "w" * 40)
    assert api_client.get("/api/v1/health").status_code == 401
    api_client.cookies.set(auth.COOKIE, TEST_TOKEN)
    assert api_client.get("/api/v1/health").status_code == 200  # the browser's way in


def test_the_host_check_still_comes_before_the_token(api_client: TestClient) -> None:
    response = signed_out(api_client).get("/api/v1/health", headers={"host": "evil.example"})
    assert response.status_code == 403 and response.json()["error"]["code"] == "E_FORBIDDEN"


def test_signing_a_browser_in_with_a_single_use_link(api_client: TestClient) -> None:
    made = api_client.post("/auth/nonce")
    assert made.status_code == 200 and made.json()["expires_in_s"] == 60
    nonce = made.json()["nonce"]

    browser = signed_out(TestClient(api_client.app, base_url=API_BASE))
    assert browser.get("/api/v1/health").status_code == 401
    landed = browser.get(f"/auth?once={nonce}", follow_redirects=False)
    assert landed.status_code == 303 and landed.headers["location"] == "/"
    cookie = landed.headers["set-cookie"]
    assert cookie.startswith(f"{auth.COOKIE}=") and "HttpOnly" in cookie and "SameSite=strict" in cookie and "Path=/" in cookie
    assert "Max-Age=34560000" in cookie and "Secure" not in cookie
    assert browser.get("/api/v1/health").status_code == 200  # the cookie is enough from now on

    second = signed_out(TestClient(api_client.app, base_url=API_BASE))
    again = second.get(f"/auth?once={nonce}", follow_redirects=False)  # the link in the first browser's history
    assert again.status_code == 303 and "set-cookie" not in again.headers
    assert second.get("/api/v1/health").status_code == 401


def test_a_signed_in_browser_cannot_mint_sign_in_links(api_client: TestClient) -> None:
    signed_out(api_client).cookies.set(auth.COOKIE, TEST_TOKEN)  # a browser: the cookie, no header
    assert api_client.get("/api/v1/health").status_code == 200
    refused = api_client.post("/auth/nonce")
    assert refused.status_code == 401 and refused.json()["error"]["code"] == "E_UNAUTHORIZED"
    assert signed_out(api_client).get("/auth", follow_redirects=False).headers.get("set-cookie") is None


def test_every_response_carries_the_security_headers(api_client: TestClient) -> None:
    def check(response: object) -> None:
        headers = response.headers  # type: ignore[attr-defined]
        for name, value in SECURITY_HEADERS:
            assert headers[name.decode()] == value.decode(), name
        assert "frame-ancestors 'none'" in headers["content-security-policy"]

    check(api_client.get("/api/v1/health"))
    check(api_client.get("/api/v1/videos/not-a-uuid"))  # 404
    check(api_client.get("/api/v1/health", headers={"host": "evil.example"}))  # 403 from the Host check
    check(signed_out(api_client).get("/api/v1/health"))  # 401 from the token check
    check(api_client.get("/auth", follow_redirects=False))


def test_the_cookie_parser_survives_junk() -> None:
    assert session_cookie(None) is None and session_cookie("") is None
    assert session_cookie(f"a=b; {auth.COOKIE}=abc; c=d") == "abc"
    assert session_cookie("\x00\x01;;;===") is None


# The address the launcher and `wele open` open ---------------------------------------------------------------------------

def test_the_browser_address_is_a_sign_in_link_and_never_holds_the_token(api_client: TestClient) -> None:
    def post(url: str, **kwargs: object) -> object:
        assert TEST_TOKEN not in url
        return api_client.post(url.replace("http://127.0.0.1:8000", ""), **kwargs)  # type: ignore[arg-type]

    url = auth.browser_url(8000, TEST_TOKEN, post=post)
    assert url.startswith("http://localhost:8000/auth?once=") and TEST_TOKEN not in url
    assert api_client.app.state.wele.nonces.redeem(url.split("once=")[1])  # type: ignore[attr-defined]

    def down(url: str, **kwargs: object) -> object:
        raise OSError("connection refused")

    assert auth.browser_url(8000, TEST_TOKEN, post=down) == "http://localhost:8000"  # not running: the plain address
    assert auth.browser_url(8000, None) == "http://localhost:8000"
