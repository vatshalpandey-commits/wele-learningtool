"""Sign-in routes (REST_API "Sign-in", ADR-0017).

* ``POST /auth/nonce``: a caller that already holds the token (the launcher, ``wele open``) gets a single-use code,
  valid for 60 seconds. The token must come in the ``X-WeLe-Token`` header; the cookie is not accepted here, so a page in
  a signed-in browser cannot mint sign-in links.
* ``GET /auth?once=<nonce>``: opened in a browser. A valid code sets the session cookie; either way the browser is sent
  to ``/``. With no cookie the app shows its signed-out screen, which tells the user to open WeLe from the tray icon.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse

from wele import auth
from wele.api.errors import ApiError
from wele.api.state import get_state

router = APIRouter(tags=["sign-in"])


@router.post("/auth/nonce")
def create_nonce(request: Request) -> dict[str, Any]:
    state = get_state(request)
    if not auth.same(request.headers.get(auth.HEADER), state.session_token):
        raise ApiError("E_UNAUTHORIZED", "A sign-in link can only be made by a tool that holds this installation's token")
    return {"nonce": state.nonces.issue(), "expires_in_s": int(state.nonces.ttl_s)}


@router.get("/auth", include_in_schema=False)
def sign_in(request: Request, once: str | None = None) -> Response:
    state = get_state(request)
    response = RedirectResponse("/", status_code=303, headers={"Cache-Control": "no-store"})
    if state.nonces.redeem(once):
        response.set_cookie(auth.COOKIE, state.session_token, max_age=auth.COOKIE_MAX_AGE_S, path="/", httponly=True,
                            samesite="strict", secure=False)  # plain http on localhost: `Secure` would drop the cookie
    return response
