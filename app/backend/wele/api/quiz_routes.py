"""Quiz cards (ADR-0019, REST_API "Quiz cards").

* ``POST /videos/{video_id}/quiz`` stores a ``queued`` quiz and queues it on the question thread; 202 ``Quiz``.
* ``GET /quizzes/{quiz_id}``: the quiz and its cards (the page polls it while it runs).
* ``GET /quiz/cards?video_id=&due=``, ``POST /quiz/cards/{card_id}/review``, ``DELETE /quiz/cards/{card_id}``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.qa_routes import _ready_video
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.ids import is_uuid
from wele.qa import quiz as quizzes
from wele.qa.service import QueueFull
from wele.storage.db import transaction

router = APIRouter(prefix="/api/v1", route_class=JsonRoute)


def create_quiz(state: ApiState, video_id: str, body: dict[str, Any]) -> dict[str, Any]:
    if not is_uuid(video_id):
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    _ready_video(state, video_id)
    service = state.qa_service()
    with state.db() as conn:
        with transaction(conn):
            quiz_id = quizzes.create(conn, video_id, int(body["count"]), body.get("around_s"))
        quiz = quizzes.quiz_dict(conn, quiz_id)
    try:
        service.submit_quiz(quiz_id)
    except QueueFull as error:
        with state.db() as conn, transaction(conn):
            conn.execute("DELETE FROM quizzes WHERE quiz_id = ?", (quiz_id,))
        raise ApiError("E_SERVICE_UNAVAILABLE", str(error), details={"service": "qa"}) from None
    assert quiz is not None
    return quiz


@router.post("/videos/{video_id}/quiz", status_code=202, tags=["quiz"])
async def post_quiz(request: Request, video_id: str) -> JSONResponse:
    """Write quiz cards from the lecture. Poll ``GET /quizzes/{quiz_id}`` until it has finished."""
    body = await validated(request, "QuizCreate")
    quiz = await run_in_threadpool(create_quiz, get_state(request), video_id, body)
    return JSONResponse(quiz, status_code=202)


def read_quiz(state: ApiState, quiz_id: str) -> dict[str, Any]:
    with state.db() as conn:
        quiz = quizzes.quiz_dict(conn, quiz_id) if is_uuid(quiz_id) else None
    if quiz is None:
        raise ApiError("E_NOT_FOUND", f"No quiz {quiz_id}")
    return quiz


@router.get("/quizzes/{quiz_id}", tags=["quiz"])
async def get_quiz(request: Request, quiz_id: str) -> dict[str, Any]:
    return await run_in_threadpool(read_quiz, get_state(request), quiz_id)


def cards(state: ApiState, video_id: str | None, due: bool) -> dict[str, Any]:
    with state.db() as conn:
        return {"items": quizzes.list_cards(conn, video_id=video_id, due=due)}


@router.get("/quiz/cards", tags=["quiz"])
async def get_cards(request: Request, video_id: str | None = None, due: bool = False) -> dict[str, Any]:
    """Cards due now first. ``due=true`` lists only the cards due now (the home screen's Review list)."""
    return await run_in_threadpool(cards, get_state(request), video_id, due)


def review_card(state: ApiState, card_id: str, result: str) -> dict[str, Any]:
    with state.db() as conn, transaction(conn):
        card = quizzes.review(conn, card_id, result) if is_uuid(card_id) else None
    if card is None:
        raise ApiError("E_NOT_FOUND", f"No quiz card {card_id}")
    return card


@router.post("/quiz/cards/{card_id}/review", tags=["quiz"])
async def post_review(request: Request, card_id: str) -> dict[str, Any]:
    body = await validated(request, "QuizReview")
    return await run_in_threadpool(review_card, get_state(request), card_id, body["result"])


def delete_card(state: ApiState, card_id: str) -> None:
    with state.db() as conn, transaction(conn):
        found = conn.execute("DELETE FROM quiz_cards WHERE card_id = ?", (card_id,)).rowcount if is_uuid(card_id) else 0
    if not found:
        raise ApiError("E_NOT_FOUND", f"No quiz card {card_id}")


@router.delete("/quiz/cards/{card_id}", status_code=204, tags=["quiz"])
async def remove_card(request: Request, card_id: str) -> Response:
    await run_in_threadpool(delete_card, get_state(request), card_id)
    return Response(status_code=204)
