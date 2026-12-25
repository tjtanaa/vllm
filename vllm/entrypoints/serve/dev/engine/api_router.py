# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from http import HTTPStatus

import msgspec
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.engine.protocol import EngineClient
from vllm.v1.engine import reconfigure

router = APIRouter()
_lock = asyncio.Lock()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


@router.get("/v1/admin/engine")
async def get_engine(raw_request: Request) -> JSONResponse:
    async with _lock:
        workers = await reconfigure.report(engine_client(raw_request))
    return JSONResponse(
        content={"revision": workers[0]["revision"], "workers": workers}
    )


@router.put("/v1/admin/engine")
async def put_engine(raw_request: Request) -> JSONResponse:
    try:
        request = msgspec.json.decode(
            await raw_request.body(), type=reconfigure.ReconfigureRequest
        )
    except msgspec.DecodeError as e:
        return _error(HTTPStatus.BAD_REQUEST, str(e), serving=True)
    if _lock.locked():
        return _error(
            HTTPStatus.CONFLICT, "Another reconfiguration is running", serving=True
        )
    async with _lock:
        # A client that hangs up must not leave the engine half way.
        task = asyncio.ensure_future(
            reconfigure.reconfigure(engine_client(raw_request), request)
        )
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.wait([task])
            raise
        except reconfigure.ReconfigureError as e:
            status = (
                HTTPStatus.UNPROCESSABLE_ENTITY
                if e.serving
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            return _error(status, str(e), serving=e.serving)
    return JSONResponse(content=result)


def _error(status: HTTPStatus, message: str, *, serving: bool) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": message, "serving": serving}
    )


def attach_router(app: FastAPI):
    app.include_router(router)
