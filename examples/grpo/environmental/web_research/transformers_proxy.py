#!/usr/bin/env python
"""The eval's CPU server: an OpenAI endpoint in front of ``transformers serve`` that drops the sampler fields Halo
sends vLLM and SGLang (``top_k``, ``min_p``, ``repetition_penalty``, ``stop_token_ids``), which ``transformers serve``
refuses with a 422.

    python examples/grpo/environmental/web_research/transformers_proxy.py --upstream http://127.0.0.1:8001 --port 8000
"""

import argparse
import json

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

DROPPED_FIELDS = ("top_k", "min_p", "repetition_penalty", "stop_token_ids")


def build_app(upstream: str) -> Starlette:
    client = httpx.AsyncClient(base_url=upstream, timeout=None)

    async def forward(request: Request) -> Response:
        body = await request.body()
        if body:
            payload = json.loads(body)
            for field in DROPPED_FIELDS:
                payload.pop(field, None)
            body = json.dumps(payload).encode()
        try:
            reply = await client.request(
                request.method, request.url.path, content=body, headers={"content-type": "application/json"}
            )
        except httpx.ConnectError:
            return Response("upstream not listening yet", 503)
        return Response(reply.content, reply.status_code, media_type=reply.headers.get("content-type"))

    return Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST"])])


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI endpoint over transformers serve for Halo's eval.")
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(build_app(args.upstream), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
