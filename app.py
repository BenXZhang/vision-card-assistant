import base64
import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
app = FastAPI()
MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 10 * 1024 * 1024


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def index():
    return FileResponse(ROOT / "index.html")


@app.post("/api/analyze")
async def analyze(request: Request):
    mime = request.headers.get("content-type", "").split(";")[0].lower()
    if mime not in MIME_TYPES:
        raise HTTPException(400, "请选择 JPG、PNG 或 WebP 图片")
    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > MAX_BYTES:
            raise HTTPException(413, "图片不能超过 10 MB")
    if not chunks:
        raise HTTPException(400, "图片为空")
    token = os.getenv("AI_BUILDER_TOKEN")
    if not token:
        raise HTTPException(503, "尚未配置 AI_BUILDER_TOKEN")
    encoded = base64.b64encode(chunks).decode("ascii")
    prompt = (
        "分析图片，用中文返回 JSON 对象。字段 category 为图片类别，"
        "summary 为核心文字摘要，尽量准确提取可见文字，无法辨认处注明。"
        "tags 为对象数组，每项含 name 和 value，表示结构化标签。"
        "filename 为简洁的建议文件名，不含路径和扩展名。只返回 JSON。"
    )
    payload = {
        "model": "gemini-3.8-flash",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ]}],
        "response_format": {"type": "json_object"},
        "max_tokens": 4096,
    }
    try:
        async with httpx.AsyncClient(timeout=90) as client:
            response = await client.post(
                "https://space.ai-builders.com/backend/v1/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
        if response.status_code != 200:
            raise HTTPException(502, f"模型服务返回错误（HTTP {response.status_code}）")
        content = response.json()["choices"][0]["message"]["content"]
        result = json.loads(content)
        if not isinstance(result, dict) or not all(
            isinstance(result.get(key), str) for key in ("category", "summary", "filename")
        ) or not isinstance(result.get("tags"), list):
            raise ValueError("unexpected result")
        return {key: result[key] for key in ("category", "summary", "tags", "filename")}
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(502, "模型请求失败或返回格式异常，请稍后重试") from None
