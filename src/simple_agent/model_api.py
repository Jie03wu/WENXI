"""Small server-side SiliconFlow chat client shared by optional AI features."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Flash"
DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"


def model_name() -> str:
    return os.getenv("SILICONFLOW_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def has_api_key() -> bool:
    return bool(os.getenv("SILICONFLOW_API_KEY", "").strip())


def chat_completion(
    messages: list[dict], *, max_tokens: int, json_mode: bool = False
) -> str:
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError("服务端尚未配置 SILICONFLOW_API_KEY。")
    base_url = os.getenv("SILICONFLOW_BASE_URL", DEFAULT_BASE_URL).strip()
    body = {
        "model": model_name(),
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    request = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, str) and content.strip():
            return content.strip()
        raise RuntimeError("AI 服务返回了空内容，请重试。")
    except HTTPError as error:
        messages_by_status = {
            400: "AI 请求参数未被服务接受，请检查模型名称、接口地址或请求格式。",
            401: "请核对硅基流动 API Key。",
            403: "当前账号或模型没有调用权限，请检查账户状态。",
            404: "AI 接口地址或模型不存在，请检查 SILICONFLOW_BASE_URL 和 SILICONFLOW_MODEL。",
            429: "请求过于频繁或额度暂不可用，请稍后再试。",
        }
        raise RuntimeError(
            messages_by_status.get(error.code, "AI 服务暂不可用，请稍后重试。")
        ) from None
    except URLError:
        raise RuntimeError(
            "无法连接 AI 服务，请检查网络、代理或 SILICONFLOW_BASE_URL。"
        ) from None
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("AI 服务返回格式异常，请稍后重试。") from None
