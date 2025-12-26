# llm_client.py
# -*- coding: utf-8 -*-

import os
import time
import requests


# =========================
# 1) 多模型配置（你只需要改这里）
# =========================

# 说明：
# - provider="openai_compat"：适用于 DeepSeek / OpenAI / 以及很多“兼容 OpenAI 接口”的平台代理
# - base_url：只填域名即可，如 https://api.deepseek.com 或你的代理域名
# - api_key：建议用环境变量，避免写死（下面给了 fallback 也能先跑通）
MODELS = {
    # DeepSeek（OpenAI-compatible）
    "deepseek-chat": {
        "provider": "openai_compat",
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "api_key": os.getenv("DEEPSEEK_API_KEY", "sk-3b40c46b99224ff49258779f19f41396"),  #
        "model": "deepseek-chat",
        "max_retries": 3,
        "timeout": (10, 180),

    },

    # ChatGPT（OpenAI 官方也是 OpenAI-compatible）
    "chatgpt": {
        "provider": "openai_compat",
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "max_retries": 3,
        "timeout": (10, 180),

    },

    # 你未来要接 Gemini / 其它平台：
    # 1) 如果对方提供 OpenAI-compatible，就继续用 openai_compat
    # 2) 如果不是，就写一个新的 provider 适配函数（见下方扩展钩子）
    # "gemini_via_proxy": {...},
}


# =========================
# 2) 对外统一调用：call_llm(model_name, messages, temperature, max_tokens)
# =========================
def call_llm(model_name: str, messages, temperature: float = 0.7, max_tokens: int = 512) -> str:
    cfg = MODELS.get(model_name)
    if not cfg:
        raise KeyError(f"Unknown model_name={model_name}. Available: {list(MODELS.keys())}")

    provider = cfg.get("provider", "openai_compat")

    if provider == "openai_compat":
        return _call_openai_compat(cfg, messages, temperature, max_tokens)

    # 预留：如果你以后要接“任务式/异步式”接口（比如某些火山 Ark tasks）
    # elif provider == "ark_tasks":
    #     return _call_ark_tasks(cfg, messages, temperature, max_tokens)

    raise ValueError(f"Unsupported provider={provider} for model={model_name}")


# =========================
# 3) Provider 适配：OpenAI-compatible
# =========================
def _call_openai_compat(cfg, messages, temperature, max_tokens) -> str:
    base_url = cfg["base_url"].rstrip("/")
    url = base_url + "/v1/chat/completions"

    api_key = cfg.get("api_key", "")
    if not api_key:
        raise RuntimeError(
            f"Missing API key for model={cfg.get('model')}. "
            f"Please set env var for this provider (e.g., DEEPSEEK_API_KEY / OPENAI_API_KEY)."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    #resp = requests.post(url, headers=headers, json=payload, timeout=cfg.get("timeout", 60))
    timeout = cfg.get("timeout", (10, 180))
    resp = _post_with_retry(url, headers, payload, timeout, max_retries=cfg.get("max_retries", 3))

    if resp.status_code // 100 != 2:
        raise RuntimeError(f"LLM call failed: HTTP {resp.status_code}\n{resp.text}")

    data = resp.json()
    return data["choices"][0]["message"]["content"]

import random
import requests

def _post_with_retry(url, headers, payload, timeout, max_retries=3, backoff=1.8):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            return requests.post(url, headers=headers, json=payload, timeout=timeout)
        except (requests.exceptions.ReadTimeout,
                requests.exceptions.ConnectTimeout,
                requests.exceptions.ConnectionError) as e:
            last_err = e
            if attempt == max_retries:
                raise
            # 指数退避 + 少量抖动，避免卡在同一波限流/拥塞里
            sleep_s = (backoff ** (attempt - 1)) + random.random() * 0.3
            time.sleep(sleep_s)
    raise last_err

# =========================
# 4) （可选）扩展钩子：任务式/异步式接口示例（先不启用）
# =========================
# def _call_ark_tasks(cfg, messages, temperature, max_tokens) -> str:
#     """
#     注意：火山 Ark 的 tasks 接口通常是“先创建任务->再轮询结果”，
#     返回结构也不是 choices[...]。你提供 text/chat 的真实返回样例后，
#     我再把这个适配补齐到可直接用。
#     """
#     raise NotImplementedError
