"""Ollama Client: HTTP client for the local Ollama server, plus model sizing."""

import os
import re

import httpx

# ==== Config and tiers ====
DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 4096

SMALL_MODEL_MAX_PARAMS_B = 4.0
_TIERS = [
    (3.5, 8192, 4096),
    (9.0, 16384, 6144),
    (16.0, 12288, 8192),
    (35.0, 49152, 12288),
    (float("inf"), 4096, 4096),
]


# ==== Model sizing ====
def _parse_param_size(s: str | None) -> float | None:
    if not s:
        return None
    m = re.match(r"([\d.]+)\s*([BM])", s.strip().upper())
    if not m:
        return None
    n = float(m.group(1))
    return n / 1000 if m.group(2) == "M" else n


def _tier_for_params(params_b: float | None) -> tuple[int, int]:
    if params_b is None:
        return DEFAULT_NUM_CTX, DEFAULT_NUM_PREDICT
    for limit, ctx, predict in _TIERS:
        if params_b <= limit:
            return ctx, predict
    return DEFAULT_NUM_CTX, DEFAULT_NUM_PREDICT


def _probe_model(host: str, model: str) -> tuple[float | None, int, int]:
    try:
        r = httpx.post(f"{host}/api/show", json={"model": model}, timeout=10.0)
        r.raise_for_status()
        info = r.json()
    except Exception:
        return None, DEFAULT_NUM_CTX, DEFAULT_NUM_PREDICT

    details = info.get("details") or {}
    params_b = _parse_param_size(details.get("parameter_size"))
    ctx, predict = _tier_for_params(params_b)

    model_info = info.get("model_info") or {}
    max_ctx = None
    for k, v in model_info.items():
        if k.endswith(".context_length") and isinstance(v, int):
            max_ctx = v
            break
    if max_ctx:
        ctx = min(ctx, max_ctx)

    return params_b, ctx, predict


# ==== Env helpers ====
def _env_int(name: str) -> int | None:
    v = os.environ.get(name)
    if not v:
        return None
    try:
        n = int(v)
    except ValueError:
        return None
    return n if n > 0 else None


def _env_bool(name: str) -> bool | None:
    v = os.environ.get(name)
    if v is None:
        return None
    v = v.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    return None


# ==== Client ====
class OllamaClient:
    def __init__(self, model: str, host: str | None = None):
        self.model = model
        if host is None:
            host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.host = host

        env_ctx = _env_int("GREENMELON_NUM_CTX")
        env_predict = _env_int("GREENMELON_NUM_PREDICT")
        self.params_b, probed_ctx, probed_predict = _probe_model(host, model)
        num_ctx = env_ctx or probed_ctx
        num_predict = env_predict or probed_predict

        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.options = {
            "temperature": 0.1,
            "top_p": 0.9,
            "top_k": 20,
            "repeat_penalty": 1.1,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }

        self._client = httpx.AsyncClient(timeout=httpx.Timeout(300.0))

    @property
    def is_small_model(self) -> bool:
        override = _env_bool("GREENMELON_SMALL_MODEL")
        if override is not None:
            return override
        return self.params_b is not None and self.params_b <= SMALL_MODEL_MAX_PARAMS_B

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        options_override: dict | None = None,
    ) -> dict:
        options = (
            self.options
            if not options_override
            else {**self.options, **options_override}
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": "30m",
        }
        if tools:
            payload["tools"] = tools

        r = await self._client.post(f"{self.host}/api/chat", json=payload)
        r.raise_for_status()
        return r.json()

    async def unload(self):
        try:
            await self._client.post(
                f"{self.host}/api/generate",
                json={"model": self.model, "keep_alive": 0},
            )
        except Exception:
            pass

    async def aclose(self):
        await self._client.aclose()
