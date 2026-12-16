"""Minimal REST clients for the frontier model providers.

Deliberately written against the raw HTTP APIs using the standard library
alone, rather than against three vendor SDKs. The harness should run on a
machine with numpy and scikit-learn and nothing else, because every extra
dependency is one more reason a result cannot be reproduced.

API KEYS ARE READ FROM THE ENVIRONMENT AND NEVER FROM A FILE IN THE REPOSITORY,
never logged, and never written into the cache. Set them in the shell that runs
the harness:

    setx ANTHROPIC_API_KEY  ...        (Windows, new shell after)
    export ANTHROPIC_API_KEY=...       (macOS, Linux)
"""

from __future__ import annotations

import json
import os
import re
import time
import http.client
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

TIMEOUT_S = 90
MAX_RETRIES = 5


class ProviderError(RuntimeError):
    pass


@dataclass
class Provider:
    """A named model behind a callable that turns (system, prompt) into text."""

    name: str
    model: str
    # Why the last reply ended, where the API says: "max_tokens" when the
    # output cap cut it off, otherwise None. The runner uses it to tell a
    # truncated reply from an unreadable one.
    last_stop: str | None = field(default=None, init=False, repr=False, compare=False)
    # Tokens the last call was billed for, where the API says: {"input": n, "output": n}.
    last_usage: dict | None = field(default=None, init=False, repr=False, compare=False)
    # The temperature the last successful call carried: 0.0, or None when none was
    # sent (the provider's default applied, including after a model refused one).
    last_temperature: float | None = field(default=None, init=False, repr=False, compare=False)

    def _note_usage(self, usage: dict | None, in_key: str, out_key: str) -> None:
        usage = usage or {}
        if in_key in usage or out_key in usage:
            self.last_usage = {"input": int(usage.get(in_key) or 0), "output": int(usage.get(out_key) or 0)}
        else:
            self.last_usage = None

    def complete(self, system: str, prompt: str) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def _get(self, url: str, headers: dict) -> dict:
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise ProviderError(f"{self.name} HTTP {exc.code}: {detail}") from exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise ProviderError(f"{self.name} network error: {type(exc).__name__}: {exc}") from exc

    # Shared HTTP with retry on rate limits and transient server errors.
    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        last: Exception | None = None
        for attempt in range(MAX_RETRIES):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:400]
                if exc.code in (429, 500, 502, 503, 529):
                    last = ProviderError(f"{self.name} HTTP {exc.code}: {detail}")
                    # Wait as long as the service asks, within reason.
                    try:
                        asked = float(exc.headers.get("retry-after") or 0)
                    except (TypeError, ValueError):
                        asked = 0.0
                    time.sleep(min(max(2 ** attempt, asked), 60))
                    continue
                raise ProviderError(f"{self.name} HTTP {exc.code}: {detail}") from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # URLError, a read that timed out part-way (a bare TimeoutError, which is
                # not a URLError), a dropped connection, or a body that is not JSON.
                last = ProviderError(f"{self.name} network error: {type(exc).__name__}: {exc}")
                time.sleep(min(2 ** attempt, 30))
        raise ProviderError(f"{self.name}: giving up after {MAX_RETRIES} attempts ({last})")


def _key(var: str, provider: str) -> str:
    value = os.environ.get(var, "").strip()
    if not value:
        raise ProviderError(
            f"{provider}: environment variable {var} is not set. "
            f"The harness never reads keys from disk; set it in your shell and re-run."
        )
    return value


@dataclass
class AnthropicProvider(Provider):
    name: str = "anthropic"
    model: str = "claude-haiku-5-5"
    # Current Claude models reason before they answer and that reasoning counts
    # against the cap, so 300 cuts them off before the verdict (as quorum_eval
    # and run_matrix already allow for, at 4000).
    max_tokens: int = 4000
    send_temperature: bool = True

    def _headers(self) -> dict:
        return {
            "content-type": "application/json",
            "x-api-key": _key("ANTHROPIC_API_KEY", "anthropic"),
            "anthropic-version": "2023-06-01",
        }

    def complete(self, system: str, prompt: str) -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.send_temperature:
            payload["temperature"] = 0
        try:
            data = self._post("https://api.anthropic.com/v1/messages", payload, self._headers())
        except ProviderError as exc:
            # Some models reject the temperature parameter outright (HTTP 400).
            if not (self.send_temperature and "HTTP 400" in str(exc) and "temperature" in str(exc)):
                raise
            self.send_temperature = False
            payload.pop("temperature", None)
            data = self._post("https://api.anthropic.com/v1/messages", payload, self._headers())
        self.last_stop = "max_tokens" if data.get("stop_reason") == "max_tokens" else None
        self._note_usage(data.get("usage"), "input_tokens", "output_tokens")
        self.last_temperature = payload.get("temperature")
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "".join(parts)

    def list_models(self) -> list[str]:
        data = self._get("https://api.anthropic.com/v1/models?limit=100", self._headers())
        return [m.get("id", "") for m in data.get("data", [])]


@dataclass
class OpenAIProvider(Provider):
    name: str = "openai"
    model: str = "gpt-4.1"
    max_tokens: int = 300

    def complete(self, system: str, prompt: str) -> str:
        data = self._post(
            "https://api.openai.com/v1/chat/completions",
            {
                "model": self.model,
                "max_completion_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            {
                "content-type": "application/json",
                "authorization": "Bearer " + _key("OPENAI_API_KEY", "openai"),
            },
        )
        choices = data.get("choices") or [{}]
        self.last_stop = "max_tokens" if choices[0].get("finish_reason") == "length" else None
        self._note_usage(data.get("usage"), "prompt_tokens", "completion_tokens")
        return (choices[0].get("message") or {}).get("content") or ""


@dataclass
class AzureOpenAIProvider(Provider):
    """Azure OpenAI through its v1 endpoint. `model` is the DEPLOYMENT name.

    Needs AZURE_OPENAI_ENDPOINT (https://<resource>.openai.azure.com) and
    AZURE_OPENAI_API_KEY in the environment.
    """

    name: str = "azure"
    model: str = "gpt-4.1"
    max_tokens: int = 300

    def _base(self) -> str:
        return _key("AZURE_OPENAI_ENDPOINT", "azure").rstrip("/")

    def _headers(self) -> dict:
        return {"content-type": "application/json", "api-key": _key("AZURE_OPENAI_API_KEY", "azure")}

    def complete(self, system: str, prompt: str) -> str:
        data = self._post(
            self._base() + "/openai/v1/chat/completions",
            {
                "model": self.model,
                "max_completion_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            self._headers(),
        )
        choices = data.get("choices") or [{}]
        self.last_stop = "max_tokens" if choices[0].get("finish_reason") == "length" else None
        self._note_usage(data.get("usage"), "prompt_tokens", "completion_tokens")
        return (choices[0].get("message") or {}).get("content") or ""

    def list_models(self) -> list[str]:
        """Deployment names where the resource will list them, else model ids."""
        out: list[str] = []
        for url in (self._base() + "/openai/deployments?api-version=2023-03-15-preview",
                    self._base() + "/openai/v1/models"):
            try:
                data = self._get(url, self._headers())
            except ProviderError as exc:
                out.append(f"({url.rsplit('/', 1)[-1].split('?')[0]}: {str(exc)[:80]})")
                continue
            tag = "deployment" if "deployments" in url else "model"
            out += [f"{tag}:{d.get('id', '')}" + (f" [{d.get('model')}]" if d.get("model") else "")
                    for d in data.get("data", [])]
        return out


@dataclass
class BedrockProvider(Provider):
    """Amazon Bedrock through the Converse API, with a Bedrock API key.

    Needs AWS_BEARER_TOKEN_BEDROCK in the environment; AWS_REGION is optional
    (us-east-1 by default). `model` is a model id or an inference profile id.
    """

    name: str = "bedrock"
    model: str = "amazon.nova-pro-v1:0"
    max_tokens: int = 300
    send_temperature: bool = True

    def _region(self) -> str:
        return os.environ.get("AWS_REGION", "").strip() or "us-east-1"

    def _headers(self) -> dict:
        return {"content-type": "application/json",
                "authorization": "Bearer " + _key("AWS_BEARER_TOKEN_BEDROCK", "bedrock")}

    def complete(self, system: str, prompt: str) -> str:
        url = (f"https://bedrock-runtime.{self._region()}.amazonaws.com/model/"
               f"{urllib.parse.quote(self.model, safe='')}/converse")
        config: dict = {"maxTokens": self.max_tokens}
        if self.send_temperature:
            config["temperature"] = 0
        payload = {
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": config,
        }
        try:
            data = self._post(url, payload, self._headers())
        except ProviderError as exc:
            if not (self.send_temperature and "HTTP 400" in str(exc) and "temperature" in str(exc).lower()):
                raise
            self.send_temperature = False
            config.pop("temperature", None)
            data = self._post(url, payload, self._headers())
        self.last_stop = "max_tokens" if data.get("stopReason") == "max_tokens" else None
        self._note_usage(data.get("usage"), "inputTokens", "outputTokens")
        self.last_temperature = payload["inferenceConfig"].get("temperature")
        blocks = ((data.get("output") or {}).get("message") or {}).get("content") or []
        return "".join(b.get("text", "") for b in blocks if isinstance(b.get("text"), str))

    def list_models(self) -> list[str]:
        base = f"https://bedrock.{self._region()}.amazonaws.com"
        out: list[str] = []
        try:
            data = self._get(base + "/foundation-models?byOutputModality=TEXT", self._headers())
            out += ["model:" + m.get("modelId", "") for m in data.get("modelSummaries", [])
                    if "TEXT" in (m.get("inputModalities") or [])]
        except ProviderError as exc:
            out.append(f"(foundation-models: {str(exc)[:80]})")
        try:
            data = self._get(base + "/inference-profiles?maxResults=1000", self._headers())
            out += ["profile:" + p.get("inferenceProfileId", "") for p in data.get("inferenceProfileSummaries", [])]
        except ProviderError as exc:
            out.append(f"(inference-profiles: {str(exc)[:80]})")
        return out


@dataclass
class BedrockChatProvider(Provider):
    """Amazon Bedrock through its Chat Completions route, with a Bedrock API key.

    A second road to the same models, for any that the Converse route refuses.
    `model` is an inference profile id. Sends no temperature.
    """

    name: str = "bedrock-chat"
    model: str = "global.amazon.ergo-1.0"
    max_tokens: int = 300
    cap_field: str = "max_completion_tokens"

    def complete(self, system: str, prompt: str) -> str:
        region = os.environ.get("AWS_REGION", "").strip() or "us-east-1"
        url = f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1/chat/completions"
        headers = {"content-type": "application/json",
                   "authorization": "Bearer " + _key("AWS_BEARER_TOKEN_BEDROCK", "bedrock")}
        payload = {"model": self.model, self.cap_field: self.max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": prompt}]}
        try:
            data = self._post(url, payload, headers)
        except ProviderError as exc:
            # Some models take the older name for the output cap.
            if not (self.cap_field == "max_completion_tokens" and "HTTP 400" in str(exc)
                    and "max_completion_tokens" in str(exc)):
                raise
            payload.pop(self.cap_field)
            self.cap_field = "max_tokens"
            payload[self.cap_field] = self.max_tokens
            data = self._post(url, payload, headers)
        choices = data.get("choices") or [{}]
        self.last_stop = "max_tokens" if choices[0].get("finish_reason") == "length" else None
        self._note_usage(data.get("usage"), "prompt_tokens", "completion_tokens")
        return (choices[0].get("message") or {}).get("content") or ""


@dataclass
class GeminiProvider(Provider):
    name: str = "gemini"
    model: str = "gemini-2.5-flash"
    max_tokens: int = 300

    def complete(self, system: str, prompt: str) -> str:
        key = _key("GEMINI_API_KEY", "gemini")
        data = self._post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "maxOutputTokens": self.max_tokens},
            },
            {"content-type": "application/json", "x-goog-api-key": key},
        )
        cands = data.get("candidates") or [{}]
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts)


@dataclass
class FakeProvider(Provider):
    """Deterministic offline provider, for tests and for --dry-run.

    Answers from the fundamentals with a crude rule so that the harness can be
    exercised end to end, and every scorecard path taken, without a network or
    a key. It is not a baseline and is not reported as one.
    """

    name: str = "fake"
    model: str = "rule"
    calls: int = 0

    def complete(self, system: str, prompt: str) -> str:
        self.calls += 1
        gdp = 0.0
        for line in prompt.splitlines():
            if "GDP per capita" in line and "not reported" not in line:
                # The first number on the line; the unit after it varies by panel.
                found = re.search(r"-?\d[\d,]*\.?\d*", line.split(":", 1)[1])
                try:
                    gdp = float(found.group(0).replace(",", "")) if found else 0.0
                except ValueError:
                    gdp = 0.0
        if 8_000 <= gdp <= 16_000:
            return '{"answer": "abstain", "probability_speculative": 0.5, "reason": "boundary"}'
        spec = gdp < 12_000
        p = 0.85 if spec else 0.1
        answer = "speculative" if spec else "investment_grade"
        return f'{{"answer": "{answer}", "probability_speculative": {p}, "reason": "rule"}}'


_REGISTRY = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "azure": AzureOpenAIProvider,
    "bedrock": BedrockProvider,
    "bedrock-chat": BedrockChatProvider,
    "fake": FakeProvider,
}


def get_provider(name: str, model: str | None = None) -> Provider:
    """Build a provider by name, optionally overriding the default model id."""
    try:
        cls = _REGISTRY[name.lower()]
    except KeyError:
        raise ProviderError(
            f"Unknown provider {name!r}. Known: {', '.join(sorted(_REGISTRY))}."
        ) from None
    return cls(model=model) if model else cls()


# Which environment variables each provider needs, for a preflight that stops
# a run before its first call rather than after a thousand identical errors.
REQUIRED_ENV = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY",),
    "azure": ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"),
    "bedrock": ("AWS_BEARER_TOKEN_BEDROCK",),
    "bedrock-chat": ("AWS_BEARER_TOKEN_BEDROCK",),
    "fake": (),
}


def missing_env(name: str) -> list[str]:
    """The variables a provider needs that are not set. Values are never returned."""
    return [v for v in REQUIRED_ENV.get(name.lower(), ()) if not os.environ.get(v, "").strip()]
