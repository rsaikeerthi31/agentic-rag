"""One small interface over the two supported LLM providers: Claude and Groq."""
import hashlib
import os
from typing import TypeVar

import anthropic
import groq
from dotenv import dotenv_values
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from rag import config

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """An LLM problem with a message that can be shown to the user."""


KEY_NAMES = {"claude": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY"}
ENV_FILE = config.ROOT / ".env"


def setting(name: str) -> str:
    """Read a setting from .env each time, so edits apply without a restart.

    A variable set in the environment is used when .env does not have the name.
    Surrounding spaces and quotes are removed.
    """
    value = dotenv_values(ENV_FILE).get(name) if ENV_FILE.exists() else None
    if value is None:
        value = os.getenv(name)
    return (value or "").strip().strip("'\"").strip()


def api_key(provider: str) -> str:
    key = setting(KEY_NAMES[provider])
    if not key or "your" in key.lower() or " " in key:
        return ""  # empty, or still the example placeholder
    return key


def choose_provider() -> str:
    """Return "claude" or "groq" from LLM_PROVIDER, or from whichever key is set."""
    where = f"the .env file at {ENV_FILE}"
    wanted = setting("LLM_PROVIDER").lower()
    if wanted:
        if wanted not in KEY_NAMES:
            raise LLMError(f"LLM_PROVIDER must be claude or groq, not '{wanted}'. Fix it in {where}.")
        if not api_key(wanted):
            raise LLMError(f"LLM_PROVIDER is {wanted}, but {KEY_NAMES[wanted]} has no key. "
                           f"Add it in {where}, save, and refresh the page.")
        return wanted
    for provider in KEY_NAMES:
        if api_key(provider):
            return provider
    raise LLMError(f"No API key found. Add GROQ_API_KEY=your-key or ANTHROPIC_API_KEY=your-key "
                   f"to {where}, save, and refresh the page.")


def fingerprint() -> str:
    """Changes whenever the provider, model or key changes, so the app can rebuild."""
    provider = choose_provider()
    model = model_for(provider)
    return hashlib.sha256(f"{provider}|{model}|{api_key(provider)}".encode()).hexdigest()


def model_for(provider: str) -> str:
    if provider == "claude":
        return setting("CLAUDE_MODEL") or config.CLAUDE_MODEL
    return setting("GROQ_MODEL") or config.GROQ_MODEL


class LLM:
    """`decide` returns a filled-in Pydantic model, `write` returns text."""

    def __init__(self):
        self.provider = choose_provider()
        self.model = model_for(self.provider)
        self._key = api_key(self.provider)
        self._fast = self._make("low")        # routing, grading, query rewriting
        self._careful = self._make("medium")  # final answers

    def _make(self, effort: str):
        if self.provider == "claude":
            extra = {}
            if "haiku" not in self.model:
                # If a safety classifier wrongly declines a request, the API retries
                # it on another Claude model instead of returning a refusal.
                extra = {"betas": ["server-side-fallback-2026-07-01"],
                         "model_kwargs": {"fallbacks": "default"}}
            return ChatAnthropic(model=self.model, api_key=self._key, max_tokens=16000,
                                 output_config={"effort": effort}, **extra)
        # Of Groq's models, only gpt-oss is known to accept these effort levels.
        extra = {"reasoning_effort": effort} if "gpt-oss" in self.model else {}
        # Kept low because Groq's smaller plans have tight per-minute token limits.
        return ChatGroq(model=self.model, api_key=self._key, temperature=0, max_tokens=3000,
                        max_retries=4, **extra)

    def decide(self, schema: type[T], system: str, user: str) -> T:
        if self.provider == "claude":
            options = {"method": "json_schema"}
        elif "gpt-oss" in self.model:
            options = {"method": "json_schema", "strict": True}
        else:
            options = {"method": "function_calling"}
        chain = self._fast.with_structured_output(schema, include_raw=True, **options)
        result = self._call(chain, system, user)
        self._check_stop(result["raw"])
        if result["parsed"] is None:
            raise LLMError("The model returned a malformed decision. Please try again.")
        return result["parsed"]

    def write(self, system: str, user: str) -> str:
        message = self._call(self._careful, system, user)
        self._check_stop(message)
        text = str(message.text).strip()
        if not text:
            raise LLMError("The model returned an empty answer. Please try again.")
        return text

    @staticmethod
    def _check_stop(message) -> None:
        meta = message.response_metadata
        reason = meta.get("stop_reason") or meta.get("finish_reason")
        if reason == "refusal":
            raise LLMError("The model declined to answer this question.")
        if reason in ("max_tokens", "length"):
            raise LLMError("The model's reply was cut off. Try a narrower question.")

    def _call(self, runnable, system: str, user: str):
        try:
            return runnable.invoke([SystemMessage(system), HumanMessage(user)])
        except (anthropic.AuthenticationError, groq.AuthenticationError) as exc:
            raise LLMError(f"The {self.provider} API key was rejected. Put a valid key in "
                           f"{ENV_FILE}, save, and refresh the page.") from exc
        except (anthropic.NotFoundError, groq.NotFoundError) as exc:
            raise LLMError(f"Model '{self.model}' is not available to this API key.") from exc
        except (anthropic.RateLimitError, groq.RateLimitError) as exc:
            raise LLMError("Rate limit reached. Wait a minute and try again.") from exc
        except (anthropic.APIStatusError, groq.APIStatusError) as exc:
            raise LLMError(f"The {self.provider} API returned an error: {exc.message}") from exc
        except (anthropic.APIConnectionError, groq.APIConnectionError) as exc:
            raise LLMError(f"Could not reach the {self.provider} API. Check your connection.") from exc
