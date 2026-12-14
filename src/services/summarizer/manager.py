"""LLM Summarizer and Chat Q&A Fallback Chain Manager."""

from __future__ import annotations

import inspect
import logging
from typing import Callable, Awaitable, Sequence

from src.exceptions import ProviderChainExhaustedError, ProviderError
from src.services.http_utils import redact_secrets
from src.services.summarizer.base import SummarizerProvider, SummaryResult

logger = logging.getLogger(__name__)


class SummarizerManager:
    """Orchestrates LLM summarizer & chat providers with automatic failover."""

    def __init__(self, providers: Sequence[SummarizerProvider]) -> None:
        self.providers = list(providers)

    async def _run_chain(
        self, caller: Callable[[SummarizerProvider], Awaitable[SummaryResult]]
    ) -> SummaryResult:
        errors: list[str] = []
        for provider in self.providers:
            try:
                result = await caller(provider)
                cleaned = result.summary.strip()
                if not cleaned:
                    raise ProviderError("Provider returned whitespace-only response")
                return SummaryResult(
                    summary=cleaned,
                    language=result.language,
                    provider=result.provider,
                )
            except Exception as exc:  # noqa: BLE001
                safe_exc = redact_secrets(str(exc))
                err_msg = f"{provider.name}: {safe_exc}"
                logger.warning("LLM provider %s failed: %s", provider.name, safe_exc)
                errors.append(err_msg)

        raise ProviderChainExhaustedError(errors)

    async def summarize(
        self, transcript: str, speaker_name: str, language: str
    ) -> SummaryResult:
        """Try each provider in order until one returns a non-empty summary."""
        return await self._run_chain(
            lambda p: p.summarize(
                transcript=transcript,
                speaker_name=speaker_name,
                language=language,
            )
        )

    async def chat(
        self,
        chat_history: str,
        session_turns: list[tuple[str, str]],
        question: str,
        asker_name: str,
        mode: str = "chat",
        language: str = "fa",
        web_context: str | None = None,
        user_profile: str | None = None,
    ) -> SummaryResult:
        """Try each provider in order to generate an isolated chat Q&A or personality response."""

        def _invoke(p: SummarizerProvider) -> Awaitable[SummaryResult]:
            sig = inspect.signature(p.chat)
            has_varkw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in sig.parameters.values()
            )
            accepts_web = "web_context" in sig.parameters or has_varkw
            accepts_profile = "user_profile" in sig.parameters or has_varkw

            kwargs: dict[str, object] = {
                "chat_history": chat_history,
                "session_turns": session_turns,
                "question": question,
                "asker_name": asker_name,
                "mode": mode,
                "language": language,
            }
            if accepts_web:
                kwargs["web_context"] = web_context
            elif web_context:
                kwargs["question"] = f"{question}\n\n[نتایج ابزارها]:\n{web_context}"

            if accepts_profile:
                kwargs["user_profile"] = user_profile
            elif user_profile:
                kwargs["question"] = f"[پروفایل کاربر]: {user_profile}\n\n{kwargs['question']}"

            return p.chat(**kwargs)  # type: ignore[arg-type]

        return await self._run_chain(_invoke)

    async def analyze_media(
        self,
        *,
        data: bytes,
        mime_type: str,
        prompt: str,
        language: str = "fa",
        system_prompt: str | None = None,
    ) -> SummaryResult:
        """Try multimodal-capable providers (e.g. Gemini) in order to analyze an image or PDF."""
        errors: list[str] = []
        media_providers = [p for p in self.providers if hasattr(p, "analyze_media")]
        if not media_providers:
            raise ProviderChainExhaustedError(["No multimodal vision/PDF provider configured"])

        for provider in media_providers:
            try:
                result = await provider.analyze_media(  # type: ignore[attr-defined]
                    data=data,
                    mime_type=mime_type,
                    prompt=prompt,
                    language=language,
                    system_prompt=system_prompt,
                )
                cleaned = result.summary.strip()
                if not cleaned:
                    raise ProviderError("Provider returned empty media analysis")
                return SummaryResult(
                    summary=cleaned,
                    language=result.language,
                    provider=result.provider,
                )
            except Exception as exc:  # noqa: BLE001
                safe_exc = redact_secrets(str(exc))
                logger.warning("Multimodal provider %s failed: %s", provider.name, safe_exc)
                errors.append(f"{provider.name}: {safe_exc}")

        raise ProviderChainExhaustedError(errors)
