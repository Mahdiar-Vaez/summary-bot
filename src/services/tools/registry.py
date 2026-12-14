"""Unified multi-tool directive parser and async executor for all LLM providers."""

from __future__ import annotations

import logging
import re
from typing import Any

from src.services.search.web_search import (
    WebSearchService,
    extract_auto_search_query,
    strip_search_directives,
)
from src.services.summarizer.prompts import sanitize_sensitive_text
from src.services.tools.datetime_calc import (
    convert_date,
    get_iran_datetime,
    parse_reminder_time,
    safe_calculate,
)
from src.services.tools.url_reader import UrlReaderService
from src.services.tools.weather import WeatherService

logger = logging.getLogger(__name__)

_TOOL_DIRECTIVE_RE = re.compile(
    r"\[\[\s*TOOL\s*:\s*([A-Za-z0-9_\-]+)\s*(?:\|\s*([^\n\]]*?))?\s*\]\]",
    re.IGNORECASE,
)


def extract_tool_call(text: str) -> tuple[str, str] | None:
    """Extract `(tool_name, arg)` from either `[[TOOL: name | arg]]` or `[[SEARCH: query]]`."""
    match = _TOOL_DIRECTIVE_RE.search(text or "")
    if match:
        name = match.group(1).strip().lower()
        arg = " ".join((match.group(2) or "").split()).strip()
        return name, arg[:300]

    legacy_query = extract_auto_search_query(text)
    if legacy_query:
        return "search", legacy_query
    return None


def strip_tool_directives(text: str) -> str:
    """Remove all internal `[[TOOL: ...]]` and `[[SEARCH: ...]]` directives from user-visible text."""
    cleaned = _TOOL_DIRECTIVE_RE.sub("", text or "")
    return strip_search_directives(cleaned)


class AgentToolRunner:
    """Dispatches safe built-in tools requested by any LLM provider."""

    def __init__(
        self,
        *,
        web_search: WebSearchService | None = None,
        url_reader: UrlReaderService | None = None,
        weather_service: WeatherService | None = None,
    ) -> None:
        self.web_search = web_search or WebSearchService()
        self.url_reader = url_reader or UrlReaderService()
        self.weather_service = weather_service or WeatherService()

    async def execute(
        self,
        tool_name: str,
        arg: str,
        *,
        language: str = "fa",
        cache: Any = None,
        chat_id: int | str | None = None,
        user_id: int | None = None,
        user_name: str = "",
        username: str | None = None,
    ) -> str:
        """Execute a named tool and return a sanitized text observation for the LLM."""
        name = (tool_name or "").strip().lower()
        clean_arg = (arg or "").strip()

        if name in {"search", "web_search"}:
            if not clean_arg:
                return "عبارت جست‌وجو خالی بود."
            res = await self.web_search.search(clean_arg, language=language)
            return res or "نتیجه مستقیمی از وب یافت نشد؛ بر اساس دانش مطمئن خودت و با شفافیت پاسخ بده."

        if name in {"fetch_url", "url", "read_url"}:
            if not clean_arg:
                return "آدرس لینک ارسال نشد."
            return await self.url_reader.fetch_url(clean_arg)

        if name in {"weather", "forecast"}:
            return await self.weather_service.get_weather(clean_arg or "Tehran")

        if name in {"calc", "calculate", "math"}:
            return safe_calculate(clean_arg)

        if name in {"datetime", "date", "time"}:
            if clean_arg and re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", clean_arg):
                return convert_date(clean_arg)
            return get_iran_datetime()

        if name in {"remember", "memory", "save_memory"}:
            if cache is None or user_id is None or not hasattr(cache, "add_user_memory_fact"):
                return "امکان ذخیره در حافظه کاربر در این چت وجود ندارد."
            scope = "global"
            fact = clean_arg
            if "::" in clean_arg:
                maybe_scope, maybe_fact = clean_arg.split("::", 1)
                if maybe_scope.strip().lower() in {"global", "chat"}:
                    scope = maybe_scope.strip().lower()
                    fact = maybe_fact.strip()
            saved = cache.add_user_memory_fact(
                user_id=user_id,
                fact=fact,
                scope=scope,
                chat_id=chat_id,
                display_name=user_name,
                username=username,
            )
            return (
                f"نکته «{sanitize_sensitive_text(fact)}» در حافظه ({scope}) ذخیره شد."
                if saved
                else "نکته برای ذخیره در حافظه معتبر نبود یا تکراری بود."
            )

        if name in {"remind", "reminder"}:
            if cache is None or chat_id is None or not hasattr(cache, "add_reminder"):
                return "سرویس یادآور در دسترس نیست."
            if "|" in clean_arg:
                time_spec, reminder_text = [part.strip() for part in clean_arg.split("|", 1)]
            elif ";" in clean_arg:
                time_spec, reminder_text = [part.strip() for part in clean_arg.split(";", 1)]
            else:
                parts = clean_arg.split(maxsplit=1)
                time_spec = parts[0] if parts else ""
                reminder_text = parts[1] if len(parts) > 1 else ""
            parsed = parse_reminder_time(time_spec)
            if parsed is None or not reminder_text:
                return "فرمت زمان یادآور نامعتبر بود (نمونه درست: `30m | تماس با مشتری` یا `21:30 | ارسال فایل`)."
            due_utc, human_when = parsed
            added, reason = cache.add_reminder(
                chat_id=chat_id,
                user_id=user_id,
                user_name=user_name,
                username=username,
                text=reminder_text,
                due_at_utc=due_utc,
            )
            if not added:
                return reason or "امکان ثبت یادآور جدید نبود."
            return f"یادآور با موفقیت برای «{human_when}» ثبت شد: {sanitize_sensitive_text(reminder_text)}"

        return f"ابزار «{name}» شناخته‌شده نیست؛ بدون ابزار و با اطلاعات موجود پاسخ بده."
