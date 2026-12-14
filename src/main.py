"""Application entrypoint and provider wiring for Telegram Voice Summary Bot."""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from src.bot.announcements import broadcast_release_announcement
from src.bot.cache import TranscriptCache
from src.bot.formatting import format_telegram_html
from src.bot.handlers import create_bot_router
from src.config import Settings
from src.services.search.web_search import WebSearchService
from src.services.tools.document_reader import DocumentReaderService
from src.services.tools.registry import AgentToolRunner
from src.version import BOT_VERSION
from src.services.stt.base import STTProvider
from src.services.stt.cloudflare_stt import CloudflareWhisperProvider
from src.services.stt.gemini_stt import GeminiAudioSTTProvider
from src.services.stt.groq_stt import GroqWhisperProvider
from src.services.stt.manager import STTManager
from src.services.summarizer.base import SummarizerProvider
from src.services.summarizer.gemini_llm import GeminiSummarizerProvider
from src.services.summarizer.groq_llm import GroqSummarizerProvider
from src.services.summarizer.manager import SummarizerManager
from src.services.summarizer.openai_compatible import OpenAICompatibleSummarizerProvider
from src.services.summarizer.openrouter_llm import OpenRouterSummarizerProvider
from src.services.tts.base import TTSProvider
from src.services.tts.edge_tts_provider import EdgeTTSProvider
from src.services.tts.gemini_tts import GeminiTTSProvider
from src.services.tts.google_tts import GoogleTranslateTTSProvider
from src.services.tts.manager import TTSManager

GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
)

GEMINI_TTS_MODELS = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
)


def build_stt_manager(settings: Settings) -> STTManager:
    """Build STTManager fallback chain from configured credentials."""
    providers: list[STTProvider] = []
    if settings.groq_api_key and settings.groq_api_key.strip():
        providers.append(GroqWhisperProvider(api_key=settings.groq_api_key.strip()))
    if settings.gemini_api_key and settings.gemini_api_key.strip():
        gkey = settings.gemini_api_key.strip()
        for model_name in GEMINI_FALLBACK_MODELS:
            providers.append(GeminiAudioSTTProvider(api_key=gkey, model=model_name))
    if (
        settings.cloudflare_account_id
        and settings.cloudflare_account_id.strip()
        and settings.cloudflare_api_token
        and settings.cloudflare_api_token.strip()
    ):
        providers.append(
            CloudflareWhisperProvider(
                account_id=settings.cloudflare_account_id.strip(),
                api_token=settings.cloudflare_api_token.strip(),
            )
        )
    return STTManager(providers)


def build_summarizer_manager(settings: Settings) -> SummarizerManager:
    """Build SummarizerManager fallback chain (Gemini -> Custom Fallback LLM -> Groq -> OpenRouter)."""
    providers: list[SummarizerProvider] = []
    if settings.gemini_api_key and settings.gemini_api_key.strip():
        gkey = settings.gemini_api_key.strip()
        for model_name in GEMINI_FALLBACK_MODELS:
            providers.append(GeminiSummarizerProvider(api_key=gkey, model=model_name))
    if (
        settings.fallback_llm_api_key
        and settings.fallback_llm_api_key.strip()
        and settings.fallback_llm_base_url
        and settings.fallback_llm_base_url.strip()
    ):
        fkey = settings.fallback_llm_api_key.strip()
        furl = settings.fallback_llm_base_url.strip()
        fmodels = [m.strip() for m in (settings.fallback_llm_models or "").split(",") if m.strip()]
        if not fmodels:
            fmodels = ["deepseek-v4.1-flash-1017"]
        for model_name in fmodels:
            providers.append(
                OpenAICompatibleSummarizerProvider(
                    api_key=fkey,
                    base_url=furl,
                    model=model_name,
                    name="intern-ai",
                )
            )
    if settings.groq_api_key and settings.groq_api_key.strip():
        providers.append(GroqSummarizerProvider(api_key=settings.groq_api_key.strip()))
    if settings.openrouter_api_key and settings.openrouter_api_key.strip():
        providers.append(
            OpenRouterSummarizerProvider(api_key=settings.openrouter_api_key.strip())
        )
    return SummarizerManager(providers)


def build_tts_manager(settings: Settings | None = None) -> TTSManager:
    """Build TTSManager fallback chain (Gemini 3.8/3.1 Flash TTS -> Edge Neural TTS -> Google TTS)."""
    providers: list[TTSProvider] = []
    if settings is not None and settings.gemini_api_key and settings.gemini_api_key.strip():
        gkey = settings.gemini_api_key.strip()
        for tts_model in GEMINI_TTS_MODELS:
            providers.append(GeminiTTSProvider(api_key=gkey, model=tts_model))
    providers.append(EdgeTTSProvider())
    providers.append(GoogleTranslateTTSProvider())
    return TTSManager(providers)


def build_cache(settings: Settings) -> TranscriptCache:
    """Create and configure persistent bounded TranscriptCache."""
    return TranscriptCache(
        ttl_seconds=settings.transcript_cache_ttl_seconds,
        max_items=settings.transcript_cache_max_items,
        persistence_path="data/chat_history.json",
        feedback_path="data/feedbacks.json",
        admin_config_path="data/admin_config.json",
        admin_chat_id=settings.admin_chat_id,
        users_stats_path="data/users_stats.json",
        user_memory_path="data/user_memory.json",
        chat_sessions_path="data/chat_sessions.json",
        reminders_path="data/reminders.json",
        release_state_path="data/release_state.json",
        rate_limit_max_requests=settings.chat_rate_limit_max_requests,
        rate_limit_window_seconds=settings.chat_rate_limit_window_seconds,
    )


def build_dispatcher(
    settings: Settings, *, cache: TranscriptCache | None = None
) -> Dispatcher:
    """Create and configure the aiogram Dispatcher."""
    stt_manager = build_stt_manager(settings)
    summarizer_manager = build_summarizer_manager(settings)
    tts_manager = build_tts_manager(settings)
    active_cache = cache if cache is not None else build_cache(settings)
    web_search = WebSearchService()
    dp = Dispatcher()
    dp.include_router(
        create_bot_router(
            stt_manager=stt_manager,
            summarizer_manager=summarizer_manager,
            cache=active_cache,
            tts_manager=tts_manager,
            max_file_size_mb=settings.max_file_size_mb,
            web_search=web_search,
            tool_runner=AgentToolRunner(web_search=web_search),
            doc_reader=DocumentReaderService(),
        )
    )
    return dp


async def configure_bot_profile(bot: Bot) -> None:
    """Register bot commands, description, and short description on Telegram."""
    short_description = (
        f"🤖 دستیار هوشمند v{BOT_VERSION}: تحلیل عکس، PDF و لینک + خلاصه ویس/گروه + ابزارهای دقیق و یادآور"
    )
    description = (
        f"🤖 دستیار چندرسانه‌ای و خلاصه‌ساز هوشمند @vaez_summary_bot (نسخه {BOT_VERSION})\n\n"
        "📌 قابلیت‌های اصلی:\n"
        "• 🖼️ تحلیل عکس، اسکرین‌شات و رسید (ارسال در پیوی یا ریپلای /ask در گروه)\n"
        "• 📄 خواندن PDF، فایل متنی و لینک مقالات\n"
        "• 🎙️ خلاصه ویس و پیام‌های گروه (/summary و /chat_summary)\n"
        "• 🧰 قیمت لحظه‌ای، آب‌وهوا، ماشین‌حساب، تاریخ شمسی، /memory و /remind\n\n"
        "📖 راهنمای کامل: /help"
    )
    try:
        await bot.set_my_short_description(short_description=short_description)
        await bot.set_my_description(description=description)
        await bot.set_my_commands(
            [
                BotCommand(
                    command="help",
                    description="راهنمای کامل و مثال‌های نسخه ۱.۱",
                ),
                BotCommand(
                    command="ask",
                    description="پرسش هوشمند، خواندن لینک و تحلیل عکس/PDF در گروه",
                ),
                BotCommand(
                    command="summary",
                    description="خلاصه ویس یا فایل (با ریپلای) یا پیام‌های اخیر",
                ),
                BotCommand(
                    command="chat_summary",
                    description="خلاصه‌سازی ۱۰ تا ۲۵۰ پیام آخر گروه یا چنل",
                ),
                BotCommand(
                    command="memory",
                    description="مشاهده یا پاک‌سازی حافظه کاربردی شما",
                ),
                BotCommand(
                    command="remind",
                    description="ثبت یا مشاهده یادآور زمان‌دار (مثلاً /remind 30m تماس)",
                ),
                BotCommand(
                    command="vibe",
                    description="خلاصه محترمانه سبک گفتگوی اعضای چت",
                ),
                BotCommand(
                    command="summary_50",
                    description="خلاصه‌سازی سریع ۵۰ پیام آخر",
                ),
                BotCommand(
                    command="summary_100",
                    description="خلاصه‌سازی سریع ۱۰۰ پیام آخر",
                ),
                BotCommand(
                    command="reset_chat",
                    description="پاک‌سازی حافظه گفتگوی همین چت",
                ),
                BotCommand(
                    command="stats",
                    description="آمار کاربران فعال و وضعیت سرویس (مخصوص ادمین)",
                ),
                BotCommand(
                    command="feedbacks",
                    description="مشاهده آمار بازخوردها (مخصوص ادمین)",
                ),
                BotCommand(
                    command="start",
                    description="معرفی ربات و شروع کار",
                ),
            ]
        )
    except Exception as exc:  # noqa: BLE001
        logging.warning("Could not update Telegram bot profile metadata: %s", exc)


async def _deliver_due_reminders_once(bot: Bot, cache: TranscriptCache) -> None:
    """Deliver all reminders due up to now safely."""
    for rem in cache.pop_due_reminders():
        chat_raw = rem.get("chat_id")
        try:
            chat_id: int | str = int(chat_raw)
        except (TypeError, ValueError):
            chat_id = str(chat_raw)
        username = rem.get("username")
        mention = f"@{username}" if username else str(rem.get("user_name") or "کاربر")
        msg_text = format_telegram_html(
            f"⏰ **یادآور برای {mention}:**\n{rem.get('text', '')}"
        )
        try:
            await bot.send_message(chat_id=chat_id, text=msg_text)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Failed to deliver reminder %s to %s: %s", rem.get("id"), chat_id, exc)


async def _reminder_worker(bot: Bot, cache: TranscriptCache) -> None:
    """Background loop checking due reminders every 15 seconds."""
    while True:
        try:
            await _deliver_due_reminders_once(bot, cache)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logging.warning("Reminder worker iteration error: %s", exc)
        await asyncio.sleep(15)


async def main() -> None:
    """Run the Telegram bot using long polling."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    # Prevent httpx/httpcore INFO logs from printing full request URLs or tokens in container logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    settings = Settings()
    if not settings.has_any_stt_provider():
        raise RuntimeError(
            "No STT provider configured! Set GEMINI_API_KEY, GROQ_API_KEY, "
            "or CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN in your .env file."
        )
    if not settings.has_any_llm_provider():
        raise RuntimeError(
            "No LLM provider configured! Set GEMINI_API_KEY, GROQ_API_KEY, "
            "OPENROUTER_API_KEY, or FALLBACK_LLM_API_KEY + FALLBACK_LLM_BASE_URL in your .env file."
        )

    bot = Bot(
        token=settings.telegram_bot_token.strip(),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    async with bot:
        await bot.delete_webhook(drop_pending_updates=False)
        await configure_bot_profile(bot)
        cache = build_cache(settings)
        dp = build_dispatcher(settings, cache=cache)
        if settings.auto_announce_release and not cache.has_announced_version(BOT_VERSION):
            logging.info("Broadcasting v%s release announcement to recorded chats...", BOT_VERSION)
            await broadcast_release_announcement(bot, cache, version=BOT_VERSION)
        reminder_task = asyncio.create_task(_reminder_worker(bot, cache))
        logging.info("Starting Telegram Voice Summary Bot v%s...", BOT_VERSION)
        try:
            await dp.start_polling(bot)
        finally:
            reminder_task.cancel()
            try:
                await reminder_task
            except asyncio.CancelledError:
                pass


if __name__ == "__main__":
    asyncio.run(main())
