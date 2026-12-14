"""Versioned release announcement text and idempotent group/chat broadcast helper."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.bot.cache import TranscriptCache
from src.bot.formatting import format_telegram_html
from src.version import BOT_VERSION

logger = logging.getLogger(__name__)


def build_release_announcement_text(version: str = BOT_VERSION) -> str:
    """Build a crisp, polite Persian release announcement highlighting v1.1 features."""
    return (
        f"✨ **به‌روزرسانی ربات هوشمند @vaez_summary_bot به نسخه {version}**\n\n"
        "سلام! ربات با قابلیت‌های جدید و لحنی دقیق‌تر، مؤدب‌تر و خلاصه‌تر آماده کمک به شماست:\n\n"
        "• 🖼️ **درک و تحلیل تصویر:** ارسال عکس، اسکرین‌شات یا رسید برای خلاصه، ترجمه یا استخراج متن\n"
        "• 📄 **خواندن `PDF` و فایل متنی:** ارسال فایل (یا ریپلای با `/ask` در گروه) برای خلاصه‌سازی و پرسش‌وپاسخ\n"
        "• 🔗 **لینک‌خوان و وب‌سرچ زنده:** خلاصه خودکار لینک مقالات + قیمت لحظه‌ای ارز، طلا و رمزارز\n"
        "• 🧰 **ابزارهای دقیق:** آب‌وهوای زنده شهرها، ماشین‌حساب دقیق، ساعت و تاریخ شمسی\n"
        "• 🧠 **حافظه کاربردی و شفاف (`/memory`):** شناخت بهتر نیازهای شما با کنترل کامل پاک‌سازی\n"
        "• ⏰ **یادآور هوشمند (`/remind`):** ثبت یادآور زمان‌دار مثلاً `/remind 30m تماس با مشتری`\n\n"
        "💡 **استفاده در گروه:** روی هر پیام، عکس، ویس یا PDF ریپلای بزنید و `/ask` یا `@vaez_summary_bot` را بفرستید.\n"
        "📖 راهنمای کامل: `/help`"
    )


async def broadcast_release_announcement(
    bot: Any,
    cache: TranscriptCache,
    *,
    version: str = BOT_VERSION,
    include_private: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Broadcast v1.1 release notes once to all recorded chats with rate throttling."""
    if not force and cache.has_announced_version(version):
        logger.info("Release v%s announcement already sent previously; skipping.", version)
        return {"skipped": True, "sent": 0, "failed": 0, "total": 0}

    targets = cache.get_broadcast_chats(include_private=include_private)
    html_text = format_telegram_html(build_release_announcement_text(version))

    sent_ids: list[str] = []
    failed_details: list[dict[str, str]] = []

    for cid, ctype, title in targets:
        try:
            target_id: int | str = int(cid)
        except ValueError:
            target_id = cid
        try:
            await bot.send_message(chat_id=target_id, text=html_text)
            sent_ids.append(str(cid))
            logger.info("Sent v%s announcement to %s (%s: %s)", version, cid, ctype, title)
        except Exception as exc:  # noqa: BLE001
            failed_details.append({"chat_id": str(cid), "title": title, "error": str(exc)[:120]})
            logger.warning("Failed v%s announcement for %s (%s): %s", version, cid, title, exc)
        await asyncio.sleep(0.25)

    stats = {
        "total": len(targets),
        "sent": len(sent_ids),
        "failed": len(failed_details),
        "sent_ids": sent_ids,
        "failed_details": failed_details,
    }
    cache.mark_version_announced(version, stats)
    return stats
