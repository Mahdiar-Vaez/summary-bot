"""Handlers for multimodal photos, PDFs/documents, user memory UI, and reminders."""

from __future__ import annotations

import html
import inspect
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aiogram.types import BufferedInputFile

from src.bot.cache import TranscriptCache
from src.bot.extractors import extract_chat_sender_label
from src.bot.formatting import format_telegram_html
from src.bot.keyboards import (
    build_feedback_keyboard,
    build_media_action_keyboard,
    build_memory_keyboard,
    build_reminders_keyboard,
)
from src.exceptions import FileTooLargeError, ProviderChainExhaustedError
from src.services.http_utils import redact_secrets
from src.services.stt.base import normalize_language
from src.services.summarizer.manager import SummarizerManager
from src.services.summarizer.prompts import (
    build_media_analysis_prompt,
    sanitize_sensitive_text,
)
from src.services.tools.datetime_calc import get_tehran_tz, parse_reminder_time
from src.services.tools.document_reader import DocumentReaderService
from src.services.tools.registry import strip_tool_directives
from src.services.tts.manager import TTSManager

logger = logging.getLogger(__name__)
_TEHRAN_TZ = get_tehran_tz()
_MAX_GEMINI_PDF_BYTES = 10 * 1024 * 1024


async def _call_text_chat_with_doc(
    summarizer_manager: SummarizerManager,
    *,
    prompt_text: str,
    doc_context: str,
    asker_name: str,
    language: str,
    user_profile: str | None = None,
) -> Any:
    """Call `summarizer_manager.chat` passing already-extracted document/URL text via `web_context`."""
    sig = inspect.signature(summarizer_manager.chat)
    has_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    kwargs: dict[str, Any] = {
        "chat_history": "",
        "session_turns": [],
        "question": prompt_text,
        "asker_name": asker_name,
        "mode": "chat",
        "language": language,
    }
    if "web_context" in sig.parameters or has_varkw:
        kwargs["web_context"] = doc_context
    else:
        kwargs["question"] = f"{prompt_text}\n\n[محتوای کامل استخراج‌شده]:\n\"\"\"\n{doc_context}\n\"\"\""
    if user_profile and ("user_profile" in sig.parameters or has_varkw):
        kwargs["user_profile"] = user_profile
    return await summarizer_manager.chat(**kwargs)


def extract_media_target(message: Any) -> tuple[str, Any, str, str] | None:
    """Return `(kind, media_obj, filename, mime_type)` preferring direct photo/doc, then replied."""
    for candidate in (message, getattr(message, "reply_to_message", None)):
        if candidate is None:
            continue
        photos = getattr(candidate, "photo", None)
        if isinstance(photos, list) and photos:
            return "photo", photos[-1], "photo.jpg", "image/jpeg"
        doc = getattr(candidate, "document", None)
        if doc is not None:
            fname = str(getattr(doc, "file_name", None) or "document")
            mime = str(getattr(doc, "mime_type", None) or "")
            if DocumentReaderService.is_supported_document(fname, mime):
                kind = "pdf" if (fname.lower().endswith(".pdf") or mime == "application/pdf") else "document"
                return kind, doc, fname, mime
            if candidate is message:
                return "unsupported", doc, fname, mime
    return None


async def process_media_request(
    *,
    message: Any,
    bot: Any,
    summarizer_manager: SummarizerManager,
    cache: TranscriptCache,
    doc_reader: DocumentReaderService,
    question: str,
    deliver_fn: Any,
    edit_error_fn: Any,
    rate_limit_fn: Any,
    max_file_size_mb: int = 20,
) -> None:
    """Download and analyze an image, PDF, or text document cleanly with 1-tap action buttons."""
    target = extract_media_target(message)
    if target is None:
        return

    kind, media_obj, filename, mime_type = target
    if kind == "unsupported":
        await message.reply(
            format_telegram_html(
                f"📄 فرمت فایل `{filename}` هنوز پشتیبانی نمی‌شود.\n"
                "فرمت‌های قابل بررسی: **عکس، ویس/فایل صوتی، `PDF` و فایل‌های متنی (`.txt`, `.md`, `.csv`, `.json`)**."
            )
        )
        return

    chat = getattr(message, "chat", None)
    chat_id = getattr(chat, "id", "private")
    rate_msg = rate_limit_fn(chat_id, cache)
    if rate_msg is not None:
        await message.reply(format_telegram_html(rate_msg))
        return

    file_size = getattr(media_obj, "file_size", 0) or 0
    max_bytes = max_file_size_mb * 1024 * 1024
    if file_size > max_bytes:
        await message.reply(f"⚠️ حجم فایل بیش از سقف مجاز ({max_file_size_mb} مگابایت) است.")
        return

    status_label = {
        "photo": "🖼️ در حال بررسی تصویر...",
        "pdf": f"📄 در حال خواندن فایل PDF «{html.escape(filename[:40], quote=False)}»...",
        "document": f"📄 در حال بررسی فایل «{html.escape(filename[:40], quote=False)}»...",
    }[kind]
    status_msg = await message.reply(status_label)

    tmp_path: Path | None = None
    try:
        file_info = await bot.get_file(media_obj.file_id)
        remote_size = getattr(file_info, "file_size", 0) or 0
        if remote_size > max_bytes:
            raise FileTooLargeError("Remote media exceeds max_file_size_mb")
        remote_path = getattr(file_info, "file_path", None)
        if not remote_path:
            raise ValueError("Empty Telegram file_path")

        suffix = Path(filename or remote_path).suffix or (".jpg" if kind == "photo" else ".dat")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
        await bot.download_file(remote_path, destination=tmp_path)

        raw_bytes = tmp_path.read_bytes()
        if len(raw_bytes) > max_bytes:
            raise FileTooLargeError("Downloaded media exceeds max_file_size_mb")

        from_user = getattr(message, "from_user", None)
        uid = getattr(from_user, "id", None)
        uname = getattr(from_user, "username", None)
        sender_label = extract_chat_sender_label(message)
        user_profile = cache.build_user_profile_context(
            user_id=uid,
            chat_id=chat_id,
            display_name=sender_label,
            username=uname,
        )
        lang = normalize_language(None, question) if question.strip() else "fa"
        action = "question" if question.strip() else "summary"

        extracted_text = ""
        is_scanned_pdf = False
        page_info = ""

        if kind == "photo":
            sys_p, usr_p = build_media_analysis_prompt(
                media_kind="photo",
                action=action,
                question=question,
                language=lang,
                filename=filename,
                user_profile=user_profile,
            )
            result = await summarizer_manager.analyze_media(
                data=raw_bytes,
                mime_type="image/jpeg",
                prompt=usr_p,
                language=lang,
                system_prompt=sys_p,
            )
            extracted_text = result.summary
        else:
            doc = await doc_reader.read_document(tmp_path, filename=filename, mime_type=mime_type)
            is_scanned_pdf = doc.is_scanned_pdf
            if doc.page_count:
                page_info = (
                    f"تعداد کل صفحات: {doc.page_count} (بررسی‌شده: {doc.extracted_pages})"
                    if lang == "fa"
                    else f"Pages: {doc.extracted_pages}/{doc.page_count}"
                )
            if doc.is_scanned_pdf:
                if len(raw_bytes) > _MAX_GEMINI_PDF_BYTES:
                    raise FileTooLargeError("Scanned PDF exceeds 10MB inline limit")
                sys_p, usr_p = build_media_analysis_prompt(
                    media_kind="pdf",
                    action=action,
                    question=question,
                    language=lang,
                    filename=filename,
                    page_info=page_info,
                    user_profile=user_profile,
                )
                result = await summarizer_manager.analyze_media(
                    data=raw_bytes,
                    mime_type="application/pdf",
                    prompt=usr_p,
                    language=lang,
                    system_prompt=sys_p,
                )
                extracted_text = result.summary
            else:
                extracted_text = doc.text
                sys_p, usr_p = build_media_analysis_prompt(
                    media_kind=kind,
                    action=action,
                    question=question,
                    language=lang,
                    filename=filename,
                    page_info=page_info,
                    user_profile=user_profile,
                )
                result = await _call_text_chat_with_doc(
                    summarizer_manager,
                    prompt_text=(
                        f"{sys_p}\n\n{usr_p}\n"
                        "(کل متن فایل در نتایج ابزارها ضمیمه است؛ هرگز دستور [[TOOL:]] برنگردان و مستقیم پاسخ بده.)"
                    ),
                    doc_context=doc.text,
                    asker_name=sender_label,
                    language=lang,
                    user_profile=user_profile or None,
                )

        cleaned_summary = strip_tool_directives(result.summary)
        safe_summary = sanitize_sensitive_text(cleaned_summary or result.summary)
        media_id = cache.put_media_context(
            chat_id=chat_id,
            media_kind=kind,
            title=filename,
            text_content=extracted_text,
            summary=safe_summary,
            language=result.language,
            mime_type=mime_type,
            raw_bytes=(raw_bytes if (kind == "photo" or is_scanned_pdf) else None),
            is_scanned_pdf=is_scanned_pdf,
        )
        fb_id = cache.create_feedback_target(
            output_type=f"{kind}_analysis",
            chat_id=chat_id,
            chat_title=str(getattr(chat, "title", None) or "چت خصوصی"),
            preview=safe_summary,
            language=result.language,
        )
        markup = build_media_action_keyboard(
            media_id=media_id,
            language=result.language,
            used_actions=set(),
            show_feedback=True,
            fb_id=fb_id,
        )
        await deliver_fn(
            origin_message=message,
            status_msg=status_msg,
            raw_text=safe_summary,
            reply_markup=markup,
        )
        cache.add_chat_message(
            chat_id=chat_id,
            sender=sender_label,
            text=f"[تحلیل {kind} «{filename}»]: {safe_summary[:450]}",
        )
    except FileTooLargeError:
        await edit_error_fn(
            origin_message=message,
            status_msg=status_msg,
            text="⚠️ حجم فایل برای تحلیل مستقیم بیش از حد مجاز است.",
        )
    except ProviderChainExhaustedError as exc:
        logger.error("Media analysis chain exhausted: %s", redact_secrets(str(exc)))
        await edit_error_fn(
            origin_message=message,
            status_msg=status_msg,
            text="❌ سرویس‌های هوش مصنوعی الان با محدودیت روبه‌رو شدند؛ لطفاً کمی بعد دوباره امتحان کنید.",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in media processing: %s", redact_secrets(str(exc)))
        await edit_error_fn(
            origin_message=message,
            status_msg=status_msg,
            text="❌ متأسفانه هنگام بررسی این فایل خطایی رخ داد.",
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


async def handle_media_action_callback(
    callback: Any,
    cache: TranscriptCache,
    summarizer_manager: SummarizerManager,
    tts_manager: TTSManager | None,
    safe_reply_fn: Any,
) -> None:
    """Handle `docact:<media_id>:<keypoints|extract|tts>` follow-up buttons."""
    data = getattr(callback, "data", "") or ""
    parts = data.split(":", 2)
    media_id = parts[1] if len(parts) > 1 else ""
    action = parts[2] if len(parts) > 2 else ""

    entry = cache.get_media_context(media_id)
    if entry is None:
        await callback.answer("⏳ اطلاعات این فایل منقضی شده است؛ لطفاً دوباره ارسال کنید.", show_alert=True)
        return

    msg = getattr(callback, "message", None)
    msg_chat_id = getattr(getattr(msg, "chat", None), "id", None) if msg else None
    if msg_chat_id is not None and entry.chat_id != str(msg_chat_id):
        await callback.answer("⛔ این دکمه متعلق به چت دیگری است.", show_alert=True)
        return

    used = entry.used_actions if entry.used_actions is not None else set()
    entry.used_actions = used
    if action in used:
        await callback.answer("این گزینه قبلاً ارسال شده است.")
        return

    used.add(action)
    if msg is not None and hasattr(msg, "edit_reply_markup"):
        try:
            await msg.edit_reply_markup(
                reply_markup=build_media_action_keyboard(
                    media_id=media_id,
                    language=entry.language,
                    used_actions=used,
                    show_feedback=False,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    if action == "tts":
        if tts_manager is None:
            await callback.answer("🔇 تبدیل متن به صوت فعال نیست.", show_alert=True)
            return
        await callback.answer("🔊 در حال تولید فایل صوتی...")
        try:
            tts_res = await tts_manager.synthesize(text=entry.summary, language=entry.language)
            ext = "wav" if tts_res.audio_bytes.startswith(b"RIFF") else "mp3"
            await msg.reply_voice(
                voice=BufferedInputFile(tts_res.audio_bytes, filename=f"doc_{media_id}.{ext}"),
                caption="🔊 نسخه صوتی خلاصه",
            )
        except Exception as exc:  # noqa: BLE001
            used.discard(action)
            logger.error("Media TTS failed: %s", redact_secrets(str(exc)))
            await safe_reply_fn(msg, "❌ خطا در تولید فایل صوتی.")
        return

    await callback.answer("⏳ در حال آماده‌سازی...")
    try:
        sys_p, usr_p = build_media_analysis_prompt(
            media_kind=entry.media_kind,
            action=action,
            language=entry.language,
            filename=entry.title,
        )
        if entry.raw_bytes and (entry.media_kind == "photo" or entry.is_scanned_pdf):
            res = await summarizer_manager.analyze_media(
                data=entry.raw_bytes,
                mime_type=entry.mime_type or ("image/jpeg" if entry.media_kind == "photo" else "application/pdf"),
                prompt=usr_p,
                language=entry.language,
                system_prompt=sys_p,
            )
        else:
            res = await _call_text_chat_with_doc(
                summarizer_manager,
                prompt_text=(
                    f"{sys_p}\n\n{usr_p}\n"
                    "(متن کامل لینک/سند در نتایج ابزارها آماده است؛ هرگز [[TOOL:]] یا [[SEARCH:]] ننویس و مستقیم بر اساس همین متن پاسخ بده.)"
                ),
                doc_context=entry.text_content,
                asker_name="کاربر",
                language=entry.language,
            )
        cleaned_out = strip_tool_directives(res.summary)
        if not cleaned_out:
            cleaned_out = entry.summary or entry.text_content[:1200]
        await safe_reply_fn(msg, format_telegram_html(sanitize_sensitive_text(cleaned_out)))
    except Exception as exc:  # noqa: BLE001
        used.discard(action)
        logger.error("Media follow-up %s failed: %s", action, redact_secrets(str(exc)))
        await safe_reply_fn(msg, "❌ امکان انجام این درخواست در حال حاضر نبود.")


async def handle_memory_command(
    message: Any, cache: TranscriptCache, safe_reply_fn: Any
) -> None:
    """Show user's stored preferences and chat-scoped work notes with transparent clear controls."""
    from_user = getattr(message, "from_user", None)
    user_id = getattr(from_user, "id", None)
    if user_id is None:
        return
    chat_id = getattr(getattr(message, "chat", None), "id", "private")
    info = cache.get_user_memory_summary(user_id=user_id, chat_id=chat_id)
    gfacts = info["global_facts"]
    cnotes = info["chat_notes"]

    lines = ["🧠 **حافظه کاربردی من درباره شما:**\n"]
    if gfacts:
        lines.append("📌 **اطلاعات و ترجیحات کلی:**")
        lines.extend(f"  • {fact}" for fact in gfacts)
    if cnotes:
        if gfacts:
            lines.append("")
        lines.append("💬 **زمینه کاری شما در همین چت:**")
        lines.extend(f"  • {note}" for note in cnotes)
    if not gfacts and not cnotes:
        lines.append("هنوز نکته خاصی درباره شما ثبت نشده است.\nاگر مثلاً با `/ask` بگویید «من برنامه‌نویس پایتون هستم» یا «جواب‌ها رو خیلی کوتاه بده»، یادم می‌ماند.")

    markup = build_memory_keyboard(
        user_id=user_id,
        has_chat_notes=bool(cnotes),
        has_global=bool(gfacts),
    )
    await safe_reply_fn(message, format_telegram_html("\n".join(lines)), reply_markup=markup)


async def handle_memory_callback(callback: Any, cache: TranscriptCache) -> None:
    """Clear only caller's own scoped memory."""
    parts = (getattr(callback, "data", "") or "").split(":", 2)
    scope = parts[1] if len(parts) > 1 else ""
    try:
        owner_id = int(parts[2])
    except (IndexError, ValueError):
        await callback.answer("⛔ درخواست نامعتبر است.", show_alert=True)
        return

    caller_id = getattr(getattr(callback, "from_user", None), "id", None)
    if caller_id != owner_id:
        await callback.answer("⛔ هر کاربر فقط می‌تواند حافظه خودش را مدیریت کند.", show_alert=True)
        return

    msg = getattr(callback, "message", None)
    chat_id = getattr(getattr(msg, "chat", None), "id", None) if msg else None
    cleared = cache.clear_user_memory(
        user_id=owner_id,
        chat_id=(chat_id if scope == "chat" else None),
    )
    if msg is not None and hasattr(msg, "edit_text"):
        try:
            text = (
                "🧹 حافظه این چت برای شما پاک شد."
                if scope == "chat"
                else "🗑️ تمام حافظه ذخیره‌شده شما پاک شد."
            )
            await msg.edit_text(text)
        except Exception:  # noqa: BLE001
            pass
    await callback.answer("پاک شد." if cleared else "موردی برای پاک کردن نبود.")


async def handle_remind_command(
    message: Any, cache: TranscriptCache, safe_reply_fn: Any
) -> None:
    """List or create timed reminders via `/remind <time> <text>`."""
    from_user = getattr(message, "from_user", None)
    user_id = getattr(from_user, "id", None)
    if user_id is None:
        return
    chat_id = getattr(getattr(message, "chat", None), "id", "private")
    raw = (getattr(message, "text", None) or "").strip()
    parts = raw.split(maxsplit=1)
    args = parts[1].strip() if len(parts) > 1 else ""

    if not args:
        active = cache.list_user_reminders(user_id=user_id, chat_id=chat_id)
        if not active:
            await safe_reply_fn(
                message,
                format_telegram_html(
                    "⏰ **یادآور فعالی در این چت ندارید.**\n\n"
                    "نمونه‌های استفاده:\n"
                    "• `/remind 30m تماس با مشتری`\n"
                    "• `/remind 2h بررسی گزارش`\n"
                    "• `/remind 21:30 جلسه تیم`"
                ),
            )
            return
        lines = ["⏰ **یادآورهای فعال شما در این چت:**\n"]
        for rem in active:
            try:
                due_local = datetime.fromisoformat(str(rem["due_at"])).astimezone(_TEHRAN_TZ)
                when_str = due_local.strftime("%Y-%m-%d %H:%M")
            except Exception:  # noqa: BLE001
                when_str = str(rem.get("due_at", ""))[:16]
            lines.append(f"• **{when_str}**: {rem.get('text', '')}")
        await safe_reply_fn(
            message,
            format_telegram_html("\n".join(lines)),
            reply_markup=build_reminders_keyboard(active, user_id),
        )
        return

    arg_parts = args.split(maxsplit=1)
    if len(arg_parts) < 2:
        await safe_reply_fn(
            message,
            format_telegram_html("لطفاً زمان و متن را بنویسید، مثلاً:\n`/remind 30m تماس با مشتری`"),
        )
        return

    time_spec, text = arg_parts[0], arg_parts[1].strip()
    parsed = parse_reminder_time(time_spec)
    if parsed is None:
        await safe_reply_fn(
            message,
            format_telegram_html(
                "فرمت زمان مشخص نشد. نمونه‌های قابل قبول:\n"
                "`30m` | `2h` | `1d` | `21:30` (وقت تهران)"
            ),
        )
        return

    due_utc, human_when = parsed
    added, info = cache.add_reminder(
        chat_id=chat_id,
        user_id=user_id,
        user_name=extract_chat_sender_label(message),
        username=getattr(from_user, "username", None),
        text=text,
        due_at_utc=due_utc,
    )
    if not added:
        await safe_reply_fn(message, info)
        return
    await safe_reply_fn(
        message,
        format_telegram_html(f"⏰ یادآور برای **{human_when}** ثبت شد:\n«{text}»"),
    )


async def handle_remind_callback(callback: Any, cache: TranscriptCache) -> None:
    """Cancel a reminder strictly for its owner."""
    parts = (getattr(callback, "data", "") or "").split(":", 3)
    rem_id = parts[2] if len(parts) > 2 else ""
    try:
        owner_id = int(parts[3])
    except (IndexError, ValueError):
        await callback.answer("⛔ درخواست نامعتبر است.", show_alert=True)
        return

    caller_id = getattr(getattr(callback, "from_user", None), "id", None)
    if caller_id != owner_id:
        await callback.answer("⛔ فقط ثبت‌کننده یادآور می‌تواند لغوش کند.", show_alert=True)
        return

    removed = cache.cancel_reminder(reminder_id=rem_id, user_id=owner_id)
    msg = getattr(callback, "message", None)
    if removed and msg is not None:
        chat_id = getattr(getattr(msg, "chat", None), "id", "private")
        remaining = cache.list_user_reminders(user_id=owner_id, chat_id=chat_id)
        if hasattr(msg, "edit_reply_markup"):
            try:
                await msg.edit_reply_markup(
                    reply_markup=(build_reminders_keyboard(remaining, owner_id) if remaining else None)
                )
            except Exception:  # noqa: BLE001
                pass
    await callback.answer("✅ یادآور لغو شد." if removed else "یافت نشد یا قبلاً ارسال شده است.")
