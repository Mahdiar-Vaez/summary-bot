"""Comprehensive unit and integration tests for v1.1 multimodal, tools, memory, reminders, UX, and release announcements."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, EditMessageReplyMarkup, EditMessageText, SendMessage
from aiogram.types import CallbackQuery, Chat, Document, Message, PhotoSize, Update, User

from src.bot.announcements import broadcast_release_announcement, build_release_announcement_text
from src.bot.cache import (
    MAX_CHAT_MEMORY_NOTES,
    MAX_GLOBAL_MEMORY_FACTS,
    MAX_REMINDERS_PER_USER,
    TranscriptCache,
)
from src.bot.handlers import create_bot_router
from src.services.summarizer.base import SummaryResult
from src.services.summarizer.gemini_llm import GeminiSummarizerProvider
from src.services.summarizer.manager import SummarizerManager
from src.services.tools.datetime_calc import (
    convert_date,
    get_iran_datetime,
    parse_reminder_time,
    safe_calculate,
)
from src.services.tools.document_reader import DocumentReaderService
from src.services.tools.registry import AgentToolRunner, extract_tool_call, strip_tool_directives
from src.services.tools.url_reader import UrlReaderService, extract_urls
from src.services.tools.weather import WeatherService
from src.version import BOT_VERSION


def test_calculator_jalali_dates_and_reminder_parser():
    # Safe calculator with Persian numerals and percentages
    res1 = safe_calculate("(۲ * ۱۵۰۰۰۰) + ۱۰%")
    assert "300,000.1" in res1 or "300" in res1
    res2 = safe_calculate("(1000 * 1.07) + 50")
    assert "1,120" in res2
    assert "صفر" in safe_calculate("10 / 0")
    assert "پشتیبانی نمی‌شود" in safe_calculate("__import__('os').system('ls')")
    assert "نامعتبر" not in safe_calculate("sqrt(144)")
    assert "12" in safe_calculate("sqrt(144)")

    # Iran datetime + Jalali conversion
    dt_str = get_iran_datetime(datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc))
    assert "۱۴۰۵" in dt_str or "1405" in dt_str
    assert "2026-12-14" in dt_str
    conv = convert_date("2026-12-14")
    assert "1405/09/23" in conv
    conv_back = convert_date("1405/09/23")
    assert "2026-12-14" in conv_back

    # Reminder time parser
    ref = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
    due1, label1 = parse_reminder_time("30m", now_utc=ref)
    assert due1 == ref + timedelta(minutes=30)
    assert "۳۰" in label1 or "30" in label1

    due2, label2 = parse_reminder_time("21:30", now_utc=ref)
    assert "21:30" in label2
    assert due2 > ref


@pytest.mark.asyncio
async def test_weather_service_persian_city():
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            assert "Tehran" in str(request.url)
            return httpx.Response(
                200,
                json={"results": [{"name": "Tehran", "country": "Iran", "latitude": 35.69, "longitude": 51.39}]},
            )
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 11.4,
                    "apparent_temperature": 9.8,
                    "relative_humidity_2m": 42,
                    "wind_speed_10m": 8.5,
                    "weather_code": 2,
                },
                "daily": {"temperature_2m_min": [4.0], "temperature_2m_max": [14.2]},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        svc = WeatherService(client=client)
        out = await svc.get_weather("هوای تهران چطوره؟")
        assert "Tehran" in out
        assert "11.4°C" in out
        assert "نیمه‌ابری" in out


@pytest.mark.asyncio
async def test_url_reader_ssrf_blocks_and_clean_html_extraction():
    urls = extract_urls("ببین این لینک https://example.com/post?id=1، و https://localhost/admin چیه")
    assert urls == ["https://example.com/post?id=1", "https://localhost/admin"]

    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><title>مقاله تستی هوش مصنوعی</title>"
                "<script>alert('noise')</script></head>"
                "<body><nav>منوی تکراری سایت</nav>"
                "<article><h1>تیتر اصلی مقاله</h1>"
                "<p>این متن اصلی مقاله درباره پیشرفت‌های جدید پردازش زبان فارسی است.</p>"
                "</article></body></html>"
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ssrf_svc = UrlReaderService(client=client, validate_dns=True)
        for bad in ("http://127.0.0.1:8000/secret", "http://192.168.1.10/", "http://localhost/env", "ftp://files.local/a"):
            msg = await ssrf_svc.fetch_url(bad)
            assert "مجاز نیست" in msg or "پشتیبانی" in msg
        assert called is False

        pub_svc = UrlReaderService(client=client, validate_dns=False)
        text = await pub_svc.fetch_url("https://example.com/post?id=1")
        assert "مقاله تستی هوش مصنوعی" in text
        assert "پردازش زبان فارسی" in text
        assert "alert('noise')" not in text


@pytest.mark.asyncio
async def test_document_reader_pdf_scanned_and_text_files(tmp_path: Path):
    reader = DocumentReaderService()
    assert reader.is_supported_document("report.PDF", "application/pdf") is True
    assert reader.is_supported_document("notes.md", "text/markdown") is True
    assert reader.is_supported_document("malware.exe", "application/octet-stream") is False

    txt_file = tmp_path / "specs.txt"
    txt_file.write_text("گزارش پروژه نسخه ۱.۱\nکلید تستی: AIzaFakeSecretKey123456789012", encoding="utf-8")
    doc_txt = await reader.read_document(txt_file)
    assert "گزارش پروژه" in doc_txt.text
    assert "AIzaFakeSecretKey" not in doc_txt.text
    assert "[محرمانه]" in doc_txt.text

    # Mock pypdf.PdfReader for deterministic text-PDF vs scanned-PDF check
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n%fake\n")

    class FakeTextPdf:
        pages = [SimpleNamespace(extract_text=lambda: "سند قرارداد سال ۱۴۰۵ با مبلغ ۴۰۰ میلیون تومان برای توسعه سیستم.")]

    with patch("src.services.tools.document_reader.PdfReader", return_value=FakeTextPdf()):
        doc_pdf = await reader.read_document(pdf_file, mime_type="application/pdf")
        assert doc_pdf.is_scanned_pdf is False
        assert doc_pdf.page_count == 1
        assert "قرارداد" in doc_pdf.text

    class FakeScannedPdf:
        pages = [SimpleNamespace(extract_text=lambda: "   ")]

    with patch("src.services.tools.document_reader.PdfReader", return_value=FakeScannedPdf()):
        doc_scan = await reader.read_document(pdf_file, mime_type="application/pdf")
        assert doc_scan.is_scanned_pdf is True


def test_bounded_user_memory_isolation_persistence_and_reminders(tmp_path: Path):
    mem_path = tmp_path / "user_memory.json"
    sess_path = tmp_path / "chat_sessions.json"
    rem_path = tmp_path / "reminders.json"
    rel_path = tmp_path / "release_state.json"

    cache = TranscriptCache(
        user_memory_path=mem_path,
        chat_sessions_path=sess_path,
        reminders_path=rem_path,
        release_state_path=rel_path,
    )

    # Sensitive facts are rejected
    assert cache.add_user_memory_fact(user_id=10, fact="سرور پارس پک IP 1.2.3.4", scope="global") is False

    # Global facts bound to MAX_GLOBAL_MEMORY_FACTS
    for i in range(MAX_GLOBAL_MEMORY_FACTS + 3):
        cache.add_user_memory_fact(
            user_id=10,
            fact=f"ترجیح {i}",
            scope="global",
            display_name="مهدیار",
            username="vaezCore",
        )
    summary_a = cache.get_user_memory_summary(user_id=10, chat_id=-1001)
    assert len(summary_a["global_facts"]) == MAX_GLOBAL_MEMORY_FACTS
    assert summary_a["global_facts"][-1] == f"ترجیح {MAX_GLOBAL_MEMORY_FACTS + 2}"

    # Per-chat isolation + bound
    for i in range(MAX_CHAT_MEMORY_NOTES + 2):
        cache.add_user_memory_fact(user_id=10, fact=f"کار گروه الف {i}", scope="chat", chat_id=-1001)
    cache.add_user_memory_fact(user_id=10, fact="کار گروه ب", scope="chat", chat_id=-1002)

    ctx_a = cache.build_user_profile_context(user_id=10, chat_id=-1001, display_name="مهدیار (@vaezCore)", username="vaezCore")
    ctx_b = cache.build_user_profile_context(user_id=10, chat_id=-1002, display_name="مهدیار")
    assert "کار گروه الف" in ctx_a
    assert "کار گروه ب" not in ctx_a
    assert "(@vaezCore) (@vaezCore)" not in ctx_a  # no duplicate username
    assert "کار گروه ب" in ctx_b
    assert "کار گروه الف" not in ctx_b

    # Reminders cap and persistence
    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    for i in range(MAX_REMINDERS_PER_USER):
        ok, _ = cache.add_reminder(
            chat_id=-1001,
            user_id=10,
            user_name="مهدیار",
            username="vaezCore",
            text=f"یادآور {i}",
            due_at_utc=now + timedelta(minutes=i + 1),
        )
        assert ok is True
    ok_over, reason = cache.add_reminder(
        chat_id=-1001,
        user_id=10,
        user_name="مهدیار",
        username="vaezCore",
        text="اضافی",
        due_at_utc=now + timedelta(minutes=20),
    )
    assert ok_over is False
    assert "حداکثر" in reason

    # Ownership check on cancel
    active = cache.list_user_reminders(user_id=10)
    assert cache.cancel_reminder(reminder_id=active[0]["id"], user_id=999) is False
    assert cache.cancel_reminder(reminder_id=active[0]["id"], user_id=10) is True

    # Reload from disk
    reloaded = TranscriptCache(
        user_memory_path=mem_path,
        chat_sessions_path=sess_path,
        reminders_path=rem_path,
        release_state_path=rel_path,
    )
    assert len(reloaded.list_user_reminders(user_id=10)) == MAX_REMINDERS_PER_USER - 1
    due_now = reloaded.pop_due_reminders(now + timedelta(minutes=5))
    assert len(due_now) >= 3


@pytest.mark.asyncio
async def test_gemini_analyze_media_and_manager_failover():
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_models.append(url)
        if "gemini-3.5-flash-lite" in url:
            return httpx.Response(503, text="busy")
        body = request.content.decode("utf-8")
        assert "inline_data" in body
        assert "image/jpeg" in body
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "این یک رسید پرداخت **۵۰۰ هزار تومانی** است."}]}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        p1 = GeminiSummarizerProvider(api_key="AIzaDummyKey123", model="gemini-3.5-flash-lite", client=client)
        p2 = GeminiSummarizerProvider(api_key="AIzaDummyKey123", model="gemini-3.1-flash-lite", client=client)
        mgr = SummarizerManager([p1, p2])
        res = await mgr.analyze_media(
            data=b"\xff\xd8\xff\xe0fakejpeg",
            mime_type="image/jpeg",
            prompt="رسید را خلاصه کن",
            language="fa",
        )
        assert res.provider == "gemini"
        assert "۵۰۰ هزار تومانی" in res.summary
        assert len(seen_models) == 2


@pytest.mark.asyncio
async def test_v11_bot_flows_media_memory_reminders_tools_and_broadcast(tmp_path: Path):
    sent_payloads: list[dict] = []
    callback_answers: list[str] = []

    class DummySession(BaseSession):
        async def make_request(self, bot, method, timeout=None):
            if isinstance(method, SendMessage):
                sent_payloads.append(
                    {"chat_id": method.chat_id, "text": method.text, "reply_markup": method.reply_markup}
                )
                return Message(
                    message_id=700 + len(sent_payloads),
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=int(method.chat_id), type=("supergroup" if int(method.chat_id) < 0 else "private")),
                    text=method.text,
                )
            if isinstance(method, EditMessageText):
                sent_payloads.append(
                    {"chat_id": method.chat_id, "text": method.text, "reply_markup": method.reply_markup, "edited": True}
                )
                return True
            if isinstance(method, AnswerCallbackQuery):
                callback_answers.append(method.text or "")
                return True
            return True

        async def stream_content(self, url, timeout=None, chunk_size=65536, raise_for_status=True):
            if False:
                yield b""

        async def close(self):
            return None

    fake_bot = Bot(token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11", session=DummySession())
    fake_bot._me = User(id=9048492533, is_bot=True, first_name="voice-summary", username="vaez_summary_bot")

    async def fake_get_file(file_id: str):
        return SimpleNamespace(file_id=file_id, file_size=200, file_path="photos/sample.jpg")

    async def fake_download_file(file_path: str, destination: Path):
        Path(destination).write_bytes(b"fake-image-bytes")

    fake_bot.get_file = fake_get_file  # type: ignore[method-assign]
    fake_bot.download_file = fake_download_file  # type: ignore[method-assign]

    class SmartFakeManager:
        async def summarize(self, *args, **kwargs):
            return SummaryResult(summary="خلاصه تستی", language="fa", provider="gemini")

        async def analyze_media(self, *, data, mime_type, prompt, language="fa", system_prompt=None):
            if "نکته کلیدی" in (system_prompt or "") or "takeaways" in (system_prompt or ""):
                return SummaryResult(summary="• نکته ۱ از تصویر\n• نکته ۲ از تصویر", language="fa", provider="gemini")
            return SummaryResult(summary="این تصویر یک نمودار فروش است.", language="fa", provider="gemini")

        async def chat(self, chat_history, session_turns, question, asker_name, mode="chat", language="fa", web_context=None, user_profile=None):
            if "محاسبه" in question and not web_context:
                return SummaryResult(summary="[[TOOL: calc | 125 * 400]]", language="fa", provider="gemini")
            if web_context and "50,000" in web_context:
                return SummaryResult(summary="نتیجه دقیق برابر **۵۰,۰۰۰** است.", language="fa", provider="gemini")
            if "محتوای قرارداد" in (web_context or ""):
                return SummaryResult(summary="خلاصه PDF: این سند درباره قرارداد تستی است.", language="fa", provider="gemini")
            return SummaryResult(summary="پاسخ کوتاه و مؤدبانه!", language="fa", provider="gemini")

    cache = TranscriptCache(
        persistence_path=tmp_path / "hist.json",
        users_stats_path=tmp_path / "stats.json",
        user_memory_path=tmp_path / "mem.json",
        chat_sessions_path=tmp_path / "sess.json",
        reminders_path=tmp_path / "rem.json",
        release_state_path=tmp_path / "rel.json",
    )
    router = create_bot_router(
        stt_manager=SimpleNamespace(),
        summarizer_manager=SmartFakeManager(),
        cache=cache,
    )
    dp = Dispatcher()
    dp.include_router(router)

    group_chat = Chat(id=-100555, type="supergroup", title="گروه تست")
    pv_chat = Chat(id=4242, type="private", first_name="مهدیار")
    human = User(id=4242, is_bot=False, first_name="مهدیار", username="vaezCore")

    # 1. Group photo WITHOUT mention/caption trigger MUST stay silent
    before_count = len(sent_payloads)
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=1,
            message=Message(
                message_id=10,
                date=datetime.now(timezone.utc),
                chat=group_chat,
                from_user=human,
                photo=[PhotoSize(file_id="ph1", file_unique_id="uph1", width=800, height=600, file_size=200)],
            ),
        ),
    )
    assert len(sent_payloads) == before_count

    # 2. Private photo WITHOUT caption -> auto-analyzes & attaches docact buttons
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=2,
            message=Message(
                message_id=11,
                date=datetime.now(timezone.utc),
                chat=pv_chat,
                from_user=human,
                photo=[PhotoSize(file_id="ph2", file_unique_id="uph2", width=800, height=600, file_size=200)],
            ),
        ),
    )
    assert "نمودار فروش" in sent_payloads[-1]["text"]
    media_markup = sent_payloads[-1]["reply_markup"]
    assert media_markup is not None
    kp_btn = next(b for row in media_markup.inline_keyboard for b in row if b.callback_data.endswith(":keypoints"))
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=3,
            callback_query=CallbackQuery(
                id="cb-doc-1",
                from_user=human,
                chat_instance="ci",
                message=Message(
                    message_id=702,
                    date=datetime.now(timezone.utc),
                    chat=pv_chat,
                    from_user=fake_bot._me,
                    text="photo summary",
                ),
                data=kp_btn.callback_data,
            ),
        ),
    )
    assert "نکته ۱ از تصویر" in sent_payloads[-1]["text"]

    # 3. Tool loop: /ask محاسبه کن -> executes calc tool and delivers exact cleaned answer
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=4,
            message=Message(
                message_id=12,
                date=datetime.now(timezone.utc),
                chat=pv_chat,
                from_user=human,
                text="/ask لطفا محاسبه کن 125 ضربدر 400",
            ),
        ),
    )
    assert "[[TOOL:" not in sent_payloads[-1]["text"]
    assert "۵۰,۰۰۰" in sent_payloads[-1]["text"]

    # 4. /memory command + wrong-user clear rejected + owner clear succeeds
    cache.add_user_memory_fact(user_id=4242, fact="توسعه‌دهنده پایتون", scope="global")
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=5,
            message=Message(
                message_id=13,
                date=datetime.now(timezone.utc),
                chat=pv_chat,
                from_user=human,
                text="/memory",
            ),
        ),
    )
    assert "توسعه‌دهنده پایتون" in sent_payloads[-1]["text"]
    mem_markup = sent_payloads[-1]["reply_markup"]
    clear_all_btn = next(b for row in mem_markup.inline_keyboard for b in row if b.callback_data.startswith("mem:all:"))

    other_user = User(id=9999, is_bot=False, first_name="غریبه")
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=50,
            callback_query=CallbackQuery(
                id="cb-mem-wrong",
                from_user=other_user,
                chat_instance="ci",
                message=Message(
                    message_id=704,
                    date=datetime.now(timezone.utc),
                    chat=pv_chat,
                    from_user=fake_bot._me,
                    text="memory",
                ),
                data=clear_all_btn.callback_data,
            ),
        ),
    )
    assert cache.get_user_memory_summary(user_id=4242)["global_facts"] == ["توسعه‌دهنده پایتون"]

    await dp.feed_update(
        fake_bot,
        Update(
            update_id=51,
            callback_query=CallbackQuery(
                id="cb-mem-owner",
                from_user=human,
                chat_instance="ci",
                message=Message(
                    message_id=704,
                    date=datetime.now(timezone.utc),
                    chat=pv_chat,
                    from_user=fake_bot._me,
                    text="memory",
                ),
                data=clear_all_btn.callback_data,
            ),
        ),
    )
    assert cache.get_user_memory_summary(user_id=4242)["global_facts"] == []

    # 5. Group PDF reply with /ask analyzes replied PDF cleanly
    class FakeGroupPdf:
        pages = [SimpleNamespace(extract_text=lambda: "محتوای قرارداد تستی نسخه ۱.۱ با بودجه مشخص.")]

    async def fake_pdf_get_file(file_id: str):
        return SimpleNamespace(file_id=file_id, file_size=250, file_path="docs/contract.pdf")

    async def fake_pdf_download(file_path: str, destination: Path):
        Path(destination).write_bytes(b"%PDF-1.4\n%fake\n")

    fake_bot.get_file = fake_pdf_get_file  # type: ignore[method-assign]
    fake_bot.download_file = fake_pdf_download  # type: ignore[method-assign]
    doc_msg = Message(
        message_id=20,
        date=datetime.now(timezone.utc),
        chat=group_chat,
        from_user=human,
        document=Document(file_id="doc1", file_unique_id="udoc1", file_name="contract.pdf", mime_type="application/pdf", file_size=250),
    )
    with patch("src.services.tools.document_reader.PdfReader", return_value=FakeGroupPdf()):
        await dp.feed_update(
            fake_bot,
            Update(
                update_id=52,
                message=Message(
                    message_id=21,
                    date=datetime.now(timezone.utc),
                    chat=group_chat,
                    from_user=human,
                    text="/ask خلاصه این فایل چیه؟",
                    reply_to_message=doc_msg,
                ),
            ),
        )
    assert "قرارداد تستی" in sent_payloads[-1]["text"]

    # 6. /remind command creates reminder
    await dp.feed_update(
        fake_bot,
        Update(
            update_id=6,
            message=Message(
                message_id=14,
                date=datetime.now(timezone.utc),
                chat=pv_chat,
                from_user=human,
                text="/remind 45m ارسال فایل گزارش",
            ),
        ),
    )
    assert "ارسال فایل گزارش" in sent_payloads[-1]["text"]
    assert len(cache.list_user_reminders(user_id=4242)) == 1

    # 6. Idempotent v1.1 announcement broadcast across recorded chats
    sent_before_bcast = len(sent_payloads)
    bcast_res = await broadcast_release_announcement(fake_bot, cache, version=BOT_VERSION)
    assert bcast_res["sent"] >= 2  # both group_chat (-100555) and pv_chat (4242)
    assert f"نسخه {BOT_VERSION}" in build_release_announcement_text(BOT_VERSION)
    assert len(sent_payloads) > sent_before_bcast

    # Second run skips automatically without force
    bcast_again = await broadcast_release_announcement(fake_bot, cache, version=BOT_VERSION)
    assert bcast_again["skipped"] is True
    assert bcast_again["sent"] == 0


@pytest.mark.asyncio
async def test_url_docact_extract_never_leaks_tool_directive_and_x_oembed(tmp_path: Path):
    """Verify X/Twitter oEmbed extraction, URL docact button passing web_context, and zero [[TOOL:]] leakage."""
    from src.bot.media_handlers import handle_media_action_callback

    def x_handler(request: httpx.Request) -> httpx.Response:
        if "publish.twitter.com/oembed" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "author_name": "Growth Labs",
                    "author_url": "https://x.com/growthhub_",
                    "html": "<blockquote><p>How to use game theory to win at life.</p></blockquote>",
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>X Post</title></head><body><p>نمایش رسانه نمایش رسانه نمایش رسانه</p></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(x_handler)) as client:
        svc = UrlReaderService(client=client, validate_dns=False)
        x_text = await svc.fetch_url("https://x.com/growthhub_/status/2131927081634185622?s=46")
        assert "Growth Labs (@growthhub_)" in x_text
        assert "How to use game theory to win at life." in x_text
        assert "نمایش رسانه نمایش رسانه" not in x_text

    # Simulate docact:extract on a stored URL where misbehaving LLM STILL returns [[TOOL: ...]]
    cache = TranscriptCache()
    media_id = cache.put_media_context(
        chat_id=-1009,
        media_kind="url",
        title="https://x.com/growthhub_/status/2131927081634185622",
        text_content="پست X از Growth Labs: How to use game theory to win at life.",
        summary="این توییت درباره نظریه بازی‌ها برای موفقیت است.",
        language="fa",
    )

    seen_kwargs: list[dict] = []

    class NaughtySummarizer:
        async def chat(
            self,
            chat_history,
            session_turns,
            question,
            asker_name,
            mode="chat",
            language="fa",
            web_context=None,
        ):
            seen_kwargs.append({"question": question, "web_context": web_context})
            return SummaryResult(
                summary="[[TOOL: fetch_url | https://x.com/growthhub_/status/2131927081634185622]]",
                language="fa",
                provider="naughty",
            )

    delivered: list[str] = []

    async def fake_safe_reply(target, text, reply_markup=None, **kwargs):
        delivered.append(text)

    class DummyCB:
        data = f"docact:{media_id}:extract"
        message = SimpleNamespace(chat=SimpleNamespace(id=-1009))

        async def answer(self, *args, **kwargs):
            return None

    await handle_media_action_callback(
        DummyCB(), cache, NaughtySummarizer(), None, fake_safe_reply
    )
    assert len(seen_kwargs) == 1
    assert "Growth Labs" in (seen_kwargs[0]["web_context"] or "")
    assert len(delivered) == 1
    assert "[[TOOL:" not in delivered[0]
    assert "نظریه بازی" in delivered[0]

