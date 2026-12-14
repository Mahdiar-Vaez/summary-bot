"""Safe SSRF-hardened web page / URL content extractor."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
import urllib.parse

import httpx
from bs4 import BeautifulSoup

from src.services.summarizer.prompts import sanitize_sensitive_text

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s<>\"'()\[\]{}]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}،؛؟»\""
_MAX_URL_BODY_BYTES = 1_500_000
_MAX_EXTRACTED_CHARS = 5_500

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def extract_urls(text: str, *, limit: int = 3) -> list[str]:
    """Extract distinct http/https URLs from message text."""
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_RE.findall(text or ""):
        cleaned = match.rstrip(_TRAILING_PUNCT)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
            if len(urls) >= limit:
                break
    return urls


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return bool(
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


async def _validate_public_url(url: str) -> tuple[bool, str]:
    """Ensure URL is http/https and resolves strictly to public non-internal IP addresses."""
    parsed = urllib.parse.urlsplit((url or "").strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        return False, "فقط لینک‌های http و https پشتیبانی می‌شوند."
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "localhost.localdomain"} or host.endswith(".local") or host.endswith(".internal"):
        return False, "دسترسی به آدرس‌های محلی یا داخلی مجاز نیست."

    # Direct IP literal check first
    try:
        ipaddress.ip_address(host)
        if not _is_public_ip(host):
            return False, "دسترسی به IP خصوصی یا لوکال مجاز نیست."
        return True, ""
    except ValueError:
        pass

    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except OSError:
        return False, "امکان شناسایی آدرس دامنه وجود نداشت."

    if not infos:
        return False, "دامنه به آدرس معتبری متصل نیست."
    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            return False, "دسترسی به شبکه داخلی یا IP غیرعمومی مجاز نیست."
    return True, ""


def _extract_readable_html(raw_html: str) -> tuple[str, str]:
    soup = BeautifulSoup(raw_html or "", "html.parser")
    title = " ".join((soup.title.string if soup.title and soup.title.string else "").split()).strip()

    meta_desc = ""
    desc_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if desc_tag and desc_tag.get("content"):
        meta_desc = " ".join(str(desc_tag.get("content")).split()).strip()

    for noise in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe"]):
        noise.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs: list[str] = []
    seen_lines: set[str] = set()
    for elem in container.find_all(["h1", "h2", "h3", "p", "li"]):
        line = " ".join(elem.get_text(" ", strip=True).split())
        if len(line) < 20 and elem.name not in {"h1", "h2", "h3"}:
            continue
        if line and line not in seen_lines:
            seen_lines.add(line)
            paragraphs.append(line)

    body_text = "\n".join(paragraphs)
    if not body_text:
        body_text = " ".join(container.get_text(" ", strip=True).split())

    header_parts = [p for p in (f"عنوان: {title}" if title else "", f"توضیح: {meta_desc}" if meta_desc else "") if p]
    combined = "\n".join(header_parts + ([body_text] if body_text else []))
    return title, combined[:_MAX_EXTRACTED_CHARS].strip()


class UrlReaderService:
    """Fetches and extracts readable article/page text with SSRF and size protections."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        timeout: float = 10.0,
        validate_dns: bool = True,
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._validate_dns = validate_dns

    async def _fetch_once(self, url: str) -> httpx.Response:
        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "fa-IR,fa;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        if self._client is not None:
            return await self._client.get(url, headers=headers, follow_redirects=False)
        async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=False) as client:
            return await client.get(url, headers=headers)

    async def _fetch_x_oembed(self, url: str) -> str | None:
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        if host not in {"x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}:
            return None
        if "/status/" not in parsed.path:
            return None
        clean_x = f"https://x.com{parsed.path}"
        oembed_url = f"https://publish.twitter.com/oembed?url={urllib.parse.quote(clean_x, safe='')}&omit_script=true"
        try:
            resp = await self._fetch_once(oembed_url)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not isinstance(data, dict):
                return None
            author = str(data.get("author_name") or "").strip()
            author_url = str(data.get("author_url") or "").strip()
            html_snip = str(data.get("html") or "")
            tweet_text = " ".join(BeautifulSoup(html_snip, "html.parser").get_text(" ", strip=True).split())
            if not tweet_text:
                return None
            handle = author_url.rstrip("/").rsplit("/", 1)[-1] if author_url else ""
            byline = f"{author} (@{handle})" if author and handle else (author or handle or "کاربر X")
            return f"پست X از {byline}:\n{tweet_text}"
        except Exception as exc:  # noqa: BLE001
            logger.debug("X oEmbed skipped for %s: %s", url, exc)
            return None

    async def fetch_url(self, url: str) -> str:
        """Validate URL safely, follow at most 3 safe redirects, and return sanitized text."""
        current_url = (url or "").strip()
        if not current_url:
            return "لینک معتبری ارسال نشده است."

        try:
            x_summary = await self._fetch_x_oembed(current_url) if not self._validate_dns else None
            if self._validate_dns and any(
                d in (urllib.parse.urlsplit(current_url).hostname or "").lower()
                for d in ("x.com", "twitter.com")
            ):
                ok_pub, _ = await _validate_public_url(current_url)
                if ok_pub:
                    x_summary = await self._fetch_x_oembed(current_url)

            response: httpx.Response | None = None
            for _ in range(4):
                if self._validate_dns:
                    ok, reason = await _validate_public_url(current_url)
                    if not ok:
                        return f"امکان باز کردن این لینک وجود ندارد: {reason}"
                response = await self._fetch_once(current_url)
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        break
                    current_url = urllib.parse.urljoin(current_url, location.strip())
                    continue
                break

            if response is None:
                return x_summary or "پاسخی از لینک دریافت نشد."
            if response.status_code != 200:
                if x_summary:
                    return sanitize_sensitive_text(
                        f"محتوای استخراج‌شده از {current_url}:\n{x_summary}\n"
                        "(توجه: فقط متن اصلی پست X در دسترس است؛ تصاویر یا رشته‌توییت‌های نیازمند ورود ممکن است بارگذاری نشوند.)"
                    )
                return f"سایت مقصد خطای HTTP {response.status_code} برگرداند."

            raw_bytes = response.content[:_MAX_URL_BODY_BYTES]
            content_type = (response.headers.get("content-type") or "").lower()
            if "pdf" in content_type or current_url.lower().endswith(".pdf"):
                return "این لینک به یک فایل PDF اشاره دارد؛ لطفاً خود فایل PDF را ارسال کنید تا کامل بررسی شود."

            encoding = response.encoding or "utf-8"
            decoded = raw_bytes.decode(encoding, errors="replace")

            if "html" in content_type or "<html" in decoded[:600].lower():
                _, text = _extract_readable_html(decoded)
            else:
                text = " ".join(decoded.split())[:_MAX_EXTRACTED_CHARS]

            text = re.sub(r"(?:نمایش رسانه\s*){2,}|(?:Show media\s*){2,}", " ", text)
            text = re.sub(r"نشان دادن ترجمه", "", text).strip()

            combined_parts = [p for p in (x_summary, text) if p]
            combined_text = "\n".join(combined_parts).strip()[:_MAX_EXTRACTED_CHARS]

            if not combined_text:
                return "محتوای متنی قابل خواندنی از این لینک استخراج نشد (ممکن است نیازمند لاگین یا جاوااسکریپت باشد)."
            if x_summary and len(text) < 250:
                combined_text += "\n(نکته: شبکه X اجازه خواندن خودکار متنِ داخل عکس‌ها یا رشته‌توییتِ پشت لاگین را به ربات نمی‌دهد؛ در صورت نیاز اسکرین‌شات پست را بفرستید.)"
            return sanitize_sensitive_text(f"محتوای استخراج‌شده از {current_url}:\n{combined_text}")
        except Exception as exc:  # noqa: BLE001
            logger.debug("URL fetch failed for %s: %s", current_url, exc)
            return "امکان دریافت یا خواندن این لینک در حال حاضر وجود نداشت."
