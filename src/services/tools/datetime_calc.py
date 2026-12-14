"""Exact Iran/UTC date-time utilities, Jalali conversion, safe math calculator, and reminder time parser."""

from __future__ import annotations

import ast
import math
import operator
import re
from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import jdatetime


def get_tehran_tz() -> tzinfo:
    """Return Asia/Tehran tzinfo, falling back cleanly to permanent UTC+03:30 if tzdata is absent."""
    try:
        return ZoneInfo("Asia/Tehran")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=3, minutes=30), name="Asia/Tehran")


_TEHRAN_TZ = get_tehran_tz()
_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫×÷−", "01234567890123456789.*-/")

_PERSIAN_WEEKDAYS = {
    0: "شنبه",
    1: "یکشنبه",
    2: "دوشنبه",
    3: "سه‌شنبه",
    4: "چهارشنبه",
    5: "پنج‌شنبه",
    6: "جمعه",
}

_PERSIAN_MONTHS = {
    1: "فروردین",
    2: "اردیبهشت",
    3: "خرداد",
    4: "تیر",
    5: "مرداد",
    6: "شهریور",
    7: "مهر",
    8: "آبان",
    9: "آذر",
    10: "دی",
    11: "بهمن",
    12: "اسفند",
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "min": min,
    "max": max,
}
_SAFE_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def normalize_digits(text: str) -> str:
    """Convert Persian/Arabic numerals and symbols into ASCII equivalents."""
    return (text or "").translate(_PERSIAN_DIGITS)


def get_iran_datetime(now_utc: datetime | None = None) -> str:
    """Return exact formatted Iran (Tehran) Jalali and Gregorian date/time string."""
    ref_utc = now_utc or datetime.now(timezone.utc)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    tehran_dt = ref_utc.astimezone(_TEHRAN_TZ)
    j_dt = jdatetime.datetime.fromgregorian(datetime=tehran_dt)
    weekday = _PERSIAN_WEEKDAYS.get(j_dt.weekday(), "")
    month_name = _PERSIAN_MONTHS.get(j_dt.month, str(j_dt.month))
    return (
        f"امروز {weekday} {j_dt.day} {month_name} {j_dt.year} "
        f"({j_dt.strftime('%Y/%m/%d')}) | ساعت تهران: {tehran_dt.strftime('%H:%M')} | "
        f"میلادی: {tehran_dt.strftime('%Y-%m-%d')} | UTC: {ref_utc.strftime('%H:%M')}"
    )


def convert_date(raw_date: str) -> str:
    """Convert between Jalali and Gregorian YYYY-MM-DD dates automatically based on year."""
    cleaned = normalize_digits((raw_date or "").strip()).replace("/", "-")
    match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", cleaned)
    if not match:
        return get_iran_datetime()
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        if 1200 <= year <= 1600:
            g_date = jdatetime.date(year, month, day).togregorian()
            return f"شمسی {year:04d}/{month:02d}/{day:02d} برابر است با میلادی {g_date.strftime('%Y-%m-%d')}"
        if 1700 <= year <= 2300:
            j_date = jdatetime.date.fromgregorian(year=year, month=month, day=day)
            month_name = _PERSIAN_MONTHS.get(j_date.month, str(j_date.month))
            weekday = _PERSIAN_WEEKDAYS.get(j_date.weekday(), "")
            return (
                f"میلادی {year:04d}-{month:02d}-{day:02d} برابر است با "
                f"{weekday} {j_date.day} {month_name} {j_date.year} ({j_date.strftime('%Y/%m/%d')})"
            )
    except ValueError as exc:
        return f"تاریخ نامعتبر است: {exc}"
    return "بازه سال برای تبدیل تاریخ معتبر نبود (شمسی ۱۳۰۰ تا ۱۵۰۰ یا میلادی ۱۸۰۰ تا ۲۲۰۰)."


def _eval_math_node(node: ast.AST, *, depth: int = 0) -> float | int:
    if depth > 25:
        raise ValueError("Expression nesting too deep")
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body, depth=depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id.lower() in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id.lower()]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand, depth=depth + 1))
    if isinstance(node, ast.BinOp):
        left = _eval_math_node(node.left, depth=depth + 1)
        right = _eval_math_node(node.right, depth=depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or (abs(left) > 10_000 and abs(right) > 8):
                raise ValueError("Exponent out of safe range")
            return left**right
        if type(node.op) in _BIN_OPS:
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("تقسیم بر صفر مجاز نیست")
            return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id.lower()
        if fn_name in _SAFE_FUNCS and not node.keywords and 1 <= len(node.args) <= 8:
            args = [_eval_math_node(arg, depth=depth + 1) for arg in node.args]
            return _SAFE_FUNCS[fn_name](*args)
    raise ValueError("عبارت ریاضی پشتیبانی نمی‌شود")


def safe_calculate(expression: str) -> str:
    """Safely evaluate arithmetic expressions (supporting Persian digits, %, commas, and ^)."""
    normalized = normalize_digits((expression or "").strip())
    normalized = normalized.replace(",", "").replace("،", "").replace("^", "**")
    normalized = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", normalized)
    if not normalized or len(normalized) > 200:
        return "عبارت ریاضی نامعتبر یا بیش از حد طولانی است."
    try:
        tree = ast.parse(normalized, mode="eval")
        val = _eval_math_node(tree)
        if isinstance(val, float):
            if math.isnan(val) or math.isinf(val):
                return "نتیجه خارج از محدوده عددی است."
            rounded = int(val) if val.is_integer() else round(val, 6)
        else:
            rounded = val
        if isinstance(rounded, int):
            formatted = f"{rounded:,}"
        else:
            formatted = f"{rounded:,.6f}".rstrip("0").rstrip(".")
        return f"نتیجه `{expression.strip()}` = {formatted}"
    except ZeroDivisionError:
        return "خطا: تقسیم بر صفر مجاز نیست."
    except Exception as exc:  # noqa: BLE001
        return f"امکان محاسبه عبارت نبود: {exc}"


_REL_TIME_RE = re.compile(
    r"^(?:(\d+)\s*(?:h|hr|hrs|hour|hours|ساعت))?"
    r"\s*(?:(\d+)\s*(?:m|min|mins|minute|minutes|دقیقه))?"
    r"\s*(?:(\d+)\s*(?:s|sec|secs|second|seconds|ثانیه))?$",
    re.IGNORECASE,
)
_DAYS_TIME_RE = re.compile(r"^(\d+)\s*(?:d|day|days|روز)$", re.IGNORECASE)
_CLOCK_TIME_RE = re.compile(r"^(?:ساعت\s*)?(\d{1,2}):(\d{2})$")


def parse_reminder_time(
    spec: str,
    *,
    now_utc: datetime | None = None,
) -> tuple[datetime, str] | None:
    """Parse durations (`30m`, `2h`, `1h30m`, `45s`, `1d`) or clock times (`21:30`, Iran TZ) into UTC trigger dt."""
    ref_utc = now_utc or datetime.now(timezone.utc)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    cleaned = normalize_digits((spec or "").strip())
    if not cleaned:
        return None

    days_m = _DAYS_TIME_RE.match(cleaned)
    if days_m:
        days = int(days_m.group(1))
        if 1 <= days <= 30:
            target = ref_utc + timedelta(days=days)
            return target, f"{days} روز دیگر"
        return None

    if re.fullmatch(r"\d+", cleaned):
        mins = int(cleaned)
        if 1 <= mins <= 10080:
            return ref_utc + timedelta(minutes=mins), f"{mins} دقیقه دیگر"
        return None

    rel_m = _REL_TIME_RE.match(cleaned)
    if rel_m and any(rel_m.groups()):
        hours = int(rel_m.group(1) or 0)
        mins = int(rel_m.group(2) or 0)
        secs = int(rel_m.group(3) or 0)
        total_secs = hours * 3600 + mins * 60 + secs
        if 10 <= total_secs <= 30 * 86400:
            target = ref_utc + timedelta(seconds=total_secs)
            parts: list[str] = []
            if hours:
                parts.append(f"{hours} ساعت")
            if mins:
                parts.append(f"{mins} دقیقه")
            if secs:
                parts.append(f"{secs} ثانیه")
            return target, " و ".join(parts) + " دیگر"
        return None

    clock_m = _CLOCK_TIME_RE.match(cleaned)
    if clock_m:
        hour, minute = int(clock_m.group(1)), int(clock_m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            tehran_now = ref_utc.astimezone(_TEHRAN_TZ)
            tehran_target = tehran_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            day_label = "امروز"
            if tehran_target <= tehran_now:
                tehran_target += timedelta(days=1)
                day_label = "فردا"
            target_utc = tehran_target.astimezone(timezone.utc)
            return target_utc, f"{day_label} ساعت {hour:02d}:{minute:02d} (وقت تهران)"
    return None
