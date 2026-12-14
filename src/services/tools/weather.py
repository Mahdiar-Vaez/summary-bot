"""Free Open-Meteo live weather & forecast lookup with Persian city aliases."""

from __future__ import annotations

import logging
import urllib.parse

import httpx

from src.services.summarizer.prompts import sanitize_sensitive_text

logger = logging.getLogger(__name__)

_CITY_ALIASES = {
    "تهران": "Tehran",
    "مشهد": "Mashhad",
    "اصفهان": "Isfahan",
    "شیراز": "Shiraz",
    "تبریز": "Tabriz",
    "کرج": "Karaj",
    "قم": "Qom",
    "اهواز": "Ahvaz",
    "رشت": "Rasht",
    "کرمان": "Kerman",
    "یزد": "Yazd",
    "ارومیه": "Urmia",
    "همدان": "Hamadan",
    "قزوین": "Qazvin",
    "زاهدان": "Zahedan",
    "ساری": "Sari",
    "گرگان": "Gorgan",
    "بندرعباس": "Bandar Abbas",
    "کیش": "Kish",
    "دبی": "Dubai",
    "استانبول": "Istanbul",
    "لندن": "London",
    "پاریس": "Paris",
    "برلین": "Berlin",
    "تورنتو": "Toronto",
    "نیویورک": "New York",
}

_WMO_DESCRIPTIONS_FA = {
    0: "آسمان صاف",
    1: "عمدتاً صاف",
    2: "نیمه‌ابری",
    3: "ابری",
    45: "مه‌آلود",
    48: "مه و یخبندان",
    51: "نم‌نم باران خفیف",
    53: "نم‌نم باران متوسط",
    55: "بارش ریز شدید",
    61: "باران خفیف",
    63: "باران متوسط",
    65: "باران شدید",
    71: "برف خفیف",
    73: "برف متوسط",
    75: "برف شدید",
    80: "رگبار خفیف",
    81: "رگبار متوسط",
    82: "رگبار شدید",
    95: "رعدوبرق",
    96: "رعدوبرق همراه با تگرگ",
    99: "طوفان شدید همراه با تگرگ",
}


class WeatherService:
    """Queries Open-Meteo geocoding and current weather APIs without requiring API keys."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        timeout: float = 8.0,
    ) -> None:
        self._client = client
        self._timeout = timeout

    async def _get_json(self, url: str) -> dict:
        if self._client is not None:
            resp = await self._client.get(url)
        else:
            async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
                resp = await client.get(url)
        if resp.status_code != 200:
            return {}
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def get_weather(self, city_query: str) -> str:
        """Return concise current weather and today min/max for a city name."""
        raw = " ".join((city_query or "").split()).strip()
        if not raw:
            return "نام شهر برای بررسی آب‌وهوا مشخص نشده است."

        normalized = raw.lower()
        search_name = raw
        for fa_name, en_name in _CITY_ALIASES.items():
            if fa_name in normalized:
                search_name = en_name
                break

        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search"
            f"?name={urllib.parse.quote(search_name[:80])}&count=1&language=en&format=json"
        )
        try:
            geo = await self._get_json(geo_url)
            results = geo.get("results") or []
            if not results or not isinstance(results[0], dict):
                return f"موقعیت جغرافیایی برای «{raw}» پیدا نشد."
            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            place_name = place.get("name") or raw
            country = place.get("country") or ""

            weather_url = (
                "https://api.open-meteo.com/v1/forecast"
                f"?latitude={lat}&longitude={lon}"
                "&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code"
                "&daily=temperature_2m_max,temperature_2m_min"
                "&timezone=auto&forecast_days=1"
            )
            forecast = await self._get_json(weather_url)
            cur = forecast.get("current") or {}
            daily = forecast.get("daily") or {}
            if not cur:
                return f"اطلاعات آب‌وهوا برای «{raw}» در دسترس نبود."

            temp = cur.get("temperature_2m")
            feels = cur.get("apparent_temperature")
            humidity = cur.get("relative_humidity_2m")
            wind = cur.get("wind_speed_10m")
            wmo = int(cur.get("weather_code", 0) or 0)
            desc = _WMO_DESCRIPTIONS_FA.get(wmo, "متغیر")

            tmax_list = daily.get("temperature_2m_max") or []
            tmin_list = daily.get("temperature_2m_min") or []
            range_str = (
                f" | کمینه/بیشینه امروز: {tmin_list[0]}° تا {tmax_list[0]}°C"
                if tmax_list and tmin_list
                else ""
            )
            label = f"{place_name} ({country})" if country else str(place_name)
            return sanitize_sensitive_text(
                f"وضعیت آب‌وهوای {label}: {desc}، دمای فعلی {temp}°C "
                f"(دمای احساس‌شده {feels}°C)، رطوبت {humidity}%، باد {wind} km/h{range_str}."
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Weather lookup failed for %r: %s", raw, exc)
            return f"امکان دریافت آب‌وهوای «{raw}» در این لحظه وجود نداشت."
