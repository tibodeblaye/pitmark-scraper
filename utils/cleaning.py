from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import datetime
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

from models.concert import Concert

FRENCH_MONTHS: dict[str, int] = {
    "janvier": 1,
    "janv": 1,
    "jan": 1,
    "fevrier": 2,
    "fevr": 2,
    "fev": 2,
    "mars": 3,
    "mar": 3,
    "avril": 4,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "juil": 7,
    "aout": 8,
    "septembre": 9,
    "sept": 9,
    "sep": 9,
    "octobre": 10,
    "oct": 10,
    "novembre": 11,
    "nov": 11,
    "decembre": 12,
    "dec": 12,
}

UNKNOWN_PRICE_MARKERS = {
    "",
    "null",
    "none",
    "n/a",
    "na",
    "inconnu",
    "unknown",
    "?",
    "-",
    "--",
}


def clean_text(value: Optional[str]) -> str:
    """Nettoie les entités HTML et normalise les espaces."""
    if not value:
        return ""
    unescaped = html.unescape(str(value))
    return re.sub(r"\s+", " ", unescaped).strip()


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalize_key(text: str) -> str:
    ascii_text = _strip_accents(clean_text(text).lower())
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def generate_concert_id(artist: str, iso_date: str, venue: str) -> str:
    """Génère un identifiant déterministe (hash SHA-256 tronqué) basé sur artiste + jour + salle."""
    date_day = iso_date[:10]
    canonical = f"{_normalize_key(artist)}|{date_day}|{_normalize_key(venue)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def normalize_date(raw_date: Optional[str]) -> Optional[str]:
    """Convertit une date brute en ISO-8601 strict (YYYY-MM-DDTHH:MM:SS)."""
    if not raw_date:
        return None

    text = clean_text(raw_date)
    if not text:
        return None

    # 1. Tentatives ISO-8601 standards (avec ou sans fuseau / secondes)
    iso_candidate = text.replace(" ", "T")
    if iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"

    # Format date seule YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso_candidate):
        try:
            dt = datetime.strptime(iso_candidate, "%Y-%m-%d")
            return dt.replace(hour=20, minute=0, second=0).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt.replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        pass

    # 2. Format numérique français JJ/MM/AAAA [HHhMM ou HH:MM]
    fr_num = re.search(
        r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?:.*?(\d{1,2})[h:](\d{2}))?",
        text,
        flags=re.IGNORECASE,
    )
    if fr_num:
        day, month, year = int(fr_num.group(1)), int(fr_num.group(2)), int(fr_num.group(3))
        hour = int(fr_num.group(4)) if fr_num.group(4) else 20
        minute = int(fr_num.group(5)) if fr_num.group(5) else 0
        try:
            dt = datetime(year, month, day, hour, minute, 0)
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    # 3. Format texte français : "15 décembre 2026 20h30"
    ascii_lower = _strip_accents(text.lower())
    fr_txt = re.search(
        r"(\d{1,2})\s+([a-z]+)\.?\s+(\d{4})(?:.*?(\d{1,2})[h:](\d{2}))?",
        ascii_lower,
    )
    if fr_txt:
        day = int(fr_txt.group(1))
        month_name = fr_txt.group(2)
        year = int(fr_txt.group(3))
        month = FRENCH_MONTHS.get(month_name)
        if month:
            hour = int(fr_txt.group(4)) if fr_txt.group(4) else 20
            minute = int(fr_txt.group(5)) if fr_txt.group(5) else 0
            try:
                dt = datetime(year, month, day, hour, minute, 0)
                return dt.strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                return None

    return None


def _format_euro_amount(amount: float) -> str:
    if amount <= 0:
        return "Gratuit"
    if float(amount).is_integer():
        return f"{int(amount)} €"
    return f"{amount:.2f}".replace(".", ",") + " €"


def _sanitize_currency(currency: Optional[str]) -> str:
    if not currency:
        return "€"
    cleaned = clean_text(currency)
    match = re.match(r"^(€|\$|£|[A-Za-z]{3})\b", cleaned)
    if not match:
        return "€"
    token = match.group(1).upper()
    if token in {"EUR", "€"}:
        return "€"
    return token


def normalize_price(
    raw_price: Any,
    currency: Optional[str] = None,
    is_free: Optional[bool] = None,
) -> Optional[str]:
    """Formate un tarif en chaîne propre ('15 €', 'Gratuit') ou None si inconnu."""
    if is_free is True:
        return "Gratuit"

    if raw_price is None:
        return None

    if isinstance(raw_price, (int, float)):
        symbol = _sanitize_currency(currency)
        if raw_price <= 0:
            return "Gratuit"
        if symbol == "€":
            return _format_euro_amount(float(raw_price))
        val = int(raw_price) if float(raw_price).is_integer() else f"{raw_price:.2f}"
        return f"{val} {symbol}"

    text = clean_text(str(raw_price))
    lowered = _strip_accents(text.lower())

    if lowered in UNKNOWN_PRICE_MARKERS:
        return None

    if any(token in lowered for token in ("gratuit", "entree libre", "prix libre", "free")):
        if "prix libre" in lowered:
            return "Prix libre"
        return "Gratuit"

    # Nombre pur en chaîne (ex: "15", "15.00", "15,50")
    numeric_match = re.fullmatch(r"(\d+(?:[.,]\d{1,2})?)\s*(?:€|eur|euros?)?", lowered)
    if numeric_match:
        value = float(numeric_match.group(1).replace(",", "."))
        return _format_euro_amount(value)

    # Normalisation légère de la devise dans une chaîne libre (ex: "12€ / 15€")
    formatted = re.sub(r"\s*(?:EUR|euros?)\b", " €", text, flags=re.IGNORECASE)
    formatted = re.sub(r"(\d)\s*€", r"\1 €", formatted)
    return clean_text(formatted) or None


def normalize_url(raw_url: Optional[str], base_url: str) -> str:
    """Résout une URL relative et garantit une URL HTTP(S) valide."""
    candidate = clean_text(raw_url)
    if not candidate:
        return base_url

    resolved = urljoin(base_url, candidate)
    parsed = urlparse(resolved)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return resolved
    return base_url


def _completeness_score(concert: Concert) -> int:
    """Score permettant de garder la meilleure fiche lors d'un doublon."""
    score = 0
    if concert.price:
        score += 2
    if not concert.date.endswith("T20:00:00"):
        score += 1
    if concert.url and len(concert.url) > 30:
        score += 1
    return score


def deduplicate_and_sort(
    concerts: list[Concert],
    *,
    include_past: bool = False,
) -> list[Concert]:
    """Filtre les concerts passés, dédoublonne par ID et trie chronologiquement."""
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    by_id: dict[str, Concert] = {}

    for concert in concerts:
        if not include_past:
            try:
                concert_dt = datetime.fromisoformat(concert.date)
                if concert_dt < today_start:
                    continue
            except ValueError:
                continue

        existing = by_id.get(concert.id)
        if existing is None or _completeness_score(concert) > _completeness_score(existing):
            by_id[concert.id] = concert

    return sorted(by_id.values(), key=lambda c: (c.date, c.artist.lower()))
