from __future__ import annotations

import json
import logging
from typing import Any, Optional

from bs4 import BeautifulSoup

from models.concert import Concert, SourceConfig
from utils.cleaning import (
    clean_text,
    generate_concert_id,
    normalize_artist_name,
    normalize_date,
    normalize_genre,
    normalize_price,
    normalize_url,
)

logger = logging.getLogger(__name__)

EVENT_TYPES = {"musicevent", "event", "festival", "concert"}
MUSIC_SPECIFIC_TYPES = {"musicevent", "festival", "concert"}
INVALID_PERFORMER_PLACEHOLDERS = {
    "organization",
    "organisation",
    "person",
    "musicgroup",
    "performinggroup",
    "tba",
    "tbd",
    "unknown",
    "none",
    "null",
}
NON_MUSIC_KEYWORDS = (
    "stage ",
    "atelier",
    "ciné",
    "cine",
    "cinemarne",
    "projection",
    "conférence",
    "conference",
    "exposition",
    "expo ",
    "théâtre",
    "theatre",
    "danse",
    "danses",
    "jeune public",
    "bus des curiosit",
    "soirée étudiante au tnba",
    "soiree etudiante au tnba",
    "humour",
    "stand-up",
    "stand up",
)
MUSIC_ALLOW_KEYWORDS = (
    "concert",
    "musique",
    "musical",
    "festival",
    "tremplin",
    "scène",
    "scene",
    "dj",
    "live",
    "rock",
    "metal",
    "jazz",
    "rap",
    "electro",
    "électro",
    "chanson",
    "opéra",
    "opera",
)


def _extract_type_tokens(raw_type: Any) -> set[str]:
    if isinstance(raw_type, str):
        return {raw_type.rsplit("/", 1)[-1].rsplit(":", 1)[-1].lower()}
    if isinstance(raw_type, list):
        tokens: set[str] = set()
        for item in raw_type:
            tokens.update(_extract_type_tokens(item))
        return tokens
    return set()


def _is_event_type(raw_type: Any) -> bool:
    return bool(_extract_type_tokens(raw_type) & EVENT_TYPES)


def _is_likely_music_event(event: dict[str, Any], artist: str, url: str) -> bool:
    """Filtre les événements manifestement non musicaux (cinéma, stages, théâtre, danse) sur les blocs génériques @type=Event."""
    type_tokens = _extract_type_tokens(event.get("@type"))
    if type_tokens & MUSIC_SPECIFIC_TYPES:
        return True

    haystack = f"{artist} {clean_text(event.get('description'))} {url}".lower()
    if any(kw in haystack for kw in NON_MUSIC_KEYWORDS):
        if any(mk in haystack for mk in MUSIC_ALLOW_KEYWORDS):
            # Ex: "stage jeu en groupe" ou "atelier musique" reste un stage/atelier
            if any(strict in artist.lower() for strict in ("stage", "atelier", "ciné", "cine", "danse", "théâtre", "theatre")):
                return False
            return True
        return False
    return True


def _collect_event_nodes(node: Any, collected: list[dict[str, Any]]) -> None:
    """Parcourt récursivement les structures JSON-LD (objet, liste, @graph, itemListElement)."""
    if isinstance(node, list):
        for item in node:
            _collect_event_nodes(item, collected)
        return

    if not isinstance(node, dict):
        return

    if _is_event_type(node.get("@type")):
        collected.append(node)
        return

    if "@graph" in node:
        _collect_event_nodes(node["@graph"], collected)

    if "itemListElement" in node:
        elements = node["itemListElement"]
        if isinstance(elements, list):
            for el in elements:
                if isinstance(el, dict) and "item" in el:
                    _collect_event_nodes(el["item"], collected)
                else:
                    _collect_event_nodes(el, collected)
        else:
            _collect_event_nodes(elements, collected)

    if "subEvent" in node:
        _collect_event_nodes(node["subEvent"], collected)


def _is_valid_performer_name(name: str) -> bool:
    return bool(name) and name.lower() not in INVALID_PERFORMER_PLACEHOLDERS


def _extract_artist(event: dict[str, Any]) -> str:
    performer = event.get("performer")
    names: list[str] = []

    if isinstance(performer, str):
        cleaned = clean_text(performer)
        if _is_valid_performer_name(cleaned):
            names.append(cleaned)
    elif isinstance(performer, dict):
        name = clean_text(performer.get("name"))
        if _is_valid_performer_name(name):
            names.append(name)
    elif isinstance(performer, list):
        for item in performer:
            if isinstance(item, str):
                cleaned = clean_text(item)
                if _is_valid_performer_name(cleaned):
                    names.append(cleaned)
            elif isinstance(item, dict):
                name = clean_text(item.get("name"))
                if _is_valid_performer_name(name):
                    names.append(name)

    if names:
        unique = list(dict.fromkeys(names))
        return " + ".join(unique)

    return clean_text(event.get("name"))


def _extract_venue_and_city(
    event: dict[str, Any],
    source: SourceConfig,
) -> tuple[str, str]:
    location = event.get("location")
    venue_name = ""
    city_name = ""

    if isinstance(location, list) and location:
        location = location[0]

    if isinstance(location, str):
        venue_name = clean_text(location)
    elif isinstance(location, dict):
        venue_name = clean_text(location.get("name"))
        address = location.get("address")
        if isinstance(address, dict):
            city_name = clean_text(address.get("addressLocality"))

    return venue_name or source.venue, city_name or source.city


def _extract_price_and_offer_url(event: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    is_free = event.get("isAccessibleForFree")
    if isinstance(is_free, str):
        is_free = is_free.strip().lower() == "true"

    offers = event.get("offers")
    offer_url: Optional[str] = None

    if not offers:
        return normalize_price(None, is_free=bool(is_free)), None

    offer_list = offers if isinstance(offers, list) else [offers]
    numeric_prices: list[float] = []
    text_prices: list[str] = []
    currency: Optional[str] = None

    for offer in offer_list:
        if not isinstance(offer, dict):
            continue

        if not offer_url and isinstance(offer.get("url"), str):
            offer_url = offer["url"]

        if not currency and isinstance(offer.get("priceCurrency"), str):
            currency = offer["priceCurrency"]

        low = offer.get("lowPrice")
        high = offer.get("highPrice")
        single = offer.get("price")

        for raw in (low, high, single):
            if raw is None or raw == "":
                continue
            try:
                numeric_prices.append(float(str(raw).replace(",", ".").strip()))
            except ValueError:
                normalized = normalize_price(raw, currency=currency)
                if normalized:
                    text_prices.append(normalized)

    if is_free is True:
        return "Gratuit", offer_url

    if numeric_prices:
        min_p = min(numeric_prices)
        max_p = max(numeric_prices)
        if max_p <= 0:
            return "Gratuit", offer_url
        if min_p == max_p:
            return normalize_price(min_p, currency=currency), offer_url
        min_str = normalize_price(min_p, currency=currency)
        max_str = normalize_price(max_p, currency=currency)
        if min_str and max_str:
            return f"{min_str} - {max_str}", offer_url

    if text_prices:
        return text_prices[0], offer_url

    return None, offer_url


def _extract_image_url(event: dict[str, Any], base_url: str) -> Optional[str]:
    raw_img = event.get("image")
    candidate: Optional[str] = None
    if isinstance(raw_img, str):
        candidate = raw_img
    elif isinstance(raw_img, dict):
        candidate = raw_img.get("url") or raw_img.get("contentUrl")
    elif isinstance(raw_img, list):
        for item in raw_img:
            if isinstance(item, str) and item.strip():
                candidate = item
                break
            if isinstance(item, dict) and (item.get("url") or item.get("contentUrl")):
                candidate = item.get("url") or item.get("contentUrl")
                break
    if not candidate or not isinstance(candidate, str):
        return None
    resolved = normalize_url(candidate, base_url)
    return resolved if resolved != base_url else None


def extract_concerts_from_jsonld(
    html: str,
    source: SourceConfig,
    base_url: str,
) -> list[Concert]:
    """Étape 1 : extrait les concerts depuis les balises JSON-LD (schema.org/MusicEvent ou Event)."""
    head = html[:600].lstrip().lower()
    if head.startswith("<?xml") or "<urlset" in head or "<sitemapindex" in head:
        return []
    soup = BeautifulSoup(html, "html.parser")
    scripts = soup.find_all("script", attrs={"type": "application/ld+json"})

    if not scripts:
        return []

    event_nodes: list[dict[str, Any]] = []
    for script in scripts:
        raw_content = script.string or script.get_text()
        if not raw_content or not raw_content.strip():
            continue
        try:
            payload = json.loads(raw_content.strip(), strict=False)
        except json.JSONDecodeError as exc:
            logger.debug("[%s] Bloc JSON-LD ignoré (JSON invalide: %s)", source.source, exc)
            continue
        _collect_event_nodes(payload, event_nodes)

    concerts: list[Concert] = []
    for event in event_nodes:
        artist = normalize_artist_name(_extract_artist(event))
        iso_date = normalize_date(event.get("startDate"))
        if not artist or not iso_date:
            continue

        venue, city = _extract_venue_and_city(event, source)
        price, offer_url = _extract_price_and_offer_url(event)
        raw_url = event.get("url") or offer_url
        url = normalize_url(raw_url if isinstance(raw_url, str) else None, base_url)
        image_url = _extract_image_url(event, base_url)
        raw_genre = event.get("genre")
        if isinstance(raw_genre, list):
            raw_genre = " ".join(str(g) for g in raw_genre)
        genre = normalize_genre(
            str(raw_genre) if raw_genre else None,
            fallback_context=f"{artist} {clean_text(event.get('description'))}",
        )

        if not _is_likely_music_event(event, artist, url):
            logger.debug("[%s] Événement JSON-LD non musical ignoré : %s", source.source, artist)
            continue

        concert_id = generate_concert_id(artist, iso_date, venue)
        concerts.append(
            Concert(
                id=concert_id,
                artist=artist,
                date=iso_date,
                venue=venue,
                city=city,
                price=price,
                url=url,
                source=source.source,
                genre=genre,
                image_url=image_url,
            )
        )

    return concerts
