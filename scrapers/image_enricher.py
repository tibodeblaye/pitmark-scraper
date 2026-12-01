from __future__ import annotations

import logging
import re
import time
import unicodedata
from typing import Optional

import httpx

from models.concert import Concert
from utils.cleaning import clean_text

logger = logging.getLogger(__name__)

DEEZER_ARTIST_SEARCH_URL = "https://api.deezer.com/search/artist"

GENERIC_TITLE_PREFIXES = (
    "pass ",
    "pass-",
    "festival ",
    "tremplin ",
    "bulle musicale",
    "l'ecole",
    "l’ecole",
    "crous en scene",
    "concert rencontre",
    "soiree ",
    "soirée ",
    "open air",
)


DEEZER_PLACEHOLDER_HASH = "d41d8cd98f00b204e9800998ecf8427e"


def _normalize_match_key(value: str) -> str:
    lowered = clean_text(value).lower().replace("œ", "oe").replace("æ", "ae")
    decomposed = unicodedata.normalize("NFKD", lowered)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_only).strip()


def extract_primary_artist(artist_field: str) -> str:
    """Extrait l'artiste principal d'une affiche (avant '+', ' - ', ' : ', '(')."""
    cleaned = clean_text(artist_field)
    if not cleaned:
        return ""
    for sep in (" + ", " - ", " – ", " : "):
        if sep in cleaned:
            cleaned = cleaned.split(sep, 1)[0].strip()
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    return cleaned


def _is_searchable_artist(name: str) -> bool:
    norm = _normalize_match_key(name)
    if len(norm) < 2:
        return False
    if any(norm.startswith(_normalize_match_key(prefix)) for prefix in GENERIC_TITLE_PREFIXES):
        return False
    return True


def _is_valid_deezer_picture(url: Optional[str]) -> bool:
    if not url or not isinstance(url, str):
        return False
    if not url.startswith(("http://", "https://")):
        return False
    # Ignore l'image silhouette par défaut de Deezer (hash vide / '//' ou MD5("") dans le chemin)
    if "/images/artist//" in url or url.endswith("/images/artist/") or DEEZER_PLACEHOLDER_HASH in url:
        return False
    return True


def _verify_not_placeholder(client: httpx.Client, url: str) -> bool:
    """Vérifie via HEAD que l'URL Deezer ne redirige pas vers la silhouette grise par défaut."""
    try:
        head = client.head(url, follow_redirects=False)
        if head.status_code == 200:
            return True
        if head.status_code in {301, 302, 303, 307, 308}:
            location = head.headers.get("location", "")
            return DEEZER_PLACEHOLDER_HASH not in location
        return False
    except Exception:
        return True


def _lookup_deezer_artist_image(client: httpx.Client, artist_name: str) -> Optional[str]:
    try:
        query_name = artist_name.replace("œ", "oe").replace("Œ", "Oe").replace("æ", "ae").replace("Æ", "Ae")
        response = client.get(
            DEEZER_ARTIST_SEARCH_URL,
            params={"q": query_name, "limit": 5},
        )
        if response.status_code != 200:
            return None
        payload = response.json()
    except Exception as exc:
        logger.debug("Erreur Deezer pour '%s' : %s", artist_name, exc)
        return None

    target_key = _normalize_match_key(artist_name)
    candidates = payload.get("data") or []

    # 1. Correspondance exacte normalisée prioritaire
    for candidate in candidates:
        cand_name = candidate.get("name", "")
        if _normalize_match_key(cand_name) == target_key:
            pic = candidate.get("picture_big") or candidate.get("picture_xl") or candidate.get("picture_medium")
            if _is_valid_deezer_picture(pic) and _verify_not_placeholder(client, pic):
                return pic

    # 2. Correspondance tolérante si le premier résultat contient le nom exact (ex: "La Ruda" -> "La Ruda Salska")
    if candidates and len(target_key) >= 4:
        first = candidates[0]
        first_key = _normalize_match_key(first.get("name", ""))
        if first_key == target_key or (target_key in first_key and len(first_key) <= len(target_key) + 10):
            pic = first.get("picture_big") or first.get("picture_xl") or first.get("picture_medium")
            if _is_valid_deezer_picture(pic) and _verify_not_placeholder(client, pic):
                return pic

    return None


def enrich_concerts_with_images(
    concerts: list[Concert],
    *,
    previous_concerts: Optional[list[Concert]] = None,
    delay_seconds: float = 0.12,
) -> list[Concert]:
    """
    Enrichit les concerts sans photo via l'API publique Deezer (gratuite, sans clé).
    Réutilise en priorité les photos déjà connues du cache précédent pour éviter des appels inutiles.
    """
    if not concerts:
        return concerts

    known_images: dict[str, str] = {}

    # Seed depuis le cache précédent puis depuis les concerts actuels (ex: JSON-LD image)
    for concert in (previous_concerts or []) + concerts:
        if concert.image_url:
            primary = extract_primary_artist(concert.artist)
            key = _normalize_match_key(primary)
            if key:
                known_images[key] = concert.image_url

    missing_artists: dict[str, str] = {}
    for concert in concerts:
        if concert.image_url:
            continue
        primary = extract_primary_artist(concert.artist)
        key = _normalize_match_key(primary)
        if key and key not in known_images and key not in missing_artists and _is_searchable_artist(primary):
            missing_artists[key] = primary

    if missing_artists:
        logger.info("Recherche de photos artistes sur Deezer pour %d artiste(s)...", len(missing_artists))
        found_count = 0
        with httpx.Client(
            headers={"User-Agent": "PitmarkScraper/1.0 (+https://github.com/tibodeblaye/pitmark-scraper)"},
            timeout=httpx.Timeout(8.0),
        ) as client:
            for idx, (key, artist_name) in enumerate(missing_artists.items()):
                if idx > 0 and delay_seconds > 0:
                    time.sleep(delay_seconds)
                pic = _lookup_deezer_artist_image(client, artist_name)
                if pic:
                    known_images[key] = pic
                    found_count += 1
        logger.info("Photos Deezer trouvées : %d/%d artiste(s).", found_count, len(missing_artists))

    enriched: list[Concert] = []
    for concert in concerts:
        if concert.image_url:
            enriched.append(concert)
            continue
        primary = extract_primary_artist(concert.artist)
        key = _normalize_match_key(primary)
        resolved_img = known_images.get(key)
        if resolved_img:
            enriched.append(concert.model_copy(update={"image_url": resolved_img}))
        else:
            enriched.append(concert)

    return enriched
