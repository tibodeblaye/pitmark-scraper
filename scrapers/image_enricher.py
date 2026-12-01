from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from models.concert import Concert
from utils.cleaning import clean_text

logger = logging.getLogger(__name__)

DEEZER_ARTIST_SEARCH_URL = "https://api.deezer.com/search/artist"
DEEZER_PLACEHOLDER_HASH = "d41d8cd98f00b204e9800998ecf8427e"
USER_AGENT = "PitmarkScraper/1.0 (+https://github.com/tibodeblaye/pitmark-scraper)"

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

GENERIC_IMAGE_MARKERS = (
    "logo",
    "favicon",
    "apple-touch-icon",
    "placeholder",
    "default-og",
    "og-default",
    "og_default",
    "no-image",
    "noimage",
    ".svg",
    ".ico",
    DEEZER_PLACEHOLDER_HASH,
)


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


def _is_valid_image_url(url: Optional[str]) -> bool:
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://")):
        return False
    lowered = cleaned.lower()
    if "/images/artist//" in lowered or lowered.endswith("/images/artist/"):
        return False
    if any(marker in lowered for marker in GENERIC_IMAGE_MARKERS):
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


def _extract_og_image_from_html(html: str, base_url: str) -> Optional[str]:
    """Extrait la photo presse officielle depuis les balises Open Graph / Twitter Card."""
    soup = BeautifulSoup(html, "html.parser")
    meta_selectors = (
        {"property": "og:image:secure_url"},
        {"property": "og:image"},
        {"name": "twitter:image"},
        {"property": "twitter:image"},
    )
    for attrs in meta_selectors:
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            resolved = urljoin(base_url, str(tag["content"]).strip())
            if _is_valid_image_url(resolved):
                return resolved
    return None


def _fetch_og_images_for_concerts(
    concerts: list[Concert],
    *,
    per_host_delay: float = 0.25,
    max_workers: int = 6,
) -> dict[str, str]:
    """
    Récupère les balises og:image (souvent en 16:9 Full HD) depuis les pages fiches concerts.
    Limite automatiquement la cadence par domaine et écarte les bannières génériques répétées.
    """
    unique_urls: dict[str, str] = {}
    for concert in concerts:
        if concert.url and concert.url.startswith(("http://", "https://")):
            unique_urls[concert.id] = concert.url

    if not unique_urls:
        return {}

    host_locks: dict[str, threading.Lock] = {}
    host_last_call: dict[str, float] = {}
    locks_guard = threading.Lock()

    def _get_host_lock(host: str) -> threading.Lock:
        with locks_guard:
            lock = host_locks.get(host)
            if lock is None:
                lock = threading.Lock()
                host_locks[host] = lock
            return lock

    raw_results: dict[str, str] = {}
    client = httpx.Client(
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "fr-FR,fr;q=0.9",
        },
        timeout=httpx.Timeout(10.0),
        follow_redirects=True,
    )

    def _fetch_one(concert_id: str, url: str) -> tuple[str, Optional[str]]:
        host = urlparse(url).netloc.lower()
        lock = _get_host_lock(host)
        with lock:
            last = host_last_call.get(host)
            if last is not None:
                remaining = per_host_delay - (time.monotonic() - last)
                if remaining > 0:
                    time.sleep(remaining)
            host_last_call[host] = time.monotonic()

        try:
            response = client.get(url)
            if response.status_code != 200:
                return concert_id, None
            content_type = response.headers.get("content-type", "").lower()
            if "html" not in content_type and "xml" not in content_type:
                return concert_id, None
            img = _extract_og_image_from_html(response.text, str(response.url))
            return concert_id, img
        except Exception as exc:
            logger.debug("og:image ignoré pour %s : %s", url, exc)
            return concert_id, None

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_fetch_one, cid, url) for cid, url in unique_urls.items()]
            for fut in as_completed(futures):
                cid, img = fut.result()
                if img:
                    raw_results[cid] = img
    finally:
        client.close()

    # Filtre les bannières génériques d'un site (même og:image renvoyée sur >= 3 concerts distincts d'une même source)
    source_by_id = {c.id: c.source for c in concerts}
    url_by_id = {c.id: c.url for c in concerts}
    img_counts_per_source: Counter[tuple[str, str]] = Counter()
    seen_concert_url_per_img: dict[tuple[str, str], set[str]] = {}

    for cid, img in raw_results.items():
        key = (source_by_id.get(cid, ""), img)
        seen_concert_url_per_img.setdefault(key, set()).add(url_by_id.get(cid, cid))

    for key, distinct_pages in seen_concert_url_per_img.items():
        img_counts_per_source[key] = len(distinct_pages)

    filtered: dict[str, str] = {}
    rejected_generic = 0
    for cid, img in raw_results.items():
        key = (source_by_id.get(cid, ""), img)
        if img_counts_per_source[key] >= 3:
            rejected_generic += 1
            continue
        filtered[cid] = img

    if rejected_generic:
        logger.debug("og:image génériques écartées : %d concert(s) (bascule Deezer).", rejected_generic)

    return filtered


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
            if _is_valid_image_url(pic) and _verify_not_placeholder(client, pic):
                return pic

    # 2. Correspondance tolérante si le premier résultat contient le nom exact (ex: "La Ruda" -> "La Ruda Salska")
    if candidates and len(target_key) >= 4:
        first = candidates[0]
        first_key = _normalize_match_key(first.get("name", ""))
        if first_key == target_key or (target_key in first_key and len(first_key) <= len(target_key) + 10):
            pic = first.get("picture_big") or first.get("picture_xl") or first.get("picture_medium")
            if _is_valid_image_url(pic) and _verify_not_placeholder(client, pic):
                return pic

    return None


def enrich_concerts_with_images(
    concerts: list[Concert],
    *,
    previous_concerts: Optional[list[Concert]] = None,
    delay_seconds: float = 0.12,
    prefer_venue_og_image: bool = True,
) -> list[Concert]:
    """
    Enrichit les concerts avec leurs photos en deux temps :
    1. Priorité aux photos presse paysage (og:image) publiées sur chaque fiche concert.
    2. Fallback via l'API publique Deezer (gratuite, sans clé) si aucune photo de salle n'est trouvée.
    Réutilise le cache précédent par concert ID pour éviter les requêtes redondantes.
    """
    if not concerts:
        return concerts

    cached_by_id: dict[str, str] = {}
    cached_by_artist: dict[str, str] = {}

    for prev in previous_concerts or []:
        if prev.image_url and _is_valid_image_url(prev.image_url):
            cached_by_id[prev.id] = prev.image_url
            primary = extract_primary_artist(prev.artist)
            key = _normalize_match_key(primary)
            if key and key not in cached_by_artist:
                cached_by_artist[key] = prev.image_url

    # Applique d'abord le cache par ID (sauf si un concert a déjà une image JSON-LD fraîche)
    working: list[Concert] = []
    need_og_fetch: list[Concert] = []
    for concert in concerts:
        if concert.image_url and _is_valid_image_url(concert.image_url):
            working.append(concert)
        elif concert.id in cached_by_id:
            working.append(concert.model_copy(update={"image_url": cached_by_id[concert.id]}))
        else:
            working.append(concert)
            if prefer_venue_og_image:
                need_og_fetch.append(concert)

    # Étape 1 : Extraction og:image des fiches concerts (photos paysage 16:9 des salles)
    if need_og_fetch:
        logger.info("Récupération des photos presse (og:image) pour %d concert(s)...", len(need_og_fetch))
        og_images = _fetch_og_images_for_concerts(need_og_fetch)
        logger.info("Photos presse (og:image) trouvées : %d/%d concert(s).", len(og_images), len(need_og_fetch))
        working = [
            c.model_copy(update={"image_url": og_images[c.id]}) if c.id in og_images else c
            for c in working
        ]

    # Étape 2 : Fallback Deezer pour les concerts encore sans photo
    known_artist_images: dict[str, str] = dict(cached_by_artist)
    for concert in working:
        if concert.image_url:
            primary = extract_primary_artist(concert.artist)
            key = _normalize_match_key(primary)
            if key and key not in known_artist_images:
                known_artist_images[key] = concert.image_url

    missing_artists: dict[str, str] = {}
    for concert in working:
        if concert.image_url:
            continue
        primary = extract_primary_artist(concert.artist)
        key = _normalize_match_key(primary)
        if key and key not in known_artist_images and key not in missing_artists and _is_searchable_artist(primary):
            missing_artists[key] = primary

    if missing_artists:
        logger.info("Fallback photos Deezer pour %d artiste(s) sans og:image...", len(missing_artists))
        found_count = 0
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(8.0),
        ) as client:
            for idx, (key, artist_name) in enumerate(missing_artists.items()):
                if idx > 0 and delay_seconds > 0:
                    time.sleep(delay_seconds)
                pic = _lookup_deezer_artist_image(client, artist_name)
                if pic:
                    known_artist_images[key] = pic
                    found_count += 1
        logger.info("Photos Deezer (fallback) trouvées : %d/%d artiste(s).", found_count, len(missing_artists))

    enriched: list[Concert] = []
    for concert in working:
        if concert.image_url:
            enriched.append(concert)
            continue
        primary = extract_primary_artist(concert.artist)
        key = _normalize_match_key(primary)
        resolved_img = known_artist_images.get(key)
        if resolved_img:
            enriched.append(concert.model_copy(update={"image_url": resolved_img}))
        else:
            enriched.append(concert)

    return enriched
