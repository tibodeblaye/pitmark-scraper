from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from models.concert import (
    BatchExtractedConcertList,
    Concert,
    SourceConfig,
)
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

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.1-flash-lite",
)
DEFAULT_MAX_SOURCE_CHARS = 22_000
DEFAULT_MAX_BATCH_CHARS = 20_000
DEFAULT_MAX_BATCH_SOURCES = 4

NOISY_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "footer",
    "header",
    "form",
    "aside",
    "picture",
    "source",
    "video",
    "audio",
)


class DailyQuotaExceededError(RuntimeError):
    """Levée lorsque le quota journalier Gemini (Free Tier) est épuisé."""


@dataclass(frozen=True)
class PendingLlmItem:
    """Page déjà téléchargée et nettoyée, en attente d'extraction Gemini par lot."""

    source: SourceConfig
    base_url: str
    cleaned_text: str


SITEMAP_EVENT_PATH_HINTS = (
    "/evenements/",
    "/evenement/",
    "/events/",
    "/event/",
    "/agenda/",
    "/concerts/",
    "/concert/",
    "/programmation/",
    "/spectacles/",
)


SITEMAP_DATED_PATH_RE = re.compile(r"/(20\d{2})/(\d{2})/(\d{2})/([^/?#]+)")


def _extract_sitemap_content(xml_text: str, *, max_chars: int) -> str:
    """Convertit un sitemap.xml en liste compacte de titres lisibles + URLs pour Gemini."""
    locs = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", xml_text, flags=re.IGNORECASE)
    if not locs:
        return ""

    today_str = datetime.now().strftime("%Y-%m-%d")

    # Cas 1 : URLs datées /YYYY/MM/DD/slug (ex: Le Bikini) -> filtre futur & trie par date
    dated_entries: list[tuple[str, str]] = []
    for loc in locs:
        m = SITEMAP_DATED_PATH_RE.search(loc)
        if not m:
            continue
        iso_day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        if iso_day < today_str:
            continue
        readable = re.sub(r"[-_]+", " ", m.group(4)).strip()
        dated_entries.append((iso_day, f"{iso_day} {readable} [URL: {loc}]"))

    if dated_entries:
        dated_entries.sort(key=lambda pair: pair[0])
        text = "\n".join(line for _, line in dated_entries)
        return text[:max_chars]

    # Cas 2 : URLs d'événements classiques (/evenements/, /agenda/, etc.)
    event_locs = [
        loc for loc in locs if any(hint in loc.lower() for hint in SITEMAP_EVENT_PATH_HINTS)
    ]
    selected = event_locs or locs

    lines: list[str] = []
    for loc in selected:
        slug = loc.rstrip("/").rsplit("/", 1)[-1]
        readable = re.sub(r"[-_]+", " ", slug).strip()
        lines.append(f"{readable} [URL: {loc}]")

    text = "\n".join(lines)
    return text[:max_chars]


def extract_clean_content(
    html: str,
    base_url: str,
    *,
    max_chars: int = DEFAULT_MAX_SOURCE_CHARS,
) -> str:
    """Nettoie le DOM HTML (sans menus, footers, scripts) ou un sitemap.xml tout en conservant les liens utiles."""
    head_sample = html[:600].lower()
    if "<urlset" in head_sample or (base_url.lower().endswith(".xml") and "<loc>" in html[:4000].lower()):
        return _extract_sitemap_content(html, max_chars=max_chars)

    soup = BeautifulSoup(html, "html.parser")

    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    for tag_name in NOISY_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Cible le conteneur principal s'il contient suffisamment de contenu
    root = soup.body or soup
    for selector in ("main", "[role='main']", "#content", ".agenda", "#agenda"):
        candidate = soup.select_one(selector)
        if candidate and len(candidate.get_text(strip=True)) >= 300:
            root = candidate
            break

    # Préserve les URLs des liens afin que Gemini puisse restituer le lien exact de la fiche/billetterie
    for anchor in root.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        link_text = clean_text(anchor.get_text(" ", strip=True))
        absolute_href = urljoin(base_url, href)
        if link_text:
            anchor.replace_with(f" {link_text} [URL: {absolute_href}] ")
        else:
            anchor.replace_with(f" [URL: {absolute_href}] ")

    lines = [clean_text(line) for line in root.get_text("\n").splitlines()]
    non_empty_lines = [line for line in lines if line]
    cleaned_text = "\n".join(non_empty_lines)
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

    if len(cleaned_text) > max_chars:
        logger.debug(
            "Contenu nettoyé tronqué de %d à %d caractères pour Gemini",
            len(cleaned_text),
            max_chars,
        )
        cleaned_text = cleaned_text[:max_chars]

    return cleaned_text


def build_llm_batches(
    items: list[PendingLlmItem],
    *,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    max_batch_sources: int = DEFAULT_MAX_BATCH_SOURCES,
) -> list[list[PendingLlmItem]]:
    """Regroupe les pages en lots optimisés (First-Fit Decreasing) pour limiter le nombre d'appels API."""
    if not items:
        return []

    sorted_items = sorted(items, key=lambda item: len(item.cleaned_text), reverse=True)
    batches: list[list[PendingLlmItem]] = []
    batch_sizes: list[int] = []

    for item in sorted_items:
        item_len = len(item.cleaned_text)
        placed = False
        for idx, batch in enumerate(batches):
            if (
                len(batch) < max_batch_sources
                and batch_sizes[idx] + item_len <= max_batch_chars
            ):
                batch.append(item)
                batch_sizes[idx] += item_len
                placed = True
                break
        if not placed:
            batches.append([item])
            batch_sizes.append(item_len)

    return batches


def _build_batch_prompt(batch: list[PendingLlmItem]) -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    source_ids = ", ".join(item.source.source for item in batch)

    sections: list[str] = []
    for item in batch:
        s = item.source
        sections.append(
            f"=== SOURCE: {s.source} | TYPE: {s.type} | LIEU_PAR_DEFAUT: {s.venue} | "
            f"VILLE_PAR_DEFAUT: {s.city} | URL_AGENDA: {item.base_url} ===\n"
            f"{item.cleaned_text}\n"
            f"=== FIN SOURCE: {s.source} ==="
        )

    joined_sections = "\n\n".join(sections)

    return (
        "Tu es un extracteur de données musicales strict et précis.\n"
        f"Date du jour : {today}.\n"
        f"Tu vas analyser {len(batch)} page(s) d'agenda ci-dessous (identifiants : {source_ids}).\n\n"
        "Consignes générales :\n"
        "- Extrais uniquement les concerts, spectacles musicaux, DJ sets ou soirées musicales à venir.\n"
        "- Ignore les événements annulés ('Annulé'), les spectacles d'humour/théâtre/danse pure/sport, "
        "les ateliers non-concerts, projections cinéma, conférences, actualités génériques et publicités.\n"
        "- Pour chaque concert extrait :\n"
        "  * source : OBLIGATOIRE, recopie exactement l'identifiant indiqué après '=== SOURCE: ' du bloc d'origine.\n"
        "  * artist : nom de l'artiste, du groupe ou de l'affiche principale (propre, sans nom de tournée inutile, sans date, sans prix et sans '[COMPLET]' ou 'Complet').\n"
        "  * date : format ISO-8601 strict YYYY-MM-DDTHH:MM:SS (utilise 20:00:00 si l'heure manque ; déduis l'année cohérente à partir de la date du jour ; si un concert dure 2 soirs consécutifs ex '12 janvier au 13 janvier', crée une entrée par soir ou au moins la 1ère date).\n"
        "  * venue :\n"
        "    - Si TYPE=venue : laisser null si le concert a lieu dans LIEU_PAR_DEFAUT (même si un sous-espace interne comme 'Grande Salle', 'Club', 'Salon', 'Salle 650' est mentionné) ; renseigner un autre nom uniquement pour un hors-les-murs.\n"
        "    - Si TYPE=promoter : renseigner impérativement le nom exact de la salle ou du lieu où se déroule chaque concert (null seulement si aucun lieu n'est mentionné).\n"
        "    - Si TYPE=festival : laisser null si le concert a lieu sur le site du festival ; renseigner une salle seulement si le festival est multi-salles.\n"
        "  * city : laisser null sauf si le concert a lieu dans une autre ville explicitement citée.\n"
        "  * price : tarif propre (ex: '15 €', '12 € - 18 €', 'Gratuit'), ou null si inconnu.\n"
        "  * genre : étiquette de genre musical principal parmi UNIQUEMENT : 'Rock', 'Metal', 'Électro', 'Rap / Hip-Hop', 'Pop', 'Chanson', 'Jazz / Soul', 'Reggae / Dub', 'Folk / Monde' (déduis-le du texte ou de ta connaissance de l'artiste, null si vraiment incertain).\n"
        "  * url : URL exacte issue des balises [URL: ...] du bloc correspondant, sinon null.\n"
        "- Pour un bloc TYPE=festival : extrais les artistes annoncés avec leur date ; si aucun artiste n'est encore annoncé mais que les dates de la prochaine édition sont connues, crée une seule entrée avec le nom du festival en artist.\n"
        "- N'invente aucune donnée absente du texte.\n\n"
        f"{joined_sections}\n"
    )


def _is_daily_quota_error(exc: genai_errors.APIError) -> bool:
    if exc.code != 429:
        return False
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "perday",
            "per day",
            "requests per day",
            "free_tier_requests",
            "generaterequestsperday",
        )
    )


def _build_thinking_config(model: str) -> Optional[types.ThinkingConfig]:
    lowered = model.lower()
    if "gemini-3" in lowered:
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    if "gemini-2.5" in lowered:
        return types.ThinkingConfig(thinking_budget=0)
    return None


def _candidate_models(
    primary_model: str,
    exhausted_models: Optional[set[str]] = None,
) -> list[str]:
    ordered = [primary_model, *FALLBACK_GEMINI_MODELS]
    unique = list(dict.fromkeys(ordered))
    if not exhausted_models:
        return unique
    return [m for m in unique if m not in exhausted_models]


def extract_concerts_batch_with_gemini(
    batch: list[PendingLlmItem],
    *,
    api_key: Optional[str],
    model: str = DEFAULT_GEMINI_MODEL,
    exhausted_models: Optional[set[str]] = None,
) -> dict[str, list[Concert]]:
    """Extrait les concerts d'un lot de pages en un seul appel Gemini avec bascule automatique de modèle."""
    if not batch:
        return {}

    if not api_key:
        logger.warning("GEMINI_API_KEY absente — extraction IA ignorée pour %d source(s).", len(batch))
        return {}

    if exhausted_models is None:
        exhausted_models = set()

    candidates = _candidate_models(model, exhausted_models)
    if not candidates:
        raise DailyQuotaExceededError("Tous les modèles Gemini configurés ont épuisé leur quota.")

    prompt = _build_batch_prompt(batch)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=90_000),
    )

    batch_label = ", ".join(item.source.source for item in batch)
    max_retries = 2
    response = None
    last_error: Optional[Exception] = None

    for active_model in candidates:
        thinking_cfg = _build_thinking_config(active_model)
        config_kwargs: dict = {
            "response_mime_type": "application/json",
            "response_schema": BatchExtractedConcertList,
            "temperature": 0.1,
        }
        if thinking_cfg is not None:
            config_kwargs["thinking_config"] = thinking_cfg

        model_succeeded = False
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                model_succeeded = True
                if active_model != model:
                    logger.info("[%s] Extraction réussie via le modèle de secours %s.", batch_label, active_model)
                break
            except genai_errors.APIError as exc:
                last_error = exc
                # Si le modèle rejette thinking_config (HTTP 400), on retente sans
                if exc.code == 400 and "thinking" in str(exc).lower() and "thinking_config" in config_kwargs:
                    logger.warning("[%s] thinking_config non supporté par %s — nouvelle tentative sans.", batch_label, active_model)
                    config_kwargs.pop("thinking_config", None)
                    continue

                if exc.code == 404:
                    logger.warning("[%s] Modèle %s indisponible (HTTP 404) — bascule vers le modèle suivant.", batch_label, active_model)
                    exhausted_models.add(active_model)
                    break

                if _is_daily_quota_error(exc):
                    logger.warning("[%s] Quota journalier atteint sur %s (HTTP 429) — bascule vers le modèle suivant.", batch_label, active_model)
                    exhausted_models.add(active_model)
                    break

                if exc.code in {429, 500, 503, 504} and attempt < max_retries:
                    backoff = 4.0 * (attempt + 1)
                    logger.warning(
                        "[%s] %s temporairement indisponible (HTTP %s) — nouvelle tentative dans %.0fs (%d/%d)",
                        batch_label,
                        active_model,
                        exc.code,
                        backoff,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(backoff)
                    continue

                # Après échec des retries (ex: 503/504 persistant), on tente le modèle suivant
                logger.warning(
                    "[%s] Échec persistant sur %s (HTTP %s) — bascule vers le modèle suivant.",
                    batch_label,
                    active_model,
                    exc.code,
                )
                break

        if model_succeeded:
            break

    if response is None:
        if not _candidate_models(model, exhausted_models):
            raise DailyQuotaExceededError(
                "Tous les modèles Gemini configurés sont indisponibles ou ont épuisé leur quota journalier."
            ) from last_error
        if last_error:
            raise last_error
        return {item.source.source: [] for item in batch}

    results: dict[str, list[Concert]] = {item.source.source: [] for item in batch}

    parsed: Optional[BatchExtractedConcertList] = None
    if getattr(response, "parsed", None) is not None:
        parsed = response.parsed
    elif response.text:
        parsed = BatchExtractedConcertList.model_validate_json(response.text)

    if not parsed or not parsed.concerts:
        return results

    items_by_source = {item.source.source: item for item in batch}
    default_item = batch[0] if len(batch) == 1 else None

    for extracted in parsed.concerts:
        src_key = clean_text(extracted.source)
        matched_item = items_by_source.get(src_key) or default_item
        if matched_item is None:
            logger.debug("Concert ignoré : source inconnue '%s' retournée par Gemini.", src_key)
            continue

        source = matched_item.source
        artist = normalize_artist_name(extracted.artist)
        iso_date = normalize_date(extracted.date)
        if not artist or not iso_date:
            continue

        venue = clean_text(extracted.venue) or source.venue
        city = clean_text(extracted.city) or source.city
        price = normalize_price(extracted.price)
        genre = normalize_genre(extracted.genre, fallback_context=artist)
        url = normalize_url(extracted.url, matched_item.base_url)
        concert_id = generate_concert_id(artist, iso_date, venue)

        results[source.source].append(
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
            )
        )

    return results


def extract_concerts_with_gemini(
    html: str,
    source: SourceConfig,
    base_url: str,
    *,
    api_key: Optional[str],
    model: str = DEFAULT_GEMINI_MODEL,
) -> list[Concert]:
    """Compatibilité mono-source : nettoie une page et l'extrait via Gemini."""
    cleaned_text = extract_clean_content(html, base_url)
    if len(cleaned_text) < 50:
        logger.warning("[%s] Contenu texte trop court après nettoyage (%d chars).", source.source, len(cleaned_text))
        return []
    item = PendingLlmItem(source=source, base_url=base_url, cleaned_text=cleaned_text)
    batch_result = extract_concerts_batch_with_gemini([item], api_key=api_key, model=model)
    return batch_result.get(source.source, [])
