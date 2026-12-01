from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup

from models.concert import Concert, SourceConfig
from scrapers.fetcher import PoliteFetcher
from scrapers.image_enricher import enrich_concerts_with_images
from scrapers.jsonld_extractor import extract_concerts_from_jsonld
from scrapers.llm_extractor import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_BATCH_CHARS,
    DEFAULT_MAX_BATCH_SOURCES,
    DEFAULT_MAX_SOURCE_CHARS,
    DailyQuotaExceededError,
    PendingLlmItem,
    build_llm_batches,
    extract_clean_content,
    extract_concerts_batch_with_gemini,
    extract_concerts_with_gemini,
)
from utils.cleaning import deduplicate_and_sort

logger = logging.getLogger(__name__)


def find_next_page_url(
    html: str,
    current_url: str,
    *,
    page_number: int,
    visited_urls: set[str],
) -> Optional[str]:
    """
    Détecte le lien vers la page suivante sur les agendas paginés (Drupal ?page=N,
    WordPress /page/N/, ou balise rel='next') tout en restant sur le même domaine.
    """
    if "<urlset" in html[:600].lower():
        return None
    soup = BeautifulSoup(html, "html.parser")
    base_host = urlparse(current_url).netloc.lower()

    def _valid_candidate(raw_href: Optional[str]) -> Optional[str]:
        if not raw_href:
            return None
        href = raw_href.strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            return None
        resolved = urljoin(current_url, href)
        parsed = urlparse(resolved)
        if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != base_host:
            return None
        lowered = resolved.lower()
        if "eventdisplay=past" in lowered or "evenementspasses" in lowered:
            return None
        if resolved in visited_urls:
            return None
        return resolved

    # 1. Balise standard rel="next" (<link> ou <a>)
    for tag in soup.find_all(["link", "a"], rel=True, href=True):
        rels = [r.lower() for r in (tag.get("rel") or [])]
        if "next" in rels:
            candidate = _valid_candidate(str(tag["href"]))
            if candidate:
                return candidate

    # 2. Pagination Drupal (?page=1, ?page=2, ...) — indexé à partir de 0
    target_drupal_page = str(page_number)
    # 3. Pagination WordPress (/page/2/, /page/3/, ...) — indexé à partir de 1
    target_wp_pattern = re.compile(rf"/page/{page_number + 1}/?(?:\?.*)?$", re.IGNORECASE)

    for anchor in soup.find_all("a", href=True):
        raw_href = str(anchor["href"])
        candidate = _valid_candidate(raw_href)
        if not candidate:
            continue

        parsed = urlparse(candidate)
        query_params = parse_qs(parsed.query)
        if query_params.get("page") == [target_drupal_page]:
            return candidate
        if target_wp_pattern.search(parsed.path):
            return candidate

    # 4. Pagination Formidable Forms Views (ex: La Sirène — frm-view-id="1554" -> ?frm-page-1554=2)
    frm_anchor = soup.find("a", attrs={"frm-view-id": True, "frm-page": True})
    if frm_anchor is not None:
        view_id = str(frm_anchor.get("frm-view-id", "")).strip()
        if view_id.isdigit():
            parsed_cur = urlparse(current_url)
            next_qs = parse_qs(parsed_cur.query, keep_blank_values=True)
            next_qs[f"frm-page-{view_id}"] = [str(page_number + 1)]
            candidate = parsed_cur._replace(query=urlencode(next_qs, doseq=True)).geturl()
            if candidate not in visited_urls:
                return candidate

    return None


def _fetch_paginated_source(
    source: SourceConfig,
    fetcher: PoliteFetcher,
) -> list[tuple[str, str]]:
    """Télécharge jusqu'à source.max_pages pages consécutives pour une source."""
    pages: list[tuple[str, str]] = []
    visited: set[str] = set()
    next_url: Optional[str] = source.url

    for page_idx in range(1, source.max_pages + 1):
        if not next_url or next_url in visited:
            break
        if page_idx == 1:
            logger.info("[%s] Téléchargement de %s ...", source.source, next_url)
        else:
            logger.info("[%s] Pagination page %d/%d : %s", source.source, page_idx, source.max_pages, next_url)

        html, final_url = fetcher.fetch(next_url)
        visited.add(next_url)
        visited.add(final_url)
        pages.append((html, final_url))

        if page_idx < source.max_pages:
            next_url = find_next_page_url(
                html,
                final_url,
                page_number=page_idx,
                visited_urls=visited,
            )
        else:
            next_url = None

    return pages


def scrape_source(
    source: SourceConfig,
    fetcher: PoliteFetcher,
    *,
    api_key: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> list[Concert]:
    """Scrape une source unique (mode unitaire) : JSON-LD d'abord, Gemini en fallback."""
    try:
        pages = _fetch_paginated_source(source, fetcher)
    except Exception as exc:
        logger.error("[%s] Échec HTTP sur %s : %s", source.source, source.url, exc)
        return []

    jsonld_all: list[Concert] = []
    for html, final_url in pages:
        try:
            jsonld_all.extend(extract_concerts_from_jsonld(html, source, final_url))
        except Exception as exc:
            logger.warning("[%s] Erreur durant l'extraction JSON-LD (%s).", source.source, exc)

    if jsonld_all:
        logger.info("[%s] %d concert(s) extrait(s) via JSON-LD.", source.source, len(jsonld_all))
        return jsonld_all

    cleaned_chunks = [extract_clean_content(html, final_url) for html, final_url in pages]
    combined_html_fallback = pages[0][0] if len(pages) == 1 else ""
    try:
        if len(pages) == 1:
            llm_concerts = extract_concerts_with_gemini(
                combined_html_fallback,
                source,
                pages[0][1],
                api_key=api_key,
                model=gemini_model,
            )
        else:
            combined_text = "\n\n".join(c for c in cleaned_chunks if len(c) >= 50)[:DEFAULT_MAX_SOURCE_CHARS]
            item = PendingLlmItem(source=source, base_url=pages[0][1], cleaned_text=combined_text)
            llm_concerts = extract_concerts_batch_with_gemini([item], api_key=api_key, model=gemini_model).get(
                source.source, []
            )
        logger.info("[%s] %d concert(s) extrait(s) via Gemini.", source.source, len(llm_concerts))
        return llm_concerts
    except Exception as exc:
        logger.error("[%s] Échec du fallback Gemini : %s", source.source, exc)
        return []


def compute_content_hash(cleaned_text: str) -> str:
    """Calcule l'empreinte SHA-256 du contenu nettoyé d'une source."""
    return hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()


def run_pipeline(
    sources: list[SourceConfig],
    *,
    api_key: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    delay_seconds: float = 2.0,
    include_past: bool = False,
    previous_concerts: Optional[list[Concert]] = None,
    previous_hashes: Optional[dict[str, str]] = None,
    updated_hashes: Optional[dict[str, str]] = None,
    force_llm: bool = False,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    max_batch_sources: int = DEFAULT_MAX_BATCH_SOURCES,
    enrich_images: bool = True,
) -> list[Concert]:
    """
    Exécute le scraping en 4 phases :
    1. Téléchargement poli (avec pagination automatique), extraction JSON-LD prioritaire
       et saut automatique de Gemini si le contenu nettoyé n'a pas changé (content hash).
    2. Extraction Gemini groupée par lots (batching) uniquement pour les sources modifiées.
    3. Fusion avec le cache précédent pour les sources en échec, uniformisation casse, dédoublonnage et tri.
    4. Enrichissement des photos d'artistes (og:image + API publique Deezer, avec cache).
    """
    active_sources = [s for s in sources if s.enabled]
    logger.info("Démarrage du scraping sur %d source(s) active(s).", len(active_sources))

    previous_by_source: dict[str, list[Concert]] = {}
    for concert in previous_concerts or []:
        previous_by_source.setdefault(concert.source, []).append(concert)

    prev_hashes = dict(previous_hashes or {})
    new_hashes: dict[str, str] = {}
    pending_hashes: dict[str, str] = {}

    fresh_by_source: dict[str, list[Concert]] = {}
    failed_sources: set[str] = set()
    pending_llm: list[PendingLlmItem] = []
    skipped_unchanged_count = 0

    # --- Phase 1 : Téléchargement (paginé) & JSON-LD prioritaire ---
    with PoliteFetcher(delay_seconds=delay_seconds) as fetcher:
        for source in active_sources:
            try:
                pages = _fetch_paginated_source(source, fetcher)
            except Exception as exc:
                logger.error("[%s] Échec HTTP sur %s : %s", source.source, source.url, exc)
                failed_sources.add(source.source)
                continue

            jsonld_concerts: list[Concert] = []
            for html, final_url in pages:
                try:
                    jsonld_concerts.extend(extract_concerts_from_jsonld(html, source, final_url))
                except Exception as exc:
                    logger.warning(
                        "[%s] Erreur durant l'extraction JSON-LD (%s) — mise en file d'attente Gemini.",
                        source.source,
                        exc,
                    )

            if jsonld_concerts:
                logger.info(
                    "[%s] %d concert(s) extrait(s) via JSON-LD (%d page(s)).",
                    source.source,
                    len(jsonld_concerts),
                    len(pages),
                )
                fresh_by_source[source.source] = jsonld_concerts
                continue

            # Nettoie et concatène les pages paginées pour Gemini
            per_page_limit = max(4_000, DEFAULT_MAX_SOURCE_CHARS // max(1, len(pages)))
            cleaned_parts: list[str] = []
            for html, final_url in pages:
                part = extract_clean_content(html, final_url, max_chars=per_page_limit)
                if len(part) >= 50:
                    cleaned_parts.append(part)

            cleaned_text = "\n\n".join(cleaned_parts)[:DEFAULT_MAX_SOURCE_CHARS]
            if len(cleaned_text) < 50:
                logger.warning("[%s] Contenu trop court (%d chars) — aucun concert extrait.", source.source, len(cleaned_text))
                fresh_by_source[source.source] = []
                continue

            content_hash = compute_content_hash(cleaned_text)
            cached_for_source = previous_by_source.get(source.source, [])
            if (
                not force_llm
                and cached_for_source
                and prev_hashes.get(source.source) == content_hash
            ):
                logger.info(
                    "[%s] Contenu inchangé (hash %s) — %d concert(s) réutilisé(s) sans appel Gemini.",
                    source.source,
                    content_hash[:10],
                    len(cached_for_source),
                )
                fresh_by_source[source.source] = cached_for_source
                new_hashes[source.source] = content_hash
                skipped_unchanged_count += 1
                continue

            pending_hashes[source.source] = content_hash
            pending_llm.append(
                PendingLlmItem(source=source, base_url=pages[0][1], cleaned_text=cleaned_text)
            )

    if skipped_unchanged_count:
        logger.info(
            "Cache hash : %d source(s) inchangée(s) dispensée(s) d'appel Gemini.",
            skipped_unchanged_count,
        )

    # --- Phase 2 : Fallback Gemini groupé par lots ---
    if pending_llm:
        if not api_key:
            logger.warning(
                "%d source(s) sans JSON-LD et GEMINI_API_KEY absente — fallback IA ignoré.",
                len(pending_llm),
            )
            for item in pending_llm:
                failed_sources.add(item.source.source)
        else:
            batches = build_llm_batches(
                pending_llm,
                max_batch_chars=max_batch_chars,
                max_batch_sources=max_batch_sources,
            )
            logger.info(
                "Phase Gemini (%s) : %d source(s) regroupée(s) en %d lot(s).",
                gemini_model,
                len(pending_llm),
                len(batches),
            )

            exhausted_models: set[str] = set()

            for batch_idx, batch in enumerate(batches, start=1):
                batch_names = [item.source.source for item in batch]
                total_chars = sum(len(item.cleaned_text) for item in batch)
                logger.info(
                    "Lot Gemini %d/%d (%d sources, %d chars) : %s",
                    batch_idx,
                    len(batches),
                    len(batch),
                    total_chars,
                    ", ".join(batch_names),
                )
                try:
                    batch_results = extract_concerts_batch_with_gemini(
                        batch,
                        api_key=api_key,
                        model=gemini_model,
                        exhausted_models=exhausted_models,
                    )
                    for src_name in batch_names:
                        extracted = batch_results.get(src_name, [])
                        fresh_by_source[src_name] = extracted
                        if extracted and src_name in pending_hashes:
                            new_hashes[src_name] = pending_hashes[src_name]
                        logger.info("[%s] %d concert(s) extrait(s) via Gemini.", src_name, len(extracted))
                except DailyQuotaExceededError as exc:
                    logger.error(
                        "%s — arrêt des lots Gemini restants et préservation du cache.",
                        exc,
                    )
                    for remaining_batch in batches[batch_idx - 1 :]:
                        for item in remaining_batch:
                            failed_sources.add(item.source.source)
                    break
                except Exception as exc:
                    logger.error(
                        "Échec du lot Gemini %d/%d (%s) : %s",
                        batch_idx,
                        len(batches),
                        ", ".join(batch_names),
                        exc,
                    )
                    for src_name in batch_names:
                        failed_sources.add(src_name)

    # --- Phase 3 : Fusion avec le cache précédent pour les sources en échec ---
    all_concerts: list[Concert] = []
    preserved_count = 0

    for source in active_sources:
        src_name = source.source
        if src_name in fresh_by_source:
            all_concerts.extend(fresh_by_source[src_name])
        elif src_name in failed_sources:
            cached = previous_by_source.get(src_name, [])
            if cached:
                logger.info(
                    "[%s] Source en échec ce run — %d concert(s) conservé(s) depuis le cache précédent.",
                    src_name,
                    len(cached),
                )
                all_concerts.extend(cached)
                preserved_count += len(cached)
            if src_name in prev_hashes:
                new_hashes[src_name] = prev_hashes[src_name]

    if updated_hashes is not None:
        updated_hashes.clear()
        updated_hashes.update(new_hashes)

    cleaned = deduplicate_and_sort(all_concerts, include_past=include_past)

    # --- Phase 4 : Enrichissement des photos d'artistes (Deezer public API) ---
    if enrich_images:
        cleaned = enrich_concerts_with_images(cleaned, previous_concerts=previous_concerts)

    logger.info(
        "Terminé : %d concert(s) collecté(s) (dont %d issu(s) du cache) -> %d concert(s) propres et uniques.",
        len(all_concerts),
        preserved_count,
        len(cleaned),
    )
    return cleaned
