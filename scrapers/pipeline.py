from __future__ import annotations

import logging
from typing import Optional

from models.concert import Concert, SourceConfig
from scrapers.fetcher import PoliteFetcher
from scrapers.jsonld_extractor import extract_concerts_from_jsonld
from scrapers.llm_extractor import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_BATCH_CHARS,
    DEFAULT_MAX_BATCH_SOURCES,
    DailyQuotaExceededError,
    PendingLlmItem,
    build_llm_batches,
    extract_clean_content,
    extract_concerts_batch_with_gemini,
    extract_concerts_with_gemini,
)
from utils.cleaning import deduplicate_and_sort

logger = logging.getLogger(__name__)


def scrape_source(
    source: SourceConfig,
    fetcher: PoliteFetcher,
    *,
    api_key: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> list[Concert]:
    """Scrape une source unique (mode unitaire) : JSON-LD d'abord, Gemini en fallback."""
    logger.info("[%s] Téléchargement de %s ...", source.source, source.url)
    try:
        html, final_url = fetcher.fetch(source.url)
    except Exception as exc:
        logger.error("[%s] Échec HTTP sur %s : %s", source.source, source.url, exc)
        return []

    try:
        jsonld_concerts = extract_concerts_from_jsonld(html, source, final_url)
        if jsonld_concerts:
            logger.info("[%s] %d concert(s) extrait(s) via JSON-LD.", source.source, len(jsonld_concerts))
            return jsonld_concerts
    except Exception as exc:
        logger.warning("[%s] Erreur durant l'extraction JSON-LD (%s) — passage au fallback IA.", source.source, exc)

    try:
        llm_concerts = extract_concerts_with_gemini(
            html,
            source,
            final_url,
            api_key=api_key,
            model=gemini_model,
        )
        logger.info("[%s] %d concert(s) extrait(s) via Gemini.", source.source, len(llm_concerts))
        return llm_concerts
    except Exception as exc:
        logger.error("[%s] Échec du fallback Gemini : %s", source.source, exc)
        return []


def run_pipeline(
    sources: list[SourceConfig],
    *,
    api_key: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    delay_seconds: float = 2.0,
    include_past: bool = False,
    previous_concerts: Optional[list[Concert]] = None,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    max_batch_sources: int = DEFAULT_MAX_BATCH_SOURCES,
) -> list[Concert]:
    """
    Exécute le scraping en 3 phases :
    1. Téléchargement poli + extraction JSON-LD prioritaire sur toutes les sources.
    2. Extraction Gemini groupée par lots (batching) pour les sources sans JSON-LD.
    3. Fusion avec le cache précédent pour les sources en échec, puis dédoublonnage et tri.
    """
    active_sources = [s for s in sources if s.enabled]
    logger.info("Démarrage du scraping sur %d source(s) active(s).", len(active_sources))

    fresh_by_source: dict[str, list[Concert]] = {}
    failed_sources: set[str] = set()
    pending_llm: list[PendingLlmItem] = []

    # --- Phase 1 : Téléchargement & JSON-LD prioritaire ---
    with PoliteFetcher(delay_seconds=delay_seconds) as fetcher:
        for source in active_sources:
            logger.info("[%s] Téléchargement de %s ...", source.source, source.url)
            try:
                html, final_url = fetcher.fetch(source.url)
            except Exception as exc:
                logger.error("[%s] Échec HTTP sur %s : %s", source.source, source.url, exc)
                failed_sources.add(source.source)
                continue

            try:
                jsonld_concerts = extract_concerts_from_jsonld(html, source, final_url)
                if jsonld_concerts:
                    logger.info(
                        "[%s] %d concert(s) extrait(s) via JSON-LD.",
                        source.source,
                        len(jsonld_concerts),
                    )
                    fresh_by_source[source.source] = jsonld_concerts
                    continue
            except Exception as exc:
                logger.warning(
                    "[%s] Erreur durant l'extraction JSON-LD (%s) — mise en file d'attente Gemini.",
                    source.source,
                    exc,
                )

            cleaned_text = extract_clean_content(html, final_url)
            if len(cleaned_text) < 50:
                logger.warning("[%s] Contenu trop court (%d chars) — aucun concert extrait.", source.source, len(cleaned_text))
                fresh_by_source[source.source] = []
                continue

            pending_llm.append(
                PendingLlmItem(source=source, base_url=final_url, cleaned_text=cleaned_text)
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
                    logger.error("Échec du lot Gemini %d/%d (%s) : %s", batch_idx, len(batches), ", ".join(batch_names), exc)
                    for src_name in batch_names:
                        failed_sources.add(src_name)

    # --- Phase 3 : Fusion avec le cache précédent pour les sources en échec ---
    previous_by_source: dict[str, list[Concert]] = {}
    for concert in previous_concerts or []:
        previous_by_source.setdefault(concert.source, []).append(concert)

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

    cleaned = deduplicate_and_sort(all_concerts, include_past=include_past)
    logger.info(
        "Terminé : %d concert(s) collecté(s) (dont %d issu(s) du cache) -> %d concert(s) propres et uniques.",
        len(all_concerts),
        preserved_count,
        len(cleaned),
    )
    return cleaned
