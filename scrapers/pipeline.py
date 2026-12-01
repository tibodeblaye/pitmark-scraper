from __future__ import annotations

import logging
from typing import Optional

from models.concert import Concert, SourceConfig
from scrapers.fetcher import PoliteFetcher
from scrapers.jsonld_extractor import extract_concerts_from_jsonld
from scrapers.llm_extractor import DEFAULT_GEMINI_MODEL, extract_concerts_with_gemini
from utils.cleaning import deduplicate_and_sort

logger = logging.getLogger(__name__)


def scrape_source(
    source: SourceConfig,
    fetcher: PoliteFetcher,
    *,
    api_key: Optional[str],
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> list[Concert]:
    """Scrape une source unique avec stratégie hybride : JSON-LD d'abord, Gemini Flash en fallback."""
    logger.info("[%s] Téléchargement de %s ...", source.source, source.url)
    try:
        html, final_url = fetcher.fetch(source.url)
    except Exception as exc:
        logger.error("[%s] Échec HTTP sur %s : %s", source.source, source.url, exc)
        return []

    # Étape 1 : Priorité aux données structurées JSON-LD
    try:
        jsonld_concerts = extract_concerts_from_jsonld(html, source, final_url)
        if jsonld_concerts:
            logger.info(
                "[%s] %d concert(s) extrait(s) via JSON-LD.",
                source.source,
                len(jsonld_concerts),
            )
            return jsonld_concerts
    except Exception as exc:
        logger.warning(
            "[%s] Erreur durant l'extraction JSON-LD (%s) — passage au fallback IA.",
            source.source,
            exc,
        )

    # Étape 2 : Fallback Gemini Flash
    logger.info("[%s] Aucun JSON-LD exploitable — bascule sur Gemini (%s).", source.source, gemini_model)
    try:
        llm_concerts = extract_concerts_with_gemini(
            html,
            source,
            final_url,
            api_key=api_key,
            model=gemini_model,
        )
        logger.info(
            "[%s] %d concert(s) extrait(s) via Gemini.",
            source.source,
            len(llm_concerts),
        )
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
) -> list[Concert]:
    """Exécute le scraping sur toutes les sources actives, dédoublonne et trie les concerts."""
    active_sources = [s for s in sources if s.enabled]
    logger.info("Démarrage du scraping sur %d source(s) active(s).", len(active_sources))

    all_concerts: list[Concert] = []
    with PoliteFetcher(delay_seconds=delay_seconds) as fetcher:
        for source in active_sources:
            try:
                concerts = scrape_source(
                    source,
                    fetcher,
                    api_key=api_key,
                    gemini_model=gemini_model,
                )
                all_concerts.extend(concerts)
            except Exception as exc:
                # Garde-fou final : une source en erreur ne doit jamais interrompre le lot
                logger.exception("[%s] Erreur inattendue : %s", source.source, exc)

    cleaned = deduplicate_and_sort(all_concerts, include_past=include_past)
    logger.info(
        "Terminé : %d concert(s) brut(s) -> %d concert(s) propres et uniques.",
        len(all_concerts),
        len(cleaned),
    )
    return cleaned
