from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from models.concert import Concert, SourceConfig
from scrapers.llm_extractor import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_BATCH_SOURCES,
)
from scrapers.pipeline import run_pipeline

BASE_DIR = Path(__file__).resolve().parent


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Réduit le bruit des bibliothèques HTTP sous-jacentes
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)


def load_sources(path: Path) -> list[SourceConfig]:
    with path.open("r", encoding="utf-8") as fh:
        raw_items = json.load(fh)
    return [SourceConfig.model_validate(item) for item in raw_items]


def load_existing_concerts(path: Path) -> list[Concert]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw_items = json.load(fh)
        if not isinstance(raw_items, list):
            return []
        return [Concert.model_validate(item) for item in raw_items]
    except Exception as exc:
        logging.warning("Impossible de lire le cache existant %s (%s) — ignoré.", path, exc)
        return []


def load_content_hashes(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}
    except Exception as exc:
        logging.warning("Impossible de lire le cache de hashes %s (%s) — ignoré.", path, exc)
        return {}


def export_content_hashes(hashes: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = dict(sorted(hashes.items()))
    with path.open("w", encoding="utf-8") as fh:
        json.dump(ordered, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def export_concerts(concerts: list, output_path: Path) -> None:
    payload = [concert.model_dump() for concert in concerts]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pitmark Scraper — Extraction hybride (JSON-LD + Gemini) d'agendas concerts.",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=BASE_DIR / "sources.json",
        help="Chemin vers le fichier de configuration des sources (défaut: sources.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "concerts.json",
        help="Chemin du fichier JSON de sortie (défaut: concerts.json)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=float(os.getenv("REQUEST_DELAY_SECONDS", "2.0")),
        help="Délai de politesse en secondes entre deux requêtes (défaut: 2.0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        help=f"Modèle Gemini utilisé en fallback (défaut: {DEFAULT_GEMINI_MODEL})",
    )
    parser.add_argument(
        "--include-past",
        action="store_true",
        default=os.getenv("INCLUDE_PAST_EVENTS", "false").lower() == "true",
        help="Inclure aussi les concerts dont la date est passée",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("GEMINI_BATCH_SIZE", str(DEFAULT_MAX_BATCH_SOURCES))),
        help=f"Nombre max de sources regroupées par appel Gemini (défaut: {DEFAULT_MAX_BATCH_SOURCES})",
    )
    parser.add_argument(
        "--hashes",
        type=Path,
        default=BASE_DIR / "content_hashes.json",
        help="Chemin du cache SHA-256 des pages pour éviter les appels Gemini inutiles",
    )
    parser.add_argument(
        "--force-llm",
        action="store_true",
        help="Ignore le cache de hashes et force la ré-extraction Gemini",
    )
    parser.add_argument(
        "--only-sources",
        type=str,
        default="",
        help="Liste de slugs séparés par des virgules à scraper uniquement (conserve les autres du cache)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ne pas conserver les concerts précédents d'une source en cas d'erreur",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Désactive l'enrichissement des photos d'artistes via Deezer",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Active les logs détaillés (DEBUG)",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(BASE_DIR / ".env")
    args = parse_args()
    configure_logging(verbose=args.verbose)

    if not args.sources.exists():
        logging.error("Fichier de sources introuvable : %s", args.sources)
        return 1

    sources = load_sources(args.sources)
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
    previous_concerts = [] if args.no_cache else load_existing_concerts(args.output)
    previous_hashes = {} if (args.no_cache or args.force_llm) else load_content_hashes(args.hashes)
    if previous_concerts:
        logging.info("Cache chargé : %d concert(s) existant(s) depuis %s.", len(previous_concerts), args.output)
    if previous_hashes:
        logging.info("Cache hash chargé : %d empreinte(s) depuis %s.", len(previous_hashes), args.hashes)

    only_slugs = {s.strip() for s in args.only_sources.split(",") if s.strip()}
    if only_slugs:
        target_sources = [s for s in sources if s.source in only_slugs]
        preserved_other_concerts = [c for c in previous_concerts if c.source not in only_slugs]
        updated_hashes: dict[str, str] = {}
        scraped = run_pipeline(
            target_sources,
            api_key=api_key,
            gemini_model=args.model,
            delay_seconds=args.delay,
            include_past=args.include_past,
            previous_concerts=previous_concerts,
            previous_hashes=previous_hashes,
            updated_hashes=updated_hashes,
            force_llm=args.force_llm,
            max_batch_sources=max(1, args.batch_size),
            enrich_images=not args.skip_images,
        )
        from utils.cleaning import deduplicate_and_sort
        concerts = deduplicate_and_sort(preserved_other_concerts + scraped, include_past=args.include_past)
        merged_hashes = dict(previous_hashes)
        merged_hashes.update(updated_hashes)
        export_content_hashes(merged_hashes, args.hashes)
    else:
        updated_hashes = {}
        concerts = run_pipeline(
            sources,
            api_key=api_key,
            gemini_model=args.model,
            delay_seconds=args.delay,
            include_past=args.include_past,
            previous_concerts=previous_concerts,
            previous_hashes=previous_hashes,
            updated_hashes=updated_hashes,
            force_llm=args.force_llm,
            max_batch_sources=max(1, args.batch_size),
            enrich_images=not args.skip_images,
        )
        export_content_hashes(updated_hashes, args.hashes)

    export_concerts(concerts, args.output)
    logging.info("Export terminé : %d concert(s) écrit(s) dans %s", len(concerts), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
