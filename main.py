from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from models.concert import SourceConfig
from scrapers.llm_extractor import DEFAULT_GEMINI_MODEL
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

    concerts = run_pipeline(
        sources,
        api_key=api_key,
        gemini_model=args.model,
        delay_seconds=args.delay,
        include_past=args.include_past,
    )

    export_concerts(concerts, args.output)
    logging.info("Export terminé : %d concert(s) écrit(s) dans %s", len(concerts), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
