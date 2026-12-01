from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from models.concert import Concert, ExtractedConcertList, SourceConfig
from utils.cleaning import (
    clean_text,
    generate_concert_id,
    normalize_date,
    normalize_price,
    normalize_url,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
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


def extract_clean_content(
    html: str,
    base_url: str,
    *,
    max_chars: int = 35_000,
) -> str:
    """Nettoie le DOM HTML (sans menus, footers, scripts) tout en conservant les liens utiles."""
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


def _build_extraction_prompt(
    cleaned_text: str,
    source: SourceConfig,
    base_url: str,
) -> str:
    today = datetime.now().strftime("%Y-%m-%d")

    if source.type == "promoter":
        context_line = f"Organisateur / Production : {source.venue} (zone : {source.city})."
        venue_rule = (
            "  * venue : nom exact de la salle ou du lieu où se déroule chaque concert (indispensable pour un organisateur multi-salles) ; null uniquement si aucun lieu n'est mentionné.\n"
            "  * city : ville du concert si précisée (ex: 'Bordeaux', 'Talence', 'Pessac'), sinon null.\n"
        )
        scope_rule = (
            "- Extrais tous les concerts, spectacles musicaux, DJ sets ou soirées musicales listés dans le texte ci-dessous.\n"
        )
    elif source.type == "festival":
        context_line = f"Festival : {source.venue} ({source.city})."
        venue_rule = (
            "  * venue : laisser null si le concert a lieu sur le site du festival ; renseigner un lieu précis uniquement si le festival est multi-salles et indique une salle spécifique.\n"
            "  * city : ville si différente de celle du festival, sinon null.\n"
        )
        scope_rule = (
            "- Extrais les artistes / groupes programmés pour la prochaine édition du festival avec leur date exacte (ou la date d'ouverture du festival si seul le week-end global est annoncé et que des artistes sont déjà confirmés).\n"
            "- Si aucun artiste individuel n'est encore annoncé mais que les dates de la prochaine édition sont indiquées, crée une seule entrée avec le nom du festival en tant qu'artist.\n"
        )
    else:
        context_line = f"Salle par défaut : {source.venue} ({source.city})."
        venue_rule = (
            "  * venue : laisser null si le concert a lieu dans la salle par défaut (y compris si un sous-espace interne comme 'Grande Salle', 'Club', 'Salon' ou 'Salle 650' est mentionné) ; ne renseigner un autre nom que pour un concert hors-les-murs dans un lieu tiers distinct.\n"
            "  * city : laisser null sauf si le concert hors-les-murs a lieu dans une autre ville explicitement citée.\n"
        )
        scope_rule = (
            "- Extrais tous les concerts, spectacles musicaux, DJ sets ou soirées musicales listés dans le texte ci-dessous.\n"
        )

    return (
        "Tu es un extracteur de données musicales strict et précis.\n"
        f"Date du jour : {today}.\n"
        f"{context_line}\n"
        f"URL de l'agenda : {base_url}\n\n"
        "Consignes :\n"
        f"{scope_rule}"
        "- Ignore les événements annulés ('Annulé'), les spectacles d'humour/théâtre/danse pure/sport, les ateliers non-concerts, projections cinéma, actualités génériques, éléments de navigation ou publicités.\n"
        "- Pour chaque concert :\n"
        "  * artist : nom de l'artiste, du groupe ou de l'affiche principale (propre, sans date, sans prix et sans mention comme '[COMPLET]' ou 'Complet').\n"
        "  * date : format ISO-8601 strict YYYY-MM-DDTHH:MM:SS (utilise 20:00:00 si l'heure n'est pas indiquée ; déduis l'année cohérente à partir de la date du jour si elle n'est pas répétée).\n"
        f"{venue_rule}"
        "  * price : tarif propre (ex: '15 €', '12 € - 18 €', 'Gratuit'), ou null si non indiqué.\n"
        "  * url : URL exacte vers la fiche concert ou billetterie présente dans les balises [URL: ...], sinon null.\n"
        "- N'invente aucune donnée absente du texte.\n\n"
        "=== CONTENU DE LA PAGE ===\n"
        f"{cleaned_text}\n"
    )


def extract_concerts_with_gemini(
    html: str,
    source: SourceConfig,
    base_url: str,
    *,
    api_key: Optional[str],
    model: str = DEFAULT_GEMINI_MODEL,
) -> list[Concert]:
    """Étape 2 (Fallback IA) : extrait les concerts via Gemini Flash en sortie JSON structurée."""
    if not api_key:
        logger.warning(
            "[%s] Aucune donnée JSON-LD trouvée et GEMINI_API_KEY absente — fallback IA ignoré.",
            source.source,
        )
        return []

    cleaned_text = extract_clean_content(html, base_url)
    if len(cleaned_text) < 50:
        logger.warning("[%s] Contenu texte trop court après nettoyage (%d chars).", source.source, len(cleaned_text))
        return []

    prompt = _build_extraction_prompt(cleaned_text, source, base_url)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )

    max_retries = 2
    response = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedConcertList,
                    temperature=0.1,
                ),
            )
            break
        except genai_errors.APIError as exc:
            if exc.code in {429, 500, 503, 504} and attempt < max_retries:
                backoff = 3.0 * (attempt + 1)
                logger.warning(
                    "[%s] Gemini temporairement indisponible (HTTP %s) — nouvelle tentative dans %.0fs (%d/%d)",
                    source.source,
                    exc.code,
                    backoff,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(backoff)
                continue
            raise

    if response is None:
        return []

    parsed: Optional[ExtractedConcertList] = None
    if getattr(response, "parsed", None) is not None:
        parsed = response.parsed
    elif response.text:
        parsed = ExtractedConcertList.model_validate_json(response.text)

    if not parsed or not parsed.concerts:
        return []

    concerts: list[Concert] = []
    for item in parsed.concerts:
        artist = clean_text(item.artist)
        iso_date = normalize_date(item.date)
        if not artist or not iso_date:
            continue

        venue = clean_text(item.venue) or source.venue
        city = clean_text(item.city) or source.city
        price = normalize_price(item.price)
        url = normalize_url(item.url, base_url)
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
            )
        )

    return concerts
