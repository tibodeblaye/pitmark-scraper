from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import datetime
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

from models.concert import Concert

FRENCH_MONTHS: dict[str, int] = {
    "janvier": 1,
    "janv": 1,
    "jan": 1,
    "fevrier": 2,
    "fevr": 2,
    "fev": 2,
    "mars": 3,
    "mar": 3,
    "avril": 4,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "juil": 7,
    "aout": 8,
    "septembre": 9,
    "sept": 9,
    "sep": 9,
    "octobre": 10,
    "oct": 10,
    "novembre": 11,
    "nov": 11,
    "decembre": 12,
    "dec": 12,
}

UNKNOWN_PRICE_MARKERS = {
    "",
    "null",
    "none",
    "n/a",
    "na",
    "inconnu",
    "unknown",
    "?",
    "-",
    "--",
}


LOWERCASE_PARTICLES = {
    "de",
    "du",
    "des",
    "la",
    "le",
    "les",
    "et",
    "ou",
    "a",
    "à",
    "au",
    "aux",
    "en",
    "sur",
    "sous",
    "par",
    "pour",
    "avec",
    "sans",
    "dans",
    "of",
    "the",
    "and",
    "in",
    "on",
    "at",
    "by",
    "to",
    "for",
    "from",
    "vs",
    "vs.",
    "feat",
    "feat.",
    "ft",
    "ft.",
}

UPPERCASE_EXCEPTIONS = {
    "DJ",
    "MC",
    "TV",
    "FM",
    "UK",
    "US",
    "USA",
    "EP",
    "LP",
    "BPM",
    "UBM",
    "NTO",
    "PNL",
    "SCH",
    "PLK",
    "SDM",
    "MHD",
    "AC/DC",
    "II",
    "III",
    "IV",
    "VI",
    "VII",
    "VIII",
    "IX",
}


def clean_text(value: Optional[str]) -> str:
    """Nettoie les entités HTML et normalise les espaces."""
    if not value:
        return ""
    unescaped = html.unescape(str(value))
    return re.sub(r"\s+", " ", unescaped).strip()


def _capitalize_alpha(token: str) -> str:
    """Met en majuscule la première lettre alphabétique d'un jeton et le reste en minuscules."""
    lowered = token.lower()
    for idx, ch in enumerate(lowered):
        if ch.isalpha():
            return lowered[:idx] + ch.upper() + lowered[idx + 1 :]
    return lowered


def _format_single_word(word: str, *, force_capitalize: bool) -> str:
    if not word:
        return word

    # Ponctuation pure (&, -, :, /, +)
    if not any(ch.isalpha() for ch in word):
        return word

    # Initiales avec points (ex: D.C., J.B.)
    if re.fullmatch(r"(?:[A-Za-zÀ-ÖØ-öø-ÿ]\.){2,}", word):
        return word.upper()

    # Exceptions connues à conserver en majuscules (DJ, MC, NTO, IV, etc.)
    stripped_punct = word.strip("()[]{}\"'.,!?")
    if stripped_punct.upper() in UPPERCASE_EXCEPTIONS:
        return word.replace(stripped_punct, stripped_punct.upper(), 1)

    # Mots composés avec tiret (ex: Jean-Michel, Saint-Émilion)
    if "-" in word and len(word) > 1:
        parts = word.split("-")
        return "-".join(
            _format_single_word(part, force_capitalize=(force_capitalize or i > 0))
            for i, part in enumerate(parts)
        )

    # Élisions avec apostrophe (ex: L'Arbre, D'Or, L'Impératrice)
    apo_match = re.match(r"^([A-Za-zÀ-ÖØ-öø-ÿ]{1,2})(['’])(.+)$", word)
    if apo_match:
        prefix, apo, rest = apo_match.groups()
        prefix_fmt = _capitalize_alpha(prefix) if force_capitalize else prefix.lower()
        rest_fmt = _format_single_word(rest, force_capitalize=True)
        return f"{prefix_fmt}{apo}{rest_fmt}"

    # Casse mixte intentionnelle (ex: Biga*Ranx, McAnuff) : on préserve la casse interne
    has_upper = any(ch.isupper() for ch in word)
    has_lower = any(ch.islower() for ch in word)
    if has_upper and has_lower:
        if not force_capitalize and word.lower() in LOWERCASE_PARTICLES:
            return word.lower()
        # Assure une majuscule sur la première lettre si le mot commençait par une minuscule
        for idx, ch in enumerate(word):
            if ch.isalpha():
                if ch.islower() and (force_capitalize or idx == 0):
                    return word[:idx] + ch.upper() + word[idx + 1 :]
                break
        return word

    # Particules (de, du, la, le, of, the, and...) en minuscules hors début de segment
    if not force_capitalize and word.lower() in LOWERCASE_PARTICLES:
        return word.lower()

    # Ordinaux français (1ère, 2e, 3ème)
    if re.fullmatch(r"\d+(?:er|ere|ère|e|eme|ème)", word.lower()):
        return word.lower()

    return _capitalize_alpha(word)


def normalize_artist_name(raw: Optional[str]) -> str:
    """
    Uniformise la casse d'un nom d'artiste ou d'un plateau multi-artistes :
    première lettre en majuscule, reste en minuscules, sauf particules, acronymes et initiales (D.C., DJ, IV…).
    """
    cleaned = clean_text(raw)
    if not cleaned:
        return ""

    acts = re.split(r"\s+\+\s+", cleaned)
    formatted_acts: list[str] = []

    for act in acts:
        words = act.split(" ")
        formatted_words: list[str] = []
        force_next = True
        for word in words:
            if not word:
                continue
            formatted = _format_single_word(word, force_capitalize=force_next)
            formatted_words.append(formatted)
            force_next = word in {"-", "–", ":", "/", "&"} or word.endswith((":", "(", "["))
        formatted_acts.append(" ".join(formatted_words))

    return " + ".join(formatted_acts)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalize_key(text: str) -> str:
    ascii_text = _strip_accents(clean_text(text).lower())
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def generate_concert_id(artist: str, iso_date: str, venue: str) -> str:
    """Génère un identifiant déterministe (hash SHA-256 tronqué) basé sur artiste + jour + salle."""
    date_day = iso_date[:10]
    canonical = f"{_normalize_key(artist)}|{date_day}|{_normalize_key(venue)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def normalize_date(raw_date: Optional[str]) -> Optional[str]:
    """Convertit une date brute en ISO-8601 strict (YYYY-MM-DDTHH:MM:SS)."""
    if not raw_date:
        return None

    text = clean_text(raw_date)
    if not text:
        return None

    # 1. Tentatives ISO-8601 standards (avec ou sans fuseau / secondes)
    iso_candidate = text.replace(" ", "T")
    if iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"

    # Format date seule YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso_candidate):
        try:
            dt = datetime.strptime(iso_candidate, "%Y-%m-%d")
            return dt.replace(hour=20, minute=0, second=0).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt.replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        pass

    # 2. Format numérique français JJ/MM/AAAA [HHhMM ou HH:MM]
    fr_num = re.search(
        r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?:.*?(\d{1,2})[h:](\d{2}))?",
        text,
        flags=re.IGNORECASE,
    )
    if fr_num:
        day, month, year = int(fr_num.group(1)), int(fr_num.group(2)), int(fr_num.group(3))
        hour = int(fr_num.group(4)) if fr_num.group(4) else 20
        minute = int(fr_num.group(5)) if fr_num.group(5) else 0
        try:
            dt = datetime(year, month, day, hour, minute, 0)
            return dt.strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    # 3. Format texte français : "15 décembre 2026 20h30"
    ascii_lower = _strip_accents(text.lower())
    fr_txt = re.search(
        r"(\d{1,2})\s+([a-z]+)\.?\s+(\d{4})(?:.*?(\d{1,2})[h:](\d{2}))?",
        ascii_lower,
    )
    if fr_txt:
        day = int(fr_txt.group(1))
        month_name = fr_txt.group(2)
        year = int(fr_txt.group(3))
        month = FRENCH_MONTHS.get(month_name)
        if month:
            hour = int(fr_txt.group(4)) if fr_txt.group(4) else 20
            minute = int(fr_txt.group(5)) if fr_txt.group(5) else 0
            try:
                dt = datetime(year, month, day, hour, minute, 0)
                return dt.strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                return None

    return None


def _format_euro_amount(amount: float) -> str:
    if amount <= 0:
        return "Gratuit"
    if float(amount).is_integer():
        return f"{int(amount)} €"
    return f"{amount:.2f}".replace(".", ",") + " €"


def _sanitize_currency(currency: Optional[str]) -> str:
    if not currency:
        return "€"
    cleaned = clean_text(currency)
    match = re.match(r"^(€|\$|£|[A-Za-z]{3})\b", cleaned)
    if not match:
        return "€"
    token = match.group(1).upper()
    if token in {"EUR", "€"}:
        return "€"
    return token


def normalize_price(
    raw_price: Any,
    currency: Optional[str] = None,
    is_free: Optional[bool] = None,
) -> Optional[str]:
    """Formate un tarif en chaîne propre ('15 €', 'Gratuit') ou None si inconnu."""
    if is_free is True:
        return "Gratuit"

    if raw_price is None:
        return None

    if isinstance(raw_price, (int, float)):
        symbol = _sanitize_currency(currency)
        if raw_price <= 0:
            return "Gratuit"
        if symbol == "€":
            return _format_euro_amount(float(raw_price))
        val = int(raw_price) if float(raw_price).is_integer() else f"{raw_price:.2f}"
        return f"{val} {symbol}"

    text = clean_text(str(raw_price))
    lowered = _strip_accents(text.lower())

    if lowered in UNKNOWN_PRICE_MARKERS:
        return None

    if any(token in lowered for token in ("gratuit", "entree libre", "prix libre", "free")):
        if "prix libre" in lowered:
            return "Prix libre"
        return "Gratuit"

    # Nombre pur en chaîne (ex: "15", "15.00", "15,50")
    numeric_match = re.fullmatch(r"(\d+(?:[.,]\d{1,2})?)\s*(?:€|eur|euros?)?", lowered)
    if numeric_match:
        value = float(numeric_match.group(1).replace(",", "."))
        return _format_euro_amount(value)

    # Normalisation légère de la devise dans une chaîne libre (ex: "12€ / 15€")
    formatted = re.sub(r"\s*(?:EUR|euros?)\b", " €", text, flags=re.IGNORECASE)
    formatted = re.sub(r"(\d)\s*€", r"\1 €", formatted)
    return clean_text(formatted) or None


CANONICAL_GENRES: tuple[str, ...] = (
    "Rock",
    "Metal",
    "Électro",
    "Rap / Hip-Hop",
    "Pop",
    "Chanson",
    "Jazz / Soul",
    "Reggae / Dub",
    "Folk / Monde",
)

GENRE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Metal", ("metal", "métal", "hardcore", "sludge", "stoner", "doom", "thrash", "death", "black metal", "grind", "noise rock", "post-metal", "power metal", "heavy")),
    ("Rock", ("rock", "punk", "post-punk", "garage", "grunge", "shoegaze", "psyché", "psyche", "indie", "britpop", "new wave", "cold wave", "alt-rock", "alternative", "fuzz", "tribute")),
    ("Électro", ("electro", "électro", "techno", "house", "dj", "club", "rave", "trance", "synth", "acid", "dnb", "drum and bass", "uk garage", "electronica", "breakbeat", "ambient")),
    ("Rap / Hip-Hop", ("rap", "hip-hop", "hip hop", "trap", "drill", "grime", "boom bap", "mc ", "urban")),
    ("Reggae / Dub", ("reggae", "dub", "sound system", "ska", "dancehall", "roots")),
    ("Jazz / Soul", ("jazz", "soul", "funk", "blues", "r&b", "rnb", "gospel", "swing", "groove", "afrobeat")),
    ("Chanson", ("chanson", "variété", "variete", "française", "francaise")),
    ("Pop", ("pop", "k-pop", "kpop", "disco", "dream pop", "hyperpop")),
    ("Folk / Monde", ("folk", "monde", "world", "acoustique", "classique", "symphonique", "ciné-concert", "cine-concert", "celtique", "oriental", "flamenco", "raï", "rai", "latin", "trad")),
]


def normalize_genre(raw_genre: Optional[str], fallback_context: Optional[str] = None) -> Optional[str]:
    """Normalise un genre musical vers une étiquette canonique propre."""
    for candidate in (raw_genre, fallback_context):
        if not candidate:
            continue
        cleaned = clean_text(candidate)
        if not cleaned:
            continue
        # Correspondance exacte (insensible à la casse/accents)
        norm = _normalize_key(cleaned)
        for canonical in CANONICAL_GENRES:
            if _normalize_key(canonical) == norm:
                return canonical
        # Correspondance par mots-clés
        lowered = cleaned.lower()
        for canonical, keywords in GENRE_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                return canonical
    return None


def normalize_url(raw_url: Optional[str], base_url: str) -> str:
    """Résout une URL relative et garantit une URL HTTP(S) valide."""
    candidate = clean_text(raw_url)
    if not candidate:
        return base_url

    resolved = urljoin(base_url, candidate)
    parsed = urlparse(resolved)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return resolved
    return base_url


def _completeness_score(concert: Concert) -> int:
    """Score permettant de garder la meilleure fiche lors d'un doublon."""
    score = 0
    if concert.price:
        score += 2
    if concert.image_url:
        score += 2
    if not concert.date.endswith("T20:00:00"):
        score += 1
    if concert.url and len(concert.url) > 30:
        score += 1
    return score


def deduplicate_and_sort(
    concerts: list[Concert],
    *,
    include_past: bool = False,
) -> list[Concert]:
    """Filtre les concerts passés, uniformise la casse, dédoublonne par ID et trie chronologiquement."""
    today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    by_id: dict[str, Concert] = {}

    for raw_concert in concerts:
        normalized_artist = normalize_artist_name(raw_concert.artist)
        concert = (
            raw_concert.model_copy(update={"artist": normalized_artist})
            if normalized_artist and normalized_artist != raw_concert.artist
            else raw_concert
        )

        if not include_past:
            try:
                concert_dt = datetime.fromisoformat(concert.date)
                if concert_dt < today_start:
                    continue
            except ValueError:
                continue

        existing = by_id.get(concert.id)
        if existing is None:
            by_id[concert.id] = concert
        else:
            best = concert if _completeness_score(concert) > _completeness_score(existing) else existing
            other = existing if best is concert else concert
            by_id[concert.id] = best.model_copy(
                update={
                    "price": best.price or other.price,
                    "genre": best.genre or other.genre,
                    "image_url": best.image_url or other.image_url,
                }
            )

    return sorted(by_id.values(), key=lambda c: (c.date, c.artist.lower()))
