from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    """Configuration d'une salle, production ou d'un festival à scraper."""

    source: str = Field(..., description="Identifiant court de la source (ex: krakatoa)")
    venue: str = Field(..., description="Nom affiché de la salle ou du festival")
    city: str = Field(..., description="Ville par défaut")
    url: str = Field(..., description="URL de la page agenda ou programmation")
    type: Literal["venue", "promoter", "festival"] = Field(
        default="venue",
        description="Type de source : salle fixe ('venue'), producteur multi-salles ('promoter') ou festival ('festival')",
    )
    max_pages: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Nombre maximum de pages paginées à parcourir pour cette source",
    )
    enabled: bool = Field(default=True, description="Active ou désactive cette source")


class Concert(BaseModel):
    """Schéma strict d'un concert exporté dans concerts.json pour Pitmark."""

    id: str = Field(..., description="Identifiant unique (hash artiste + date + salle)")
    artist: str = Field(..., description="Nom de l'artiste ou du groupe")
    date: str = Field(..., description="Date ISO-8601 (YYYY-MM-DDTHH:MM:SS)")
    venue: str = Field(..., description="Nom de la salle")
    city: str = Field(..., description="Ville")
    price: Optional[str] = Field(default=None, description="Prix formaté, Gratuit, ou null si inconnu")
    url: str = Field(..., description="Lien vers la fiche concert ou la billetterie")
    source: str = Field(..., description="Nom de la source")
    genre: Optional[str] = Field(default=None, description="Genre musical principal (ex: Rock, Metal, Électro, Pop, Rap / Hip-Hop, Chanson, Jazz / Soul, Reggae / Dub, Folk / Monde)")
    image_url: Optional[str] = Field(default=None, description="URL de la photo de l'artiste (null si inconnue)")


class ExtractedConcert(BaseModel):
    """Schéma intermédiaire utilisé pour la sortie JSON structurée de Gemini."""

    artist: str = Field(..., description="Nom de l'artiste, du groupe ou du plateau principal")
    date: str = Field(
        ...,
        description=(
            "Date et heure au format ISO-8601 YYYY-MM-DDTHH:MM:SS "
            "(utiliser 20:00:00 si l'heure n'est pas précisée)"
        ),
    )
    venue: Optional[str] = Field(
        default=None,
        description="Nom de la salle si mentionné explicitement (ou hors-les-murs), sinon null",
    )
    city: Optional[str] = Field(
        default=None,
        description="Ville si différente de la ville par défaut, sinon null",
    )
    price: Optional[str] = Field(
        default=None,
        description="Tarif lisible (ex: '15 €', '12 € - 18 €', 'Gratuit'), ou null si inconnu",
    )
    genre: Optional[str] = Field(
        default=None,
        description="Genre musical parmi : Rock, Metal, Électro, Rap / Hip-Hop, Pop, Chanson, Jazz / Soul, Reggae / Dub, Folk / Monde (ou null si incertain)",
    )
    url: Optional[str] = Field(
        default=None,
        description="URL absolue vers la fiche concert ou la billetterie, ou null si absente",
    )


class ExtractedConcertList(BaseModel):
    """Conteneur racine retourné par l'API Gemini en mode JSON structuré."""

    concerts: list[ExtractedConcert] = Field(default_factory=list)


class BatchExtractedConcert(ExtractedConcert):
    """Concert extrait dans un lot multi-sources Gemini, rattaché à son identifiant de source."""

    source: str = Field(
        ...,
        description="Identifiant exact de la source indiqué dans l'en-tête === SOURCE: <id> ===",
    )


class BatchExtractedConcertList(BaseModel):
    """Conteneur racine retourné par Gemini lors d'une extraction par lots multi-sources."""

    concerts: list[BatchExtractedConcert] = Field(default_factory=list)
