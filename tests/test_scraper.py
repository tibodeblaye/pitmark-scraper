from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta

from models.concert import Concert, SourceConfig
from scrapers.jsonld_extractor import extract_concerts_from_jsonld
from scrapers.llm_extractor import extract_clean_content
from utils.cleaning import (
    deduplicate_and_sort,
    generate_concert_id,
    normalize_date,
    normalize_price,
)


class TestCleaningAndJsonLd(unittest.TestCase):
    def setUp(self) -> None:
        self.source = SourceConfig(
            source="krakatoa",
            venue="Le Krakatoa",
            city="Bordeaux",
            url="https://krakatoa.org/agenda",
            enabled=True,
        )

    def test_normalize_date_formats(self) -> None:
        self.assertEqual(normalize_date("2026-12-15T20:30:00+01:00"), "2026-12-15T20:30:00")
        self.assertEqual(normalize_date("2026-12-15"), "2026-12-15T20:00:00")
        self.assertEqual(normalize_date("15/12/2026 20h30"), "2026-12-15T20:30:00")
        self.assertEqual(normalize_date("15 décembre 2026 21:00"), "2026-12-15T21:00:00")

    def test_normalize_price(self) -> None:
        self.assertEqual(normalize_price(15, "EUR"), "15 €")
        self.assertEqual(normalize_price(0, "EUR"), "Gratuit")
        self.assertEqual(normalize_price("Entrée libre"), "Gratuit")
        self.assertEqual(normalize_price("15.5", "EUR"), "15,50 €")
        self.assertIsNone(normalize_price("null"))
        self.assertIsNone(normalize_price(None))

    def test_jsonld_extraction_and_deduplication(self) -> None:
        future_a = (datetime.now() + timedelta(days=10)).strftime("%Y-%m-%d")
        future_b = (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d")
        past_date = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")

        html = f"""
        <html><head>
        <script type="application/ld+json">
        {{
          "@context": "https://schema.org",
          "@graph": [
            {{
              "@type": "MusicEvent",
              "name": "Concert A",
              "performer": [{{"@type": "MusicGroup", "name": "Ibeyi"}}],
              "startDate": "{future_a}T20:30:00+01:00",
              "location": {{"@type": "Place", "name": "Le Krakatoa", "address": {{"addressLocality": "Bordeaux"}}}},
              "offers": {{"@type": "Offer", "price": "24", "priceCurrency": "EUR", "url": "/billetterie/ibeyi"}},
              "url": "/agenda/ibeyi"
            }},
            {{
              "@type": "MusicEvent",
              "name": "Ibeyi",
              "startDate": "{future_a}",
              "url": "/agenda/ibeyi-doublon"
            }},
            {{
              "@type": "Event",
              "name": "Kid Kapichi",
              "startDate": "{future_b}T21:00:00",
              "isAccessibleForFree": true,
              "url": "https://krakatoa.org/agenda/kid-kapichi"
            }},
            {{
              "@type": "MusicEvent",
              "name": "Concert Passé",
              "startDate": "{past_date}T20:00:00"
            }}
          ]
        }}
        </script>
        </head><body></body></html>
        """

        raw = extract_concerts_from_jsonld(html, self.source, self.source.url)
        self.assertEqual(len(raw), 4)

        cleaned = deduplicate_and_sort(raw, include_past=False)
        self.assertEqual(len(cleaned), 2)

        # Tri chronologique : future_b avant future_a
        self.assertEqual(cleaned[0].artist, "Kid Kapichi")
        self.assertEqual(cleaned[0].price, "Gratuit")
        self.assertEqual(cleaned[1].artist, "Ibeyi")
        self.assertEqual(cleaned[1].price, "24 €")
        self.assertEqual(cleaned[1].date, f"{future_a}T20:30:00")
        self.assertEqual(cleaned[1].url, "https://krakatoa.org/agenda/ibeyi")

        # Vérifie le schéma JSON exact attendu
        expected_keys = {"id", "artist", "date", "venue", "city", "price", "url", "source"}
        for concert in cleaned:
            self.assertEqual(set(concert.model_dump().keys()), expected_keys)
            self.assertEqual(
                concert.id,
                generate_concert_id(concert.artist, concert.date, concert.venue),
            )

    def test_clean_content_preserves_links_and_strips_noise(self) -> None:
        html = """
        <html>
          <head><script>var x = 1;</script><style>.a{}</style></head>
          <body>
            <header><nav><a href="/menu">Menu</a></nav></header>
            <main>
              <article>
                <h2>Ibeyi</h2>
                <p>5 décembre 2026 - 20h30</p>
                <a href="/agenda/ibeyi">Billetterie</a>
              </article>
            </main>
            <footer>Mentions légales</footer>
          </body>
        </html>
        """
        cleaned = extract_clean_content(html, "https://krakatoa.org/agenda")
        self.assertIn("Ibeyi", cleaned)
        self.assertIn("https://krakatoa.org/agenda/ibeyi", cleaned)
        self.assertNotIn("var x = 1", cleaned)
        self.assertNotIn("Mentions légales", cleaned)


if __name__ == "__main__":
    unittest.main()
