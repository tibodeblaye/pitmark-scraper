from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from models.concert import Concert, SourceConfig
from scrapers.jsonld_extractor import extract_concerts_from_jsonld
from scrapers.llm_extractor import (
    DailyQuotaExceededError,
    PendingLlmItem,
    build_llm_batches,
    extract_clean_content,
)
from scrapers.pipeline import find_next_page_url, run_pipeline
from utils.cleaning import (
    deduplicate_and_sort,
    generate_concert_id,
    normalize_artist_name,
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

    def test_normalize_artist_name(self) -> None:
        self.assertEqual(normalize_artist_name("JASON MIST"), "Jason Mist")
        self.assertEqual(normalize_artist_name("DOODSESKADER + YOUSSEF FUTUR"), "Doodseskader + Youssef Futur")
        self.assertEqual(normalize_artist_name("FONTAINES D.C."), "Fontaines D.C.")
        self.assertEqual(normalize_artist_name("CŒUR DE PIRATE + SUZANNE BELAUBRE"), "Cœur de Pirate + Suzanne Belaubre")
        self.assertEqual(normalize_artist_name("L'ARBRE SANS FIN"), "L'Arbre sans Fin")
        self.assertEqual(normalize_artist_name("RHAPSODY OF FIRE + SERIOUS BLACK"), "Rhapsody of Fire + Serious Black")
        self.assertEqual(normalize_artist_name("aupinard"), "Aupinard")
        self.assertEqual(normalize_artist_name("Biga*Ranx"), "Biga*Ranx")
        self.assertEqual(normalize_artist_name("NTO"), "NTO")
        self.assertEqual(normalize_artist_name("VINCENT PEIRANI - LIVING BEING IV"), "Vincent Peirani - Living Being IV")

    def test_find_next_page_url_drupal_and_wordpress(self) -> None:
        drupal_html = '<html><body><a href="?page=1">Suivant</a></body></html>'
        next_drupal = find_next_page_url(
            drupal_html,
            "https://krakatoa.org/agenda",
            page_number=1,
            visited_urls={"https://krakatoa.org/agenda"},
        )
        self.assertEqual(next_drupal, "https://krakatoa.org/agenda?page=1")

        wp_html = '<html><body><a href="https://bienpublic-bordeaux.com/programme/page/2/">2</a></body></html>'
        next_wp = find_next_page_url(
            wp_html,
            "https://bienpublic-bordeaux.com/programme/",
            page_number=1,
            visited_urls={"https://bienpublic-bordeaux.com/programme/"},
        )
        self.assertEqual(next_wp, "https://bienpublic-bordeaux.com/programme/page/2/")

    def test_normalize_price(self) -> None:
        self.assertEqual(normalize_price(15, "EUR"), "15 €")
        self.assertEqual(normalize_price(5, "EUR\t\t\tCLASS=\t\t\tCLASS="), "5 €")
        self.assertEqual(normalize_price(0, "EUR"), "Gratuit")
        self.assertEqual(normalize_price("Entrée libre"), "Gratuit")
        self.assertEqual(normalize_price("15.5", "EUR"), "15,50 €")
        self.assertIsNone(normalize_price("null"))
        self.assertIsNone(normalize_price(None))

    def test_jsonld_ignores_organization_placeholder_and_non_music_events(self) -> None:
        future_date = (datetime.now() + timedelta(days=12)).strftime("%Y-%m-%d")
        html = f"""
        <html><head><script type="application/ld+json">
        [
          {{
            "@type": "Event",
            "name": "JASON MIST",
            "performer": "Organization",
            "startDate": "{future_date}T20:00:00+01:00",
            "offers": {{"@type": "Offer", "price": "5", "priceCurrency": "EUR\\t\\tCLASS="}},
            "url": "https://linconnue.fr/event/jason-mist/"
          }},
          {{
            "@type": "Event",
            "name": "Stage jeu en groupe",
            "performer": "Organization",
            "startDate": "{future_date}T14:00:00+01:00",
            "url": "https://linconnue.fr/event/stage-jeu-en-groupe/"
          }},
          {{
            "@type": "Event",
            "name": "Cinémarne - Projection film",
            "performer": "Organization",
            "startDate": "{future_date}T19:30:00+01:00",
            "url": "https://www.crous-bordeaux.fr/evenement/cinemarne/"
          }}
        ]
        </script></head><body></body></html>
        """
        extracted = extract_concerts_from_jsonld(html, self.source, self.source.url)
        self.assertEqual(len(extracted), 1)
        self.assertEqual(extracted[0].artist, "Jason Mist")
        self.assertEqual(extracted[0].price, "5 €")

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

        self.assertEqual(cleaned[0].artist, "Kid Kapichi")
        self.assertEqual(cleaned[0].price, "Gratuit")
        self.assertEqual(cleaned[1].artist, "Ibeyi")
        self.assertEqual(cleaned[1].price, "24 €")
        self.assertEqual(cleaned[1].date, f"{future_a}T20:30:00")
        self.assertEqual(cleaned[1].url, "https://krakatoa.org/agenda/ibeyi")

        expected_keys = {"id", "artist", "date", "venue", "city", "price", "url", "source", "genre", "image_url"}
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

    def test_clean_content_extracts_xml_sitemap_events(self) -> None:
        sitemap = """<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://www.arkeaarena.com/</loc></url>
          <url><loc>https://www.arkeaarena.com/evenements/muse-the-wow-signal-europa-tour-12-janvier-au-13-janvier-billetterie-bordeaux</loc></url>
        </urlset>
        """
        cleaned = extract_clean_content(sitemap, "https://www.arkeaarena.com/sitemap.xml")
        self.assertIn("muse the wow signal europa tour", cleaned)
        self.assertIn("https://www.arkeaarena.com/evenements/muse-the-wow-signal-europa-tour-12-janvier-au-13-janvier-billetterie-bordeaux", cleaned)
        self.assertNotIn("[URL: https://www.arkeaarena.com/]", cleaned)

        dated_sitemap = """<?xml version="1.0" encoding="UTF-8"?>
        <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
          <url><loc>https://lebikini.com/2020/01/10/old-show</loc></url>
          <url><loc>https://lebikini.com/2029/12/08/bruce-dickinson</loc></url>
        </urlset>
        """
        cleaned_dated = extract_clean_content(dated_sitemap, "https://lebikini.com/sitemap.xml")
        self.assertIn("2029-12-08 bruce dickinson", cleaned_dated)
        self.assertNotIn("old show", cleaned_dated)

    def test_find_next_page_url_formidable_views(self) -> None:
        from scrapers.pipeline import find_next_page_url

        frm_html = '<div class="frm_pagination_cont"><a href="#" frm-page="1" frm-view-id="1554">Faire défiler pour charger plus</a></div>'
        self.assertEqual(
            find_next_page_url(frm_html, "https://la-sirene.fr/agenda/", page_number=1, visited_urls=set()),
            "https://la-sirene.fr/agenda/?frm-page-1554=2",
        )
        self.assertIsNone(
            find_next_page_url("<div>Fin de liste</div>", "https://la-sirene.fr/agenda/?frm-page-1554=4", page_number=4, visited_urls=set()),
        )


class TestBatchingAndCachePreservation(unittest.TestCase):
    def test_build_llm_batches_packs_19_sources_efficiently(self) -> None:
        # Tailles réalistes des 19 sources non-JSON-LD (après plafond 16k/source)
        realistic_sizes = [
            16000, 16000, 9086, 8664, 6505, 4104, 3793, 3769, 3538,
            3305, 3045, 2612, 2249, 2239, 1013, 959, 889, 833, 216,
        ]
        items = [
            PendingLlmItem(
                source=SourceConfig(
                    source=f"src-{i}",
                    venue=f"Salle {i}",
                    city="Bordeaux",
                    url=f"https://example.org/{i}",
                ),
                base_url=f"https://example.org/{i}",
                cleaned_text="x" * size,
            )
            for i, size in enumerate(realistic_sizes)
        ]

        batches = build_llm_batches(items, max_batch_chars=24_000, max_batch_sources=5)
        self.assertLessEqual(len(batches), 5)
        self.assertEqual(sum(len(b) for b in batches), len(items))
        for batch in batches:
            self.assertLessEqual(len(batch), 5)
            self.assertLessEqual(sum(len(i.cleaned_text) for i in batch), 24_000)

    def test_pipeline_preserves_cache_and_stops_on_daily_quota(self) -> None:
        future_date = (datetime.now() + timedelta(days=15)).strftime("%Y-%m-%dT20:30:00")
        past_date = (datetime.now() - timedelta(days=3)).strftime("%Y-%m-%dT20:30:00")

        sources = [
            SourceConfig(source="src-ok", venue="Salle OK", city="Bordeaux", url="https://ok.test"),
            SourceConfig(source="src-quota-1", venue="Salle Q1", city="Bordeaux", url="https://q1.test"),
            SourceConfig(source="src-quota-2", venue="Salle Q2", city="Bordeaux", url="https://q2.test"),
        ]

        previous = [
            Concert(
                id=generate_concert_id("Old Artist Replaced", future_date, "Salle OK"),
                artist="Old Artist Replaced",
                date=future_date,
                venue="Salle OK",
                city="Bordeaux",
                price=None,
                url="https://ok.test/old",
                source="src-ok",
            ),
            Concert(
                id=generate_concert_id("Cached Future Artist", future_date, "Salle Q1"),
                artist="Cached Future Artist",
                date=future_date,
                venue="Salle Q1",
                city="Bordeaux",
                price="15 €",
                url="https://q1.test/cached",
                source="src-quota-1",
            ),
            Concert(
                id=generate_concert_id("Cached Past Artist", past_date, "Salle Q1"),
                artist="Cached Past Artist",
                date=past_date,
                venue="Salle Q1",
                city="Bordeaux",
                price=None,
                url="https://q1.test/past",
                source="src-quota-1",
            ),
        ]

        jsonld_html = f"""
        <html><head><script type="application/ld+json">
        {{"@type":"MusicEvent","name":"Fresh Artist","startDate":"{future_date}","url":"https://ok.test/fresh"}}
        </script></head><body></body></html>
        """
        plain_html = "<html><body><main>" + ("Concert à venir très bientôt " * 10) + "</main></body></html>"

        def fake_fetch(self_fetcher, url: str) -> tuple[str, str]:
            if "ok.test" in url:
                return jsonld_html, url
            return plain_html, url

        call_count = 0

        def fake_gemini_batch(batch, *, api_key, model, exhausted_models=None):
            nonlocal call_count
            call_count += 1
            raise DailyQuotaExceededError("Quota journalier atteint")

        with patch("scrapers.fetcher.PoliteFetcher.fetch", fake_fetch), patch(
            "scrapers.pipeline.extract_concerts_batch_with_gemini",
            side_effect=fake_gemini_batch,
        ):
            result = run_pipeline(
                sources,
                api_key="dummy-key",
                delay_seconds=0.0,
                previous_concerts=previous,
                max_batch_sources=1,  # Force 2 lots pour vérifier l'arrêt immédiat au 1er 429
                enrich_images=False,
            )

        # Le 2e lot Gemini ne doit JAMAIS être appelé après un DailyQuotaExceededError
        self.assertEqual(call_count, 1)

        artists = {c.artist for c in result}
        # src-ok a été rafraîchi (Fresh Artist remplace Old Artist Replaced)
        self.assertIn("Fresh Artist", artists)
        self.assertNotIn("Old Artist Replaced", artists)
        # src-quota-1 a conservé son concert à venir du cache mais purgé le concert passé
        self.assertIn("Cached Future Artist", artists)
        self.assertNotIn("Cached Past Artist", artists)

    def test_pipeline_skips_gemini_when_content_hash_is_unchanged(self) -> None:
        from scrapers.pipeline import compute_content_hash
        from scrapers.llm_extractor import extract_clean_content

        future_date = (datetime.now() + timedelta(days=20)).strftime("%Y-%m-%dT20:00:00")
        sources = [
            SourceConfig(source="src-same", venue="Salle Same", city="Paris", url="https://same.test"),
            SourceConfig(source="src-changed", venue="Salle Changed", city="Paris", url="https://changed.test"),
        ]
        same_html = "<html><body><main>" + ("Concert inchangé à Paris le 20 janvier " * 8) + "</main></body></html>"
        changed_html = "<html><body><main>" + ("Nouveau concert fraîchement annoncé à Paris " * 8) + "</main></body></html>"

        same_hash = compute_content_hash(extract_clean_content(same_html, "https://same.test"))

        cached_same = Concert(
            id=generate_concert_id("Cached Same Artist", future_date, "Salle Same"),
            artist="Cached Same Artist",
            date=future_date,
            venue="Salle Same",
            city="Paris",
            price="25 €",
            url="https://same.test/concert",
            source="src-same",
            genre="Rock",
        )
        fresh_changed = Concert(
            id=generate_concert_id("Fresh Changed Artist", future_date, "Salle Changed"),
            artist="Fresh Changed Artist",
            date=future_date,
            venue="Salle Changed",
            city="Paris",
            price="30 €",
            url="https://changed.test/concert",
            source="src-changed",
            genre="Électro",
        )

        def fake_fetch(self_fetcher, url: str) -> tuple[str, str]:
            return (same_html, url) if "same.test" in url else (changed_html, url)

        called_sources: list[str] = []

        def fake_gemini_batch(batch, *, api_key, model, exhausted_models=None):
            for item in batch:
                called_sources.append(item.source.source)
            return {"src-changed": [fresh_changed]}

        updated_hashes: dict[str, str] = {}
        with patch("scrapers.fetcher.PoliteFetcher.fetch", fake_fetch), patch(
            "scrapers.pipeline.extract_concerts_batch_with_gemini",
            side_effect=fake_gemini_batch,
        ):
            result = run_pipeline(
                sources,
                api_key="dummy-key",
                delay_seconds=0.0,
                previous_concerts=[cached_same],
                previous_hashes={"src-same": same_hash, "src-changed": "outdated-hash"},
                updated_hashes=updated_hashes,
                enrich_images=False,
            )

        # Seule la source modifiée doit être envoyée à Gemini
        self.assertEqual(called_sources, ["src-changed"])
        artists = {c.artist for c in result}
        self.assertIn("Cached Same Artist", artists)
        self.assertIn("Fresh Changed Artist", artists)
        self.assertEqual(updated_hashes.get("src-same"), same_hash)
        self.assertIn("src-changed", updated_hashes)


if __name__ == "__main__":
    unittest.main()
