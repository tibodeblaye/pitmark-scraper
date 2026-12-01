from __future__ import annotations

import logging
import time
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "PitmarkScraper/1.0 (+https://github.com/tibodeblaye/pitmark-scraper)"
)


class PoliteFetcher:
    """Client HTTP respectueux : User-Agent propre, délai de politesse, timeout et retries."""

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 20.0,
        delay_seconds: float = 2.0,
        max_retries: int = 2,
    ) -> None:
        self.delay_seconds = max(0.0, delay_seconds)
        self.max_retries = max(0, max_retries)
        self._last_request_at: Optional[float] = None
        self._client = httpx.Client(
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.5",
            },
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
        )

    def __enter__(self) -> "PoliteFetcher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _respect_polite_delay(self) -> None:
        if self._last_request_at is None or self.delay_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.delay_seconds - elapsed
        if remaining > 0:
            logger.debug("Délai de politesse : pause de %.2fs", remaining)
            time.sleep(remaining)

    def fetch(self, url: str) -> tuple[str, str]:
        """Télécharge une page HTML et retourne (contenu_html, url_finale)."""
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            self._respect_polite_delay()
            self._last_request_at = time.monotonic()

            try:
                response = self._client.get(url)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries:
                    backoff = 2.0 * (attempt + 1)
                    logger.warning(
                        "HTTP %s sur %s — nouvelle tentative dans %.0fs (%d/%d)",
                        response.status_code,
                        url,
                        backoff,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(backoff)
                    continue

                response.raise_for_status()
                return response.text, str(response.url)

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    backoff = 2.0 * (attempt + 1)
                    logger.warning(
                        "Erreur réseau (%s) sur %s — nouvelle tentative dans %.0fs (%d/%d)",
                        type(exc).__name__,
                        url,
                        backoff,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(backoff)
                    continue
                raise

        if last_error:
            raise last_error
        raise RuntimeError(f"Échec inattendu lors du téléchargement de {url}")
