# pitmark-scraper

Backend Python modulaire destiné à alimenter l'application Android **Pitmark** avec une liste propre, dédoublonnée et triée chronologiquement des prochains concerts (`concerts.json`).

## Stratégie d'extraction hybride

1. **Priorité JSON-LD** : recherche et parse les balises `<script type="application/ld+json">` (`schema.org/MusicEvent` ou `Event`).
2. **Fallback Gemini Flash par lots (`gemini-3.5-flash-lite` avec bascule automatique)** : si aucun JSON-LD exploitable n'est présent, nettoie le HTML (suppression des scripts, menus et footers), regroupe jusqu'à 5 sources par appel API et demande à Gemini une extraction en JSON structuré. En cas d'échec temporaire sur une source, le cache précédent dans `concerts.json` est conservé.

## Installation locale

```powershell
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Configurer la clé API Gemini
copy .env.example .env
# Puis renseigner GEMINI_API_KEY dans .env
```

## Exécution

```powershell
python main.py
```

Options utiles :
- `--sources chemin.json` : fichier de sources personnalisé (défaut : `sources.json`)
- `--output sortie.json` : chemin du fichier exporté (défaut : `concerts.json`)
- `--delay 2.0` : délai de politesse en secondes entre deux requêtes
- `--include-past` : inclure également les dates passées
- `-v` / `--verbose` : afficher les logs détaillés

## Ajouter ou retirer une salle

Édite simplement `sources.json` :

```json
{
  "source": "mon-lieu",
  "venue": "Nom de la salle",
  "city": "Bordeaux",
  "url": "https://exemple.fr/agenda",
  "type": "venue",
  "enabled": true
}
```

Le champ `type` accepte : `"venue"` (salle fixe, par défaut), `"promoter"` (organisateur multi-salles) ou `"festival"`.

## Automatisation GitHub Actions

Le workflow `.github/workflows/scrape.yml` exécute `python main.py` chaque nuit à 03h00 UTC et met à jour `concerts.json` s'il a changé.
Pense à ajouter le secret **`GEMINI_API_KEY`** dans *Settings → Secrets and variables → Actions* de ton dépôt GitHub.
