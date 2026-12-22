# Prévision du prix du Bitcoin (CRISP-DM)

Classification du signal de marché, achat ou vente, à partir des données Bitstamp à la minute (31/12/2011 au 12/12/2012).

| Phase CRISP-DM | Fichier | Section du rapport |
|---|---|---|
| 1. Compréhension métier | `docs/01_comprehension_metier.md` | 1 |
| 2. Compréhension des données | `notebooks/02_comprehension_donnees.ipynb` | 2 et 3 |
| 3. Préparation des données | `notebooks/03_preparation_donnees.ipynb` | 4 |
| 4. Modélisation | `notebooks/04_modelisation.ipynb` | 5.1 et 5.2 |
| 5. Évaluation | `notebooks/05_evaluation.ipynb` | 5.3 et 5.4 |
| 6. Déploiement | `api/`, `app.py`, `docker-compose.yml` | section ajoutée |

## Lancer le projet

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                # exécuter les notebooks dans l'ordre 02 -> 05
python src/predire.py           # signal dans le terminal
streamlit run app.py            # application web
```

## Déploiement avec Docker

```bash
docker compose up --build
```

- Interface : http://localhost:8501
- API et page de test : http://localhost:8000/docs

```
Navigateur -> interface (Streamlit, 8501) -> API (FastAPI, 8000) -> modèle
```

Tests : `pytest`. GitHub Actions les lance à chaque push et vérifie que les conteneurs démarrent.

Projet pédagogique : ce n'est pas un conseil d'investissement.
