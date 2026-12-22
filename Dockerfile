FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# Dépendances d'abord : cette étape reste en cache si seul le code change
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY . .
RUN useradd --create-home utilisateur
USER utilisateur

# Commande par défaut : l'API. L'interface a sa propre commande dans docker-compose.yml
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
