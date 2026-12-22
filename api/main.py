"""API du signal Bitcoin.  Lancer avec : uvicorn api.main:app --reload   puis ouvrir /docs"""
import io
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
import service  # noqa: E402

TAILLE_MAX = 100 * 1024 * 1024


@asynccontextmanager
async def demarrage(_):
    service.analyser_projet()  # données et modèle chargés avant la première requête
    yield


app = FastAPI(title="Signal Bitcoin", version="1.0.0", lifespan=demarrage,
              description="Donne le signal d'achat ou de vente d'une heure donnée. "
                          "Projet pédagogique : ce n'est pas un conseil d'investissement.")


class Signal(BaseModel):
    heure: datetime
    prix: float
    signal: Literal["ACHAT", "VENTE"]
    probabilite_achat: float = Field(ge=0, le=1)


def vers_signal(t, ligne):
    return Signal(heure=t, prix=ligne["prix"], signal="ACHAT" if ligne["signal"] == 1 else "VENTE",
                  probabilite_achat=ligne["probabilite_achat"])


def lire_import(fichier: UploadFile):
    contenu = fichier.file.read(TAILLE_MAX + 1)
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, "Fichier trop volumineux (100 Mo au maximum).")
    try:
        return service.analyser(*service.lire_csv(io.BytesIO(contenu)))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def en_json(r):
    return Response(r.rename_axis("heure").reset_index().to_json(orient="split", index=False, date_format="iso"),
                    media_type="application/json")


@app.get("/sante", tags=["Service"], summary="Vérifier que l'API fonctionne")
def sante():
    return {"statut": "ok"}


@app.get("/signal", tags=["Signal"], summary="Signal à une date donnée (données du projet)")
def signal(date: datetime | None = Query(None, description="Exemple : 2012-08-30T09:00. Vide = dernière heure.")) -> Signal:
    r = service.analyser_projet()
    t = r.index[-1] if date is None else pd.Timestamp(date.replace(tzinfo=None)).floor("h")
    if t not in r.index:
        raise HTTPException(404, f"Date hors des données : du {r.index[0]} au {r.index[-1]}.")
    return vers_signal(t, r.loc[t])


@app.post("/signal", tags=["Signal"], summary="Signal de la dernière heure d'un fichier CSV")
def signal_fichier(fichier: UploadFile) -> Signal:
    r = lire_import(fichier)
    return vers_signal(r.index[-1], r.iloc[-1])


@app.get("/analyse", tags=["Interface"], summary="Toutes les heures du projet, avec l'explication du signal")
def analyse():
    return en_json(service.analyser_projet())


@app.post("/analyse", tags=["Interface"], summary="Toutes les heures d'un fichier CSV")
def analyse_fichier(fichier: UploadFile):
    return en_json(lire_import(fichier))


@app.get("/evaluation", tags=["Modèle"], summary="Performances sur la période de test")
def evaluation():
    return service.evaluer()
