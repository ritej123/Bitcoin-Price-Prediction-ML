"""Logique métier commune à l'API et à l'interface : signal, explication, évaluation."""
import logging
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preparation import COURT, LONG, charger_brut, construire_dataset, nettoyer

RACINE = Path(__file__).resolve().parents[1]
DONNEES = RACINE / "data/raw/BitstampData_sample1.csv"
MODELE = RACINE / "models/meilleur_modele.joblib"
COLONNES = ["Timestamp", "Open", "High", "Low", "Close", "Volume_(BTC)", "Volume_(Currency)"]


@lru_cache
def donnees_projet():
    h = nettoyer(charger_brut(DONNEES))
    return h, construire_dataset(h)


@lru_cache
def charger_modele():
    _, d = donnees_projet()
    X, y = d.drop(columns="signal"), d["signal"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            m = joblib.load(MODELE)
        m.predict_proba(X.iloc[:2])
        return m
    except Exception as e:  # modèle absent ou enregistré avec une autre version de scikit-learn
        logging.warning("Modèle enregistré inutilisable, réentraînement avec les mêmes réglages : %s", type(e).__name__)
        n = int(len(d) * 0.8)
        return make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=2000)).fit(X[:n], y[:n])


def lire_csv(fichier):
    """Lit et contrôle un fichier importé. Lève ValueError avec un message clair."""
    try:
        entete = pd.read_csv(fichier, nrows=1).columns
        fichier.seek(0)
        manquantes = [c for c in COLONNES if c not in entete]
        if manquantes:
            raise ValueError("Colonnes absentes du fichier : " + ", ".join(manquantes))
        h = nettoyer(charger_brut(fichier))
        d = construire_dataset(h)
    except ValueError as e:
        if str(e).startswith("Colonnes absentes"):
            raise
        raise ValueError(f"Ce fichier n'a pas pu être lu. Détail : {e}") from e
    except (TypeError, KeyError, OverflowError) as e:
        raise ValueError(f"Ce fichier n'a pas pu être lu. Détail : {e}") from e
    if len(d) < 48:
        raise ValueError("Il n'y a pas assez d'historique : il faut au moins 250 heures de données.")
    return h, d


def analyser(h, d):
    """Une ligne par heure : prix, moyennes, probabilité d'achat, signal, effet de chaque variable."""
    modele, X = charger_modele(), d.drop(columns="signal")
    r = pd.DataFrame({
        "prix": h["Close"], "court": h["Close"].rolling(COURT).mean(), "long": h["Close"].rolling(LONG).mean(),
    }).loc[X.index]
    r["probabilite_achat"] = modele.predict_proba(X)[:, 1]
    r["signal"] = modele.predict(X)
    r["RSI30"] = X["RSI30"]
    if hasattr(modele, "steps") and isinstance(modele[-1], LogisticRegression):
        effets = modele[:-1].transform(X) * modele[-1].coef_[0]
        r = r.join(pd.DataFrame(effets, index=X.index, columns=["effet_" + c for c in X.columns]))
    return r.round(5)


@lru_cache
def analyser_projet():
    return analyser(*donnees_projet())


@lru_cache
def evaluer():
    h, d = donnees_projet()
    X, y = d.drop(columns="signal"), d["signal"]
    n = int(len(d) * 0.8)
    modele, vrai = charger_modele(), y[n:]
    proba, pred = modele.predict_proba(X[n:])[:, 1], modele.predict(X[n:])

    def scores(p):
        return {"Exactitude": float(accuracy_score(vrai, p)),
                "Exactitude équilibrée": float(balanced_accuracy_score(vrai, p)), "F1": float(f1_score(vrai, p))}

    futur = h["Close"].shift(-24)
    cible = (futur > h["Close"]).astype(int).where(futur.notna()).reindex(X.index)
    test = cible[n:].dropna().astype(int)
    m24 = clone(modele).fit(X[:n - 24], cible[:n - 24].astype(int))
    faux, vrais, _ = roc_curve(vrai, proba)
    return {
        "debut_test": X.index[n].isoformat(),
        "scores": {"Notre modèle": scores(pred), "Toujours « achat »": scores(np.ones(len(vrai), int)),
                   "Répéter l'heure précédente": scores(y.shift(1)[n:].astype(int))},
        "matrice_confusion": confusion_matrix(vrai, pred).tolist(),
        "roc": {"faux_achats": faux.tolist(), "vrais_achats": vrais.tolist()},
        "prevision_24h": float(balanced_accuracy_score(test, m24.predict(X.loc[test.index]))),
    }
