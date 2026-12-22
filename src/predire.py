"""Phase 6 : donne le signal de la dernière heure d'un fichier Bitstamp.

Usage : python src/predire.py data/raw/BitstampData_sample1.csv
"""
import sys
from pathlib import Path

import joblib

from preparation import charger_brut, creer_variables, nettoyer

racine = Path(__file__).resolve().parents[1]
fichier = sys.argv[1] if len(sys.argv) > 1 else racine / "data/raw/BitstampData_sample1.csv"

h = nettoyer(charger_brut(fichier))
if len(h) < 201:
    sys.exit("Il faut au moins 201 heures d'historique.")
x = creer_variables(h).iloc[[-1]]
modele = joblib.load(racine / "models/meilleur_modele.joblib")
p = modele.predict_proba(x)[0, 1]
print(f"Heure  : {x.index[0]}")
print(f"Prix   : {h['Close'].iloc[-1]:.2f}")
print(f"Signal : {'ACHAT' if modele.predict(x)[0] == 1 else 'VENTE'} (probabilité d'achat : {p:.1%})")
