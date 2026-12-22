"""Fonctions de préparation partagées par les notebooks et le script de prédiction."""
import numpy as np
import pandas as pd

COURT, LONG = 10, 60  # fenêtres des moyennes mobiles, en heures


def charger_brut(chemin):
    df = pd.read_csv(chemin)
    df["Date"] = pd.to_datetime(df["Timestamp"], unit="s")
    return df.set_index("Date").drop(columns="Timestamp")


def nettoyer(df):
    """Passe des minutes aux heures et comble les heures sans transaction."""
    h = df.resample("1h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
        "Volume_(BTC)": "sum", "Volume_(Currency)": "sum",
    })
    h["Close"] = h["Close"].ffill()  # dernier prix connu, jamais un prix futur
    for c in ["Open", "High", "Low"]:
        h[c] = h[c].fillna(h["Close"])
    return h.dropna()


def rsi(prix, n):
    delta = prix.diff()
    hausse = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    baisse = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 * hausse / (hausse + baisse).replace(0, np.nan)).fillna(50)


def stochastique(h, n):
    bas, haut = h["Low"].rolling(n).min(), h["High"].rolling(n).max()
    k = 100 * (h["Close"] - bas) / (haut - bas).replace(0, np.nan)
    return k.where(bas.isna() | (haut > bas), 50)


def creer_variables(h):
    """Indicateurs calculés uniquement avec le passé et l'heure courante."""
    x = pd.DataFrame(index=h.index)
    prix = h["Close"]
    for n in (10, 30, 200):
        x[f"EMA{n}_ecart"] = prix.ewm(span=n, adjust=False).mean() / prix - 1
        x[f"RSI{n}"] = rsi(prix, n)
        k = stochastique(h, n)
        x[f"K{n}"], x[f"D{n}"] = k, k.rolling(3).mean()
    for n in (10, 30):
        x[f"ROC{n}"] = prix.pct_change(n)
    x["Volatilite30"] = prix.pct_change().rolling(30).std()
    x["Volume_log"] = np.log1p(h["Volume_(BTC)"])
    return x


def creer_signal(h):
    """1 = achat si la moyenne courte dépasse la moyenne longue, sinon 0 = vente."""
    court = h["Close"].rolling(COURT).mean()
    long_ = h["Close"].rolling(LONG).mean()
    return (court > long_).astype(int).where(long_.notna()).rename("signal")


def construire_dataset(h):
    return creer_variables(h).join(creer_signal(h)).iloc[200:].dropna().astype({"signal": int})
