"""Phase 6 : interface web.  Lancer avec : streamlit run app.py

Si la variable d'environnement API_URL est définie, l'interface interroge l'API FastAPI.
Sinon, elle calcule tout elle-même (utile sur Streamlit Community Cloud).
"""
import io
import os
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path.append(str(RACINE / "src"))
import service  # noqa: E402
from preparation import COURT, LONG  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")
BLEU, ORANGE, GRIS, ENCRE = "#257de0", "#f47230", "#9a9a94", "#191919"
NOMS = {"EMA": "Écart à la moyenne", "RSI": "RSI", "K": "Stochastique K", "D": "Stochastique D", "ROC": "Variation"}

st.set_page_config(page_title="Signal Bitcoin", page_icon="₿", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.6rem; max-width: 1280px;}
.carte {border-radius: 14px; padding: 22px 24px; color: #191919; border: 1px solid;}
.carte.achat {background: #eaf3fd; border-color: #b6d5f8;}
.carte.vente {background: #fef0e8; border-color: #fbcdb2;}
.carte .petit {font-size: .86rem; color: #555;}
.carte .signal {font-size: 2.7rem; font-weight: 700; line-height: 1.2; margin: 2px 0 14px;}
.carte .prix {font-size: 1.5rem; font-weight: 600; margin-bottom: 14px; font-variant-numeric: tabular-nums;}
.jauge {height: 10px; border-radius: 5px; background: #f47230; overflow: hidden; margin: 6px 0;}
.jauge div {height: 100%; background: #257de0; border-right: 2px solid #fff; transition: width .4s;}
.bornes {display: flex; justify-content: space-between; font-size: .86rem; font-variant-numeric: tabular-nums;}
</style>""", unsafe_allow_html=True)


# ---------- Données : par l'API ou en local ----------
def appeler(methode, chemin, **options):
    rep = requests.request(methode, API_URL + chemin, timeout=120, **options)
    if rep.status_code in (413, 422):
        raise ValueError(rep.json()["detail"])
    rep.raise_for_status()
    return rep.json()


def en_tableau(j):
    r = pd.DataFrame(j["data"], columns=j["columns"])
    r["heure"] = pd.to_datetime(r["heure"]).dt.tz_localize(None)
    return r.set_index("heure")


@st.cache_data(show_spinner="Analyse des données…", max_entries=4)
def analyser(contenu=None):
    if API_URL:
        if contenu is None:
            return en_tableau(appeler("GET", "/analyse"))
        return en_tableau(appeler("POST", "/analyse", files={"fichier": ("import.csv", contenu)}))
    if contenu is None:
        return service.analyser_projet()
    return service.analyser(*service.lire_csv(io.BytesIO(contenu)))


@st.cache_data(show_spinner="Évaluation du modèle…")
def evaluer():
    return appeler("GET", "/evaluation") if API_URL else service.evaluer()


def nombre(v, d=2):
    return f"{v:,.{d}f}".replace(",", " ").replace(".", ",")


def pct(v, d=1):
    return nombre(100 * v, d) + " %"


def nom_variable(c):
    if c == "Volatilite30":
        return "Volatilité 30 h"
    if c == "Volume_log":
        return "Volume"
    base = c.replace("_ecart", "")
    lettres = base.rstrip("0123456789")
    return f"{NOMS[lettres]} {base[len(lettres):]} h"


def habiller(fig, hauteur, legende=True):
    fig.update_layout(
        height=hauteur, margin=dict(l=8, r=8, t=36 if legende else 12, b=8), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color=ENCRE, size=13), showlegend=legende, separators=", ",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor="#eeeeec", zeroline=False)
    fig.update_yaxes(gridcolor="#eeeeec", zeroline=False)
    return fig


def graphique_prix(h, signaux, hauteur=430):
    if (signaux.reindex(h.index) != 0).sum() > 80:  # trop de repères : le graphique deviendrait illisible
        signaux = signaux.iloc[:0]
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h["prix"], name="Prix", line=dict(color=GRIS, width=1.3))
    fig.add_scatter(x=h.index, y=h["court"], name=f"Moyenne {COURT} h", line=dict(color=BLEU, width=2))
    fig.add_scatter(x=h.index, y=h["long"], name=f"Moyenne {LONG} h", line=dict(color=ORANGE, width=2))
    for sens, nom, symbole, couleur in [(1, "Passage à l'achat", "triangle-up", BLEU),
                                        (-1, "Passage à la vente", "triangle-down", ORANGE)]:
        t = signaux.index[(signaux == sens) & signaux.index.isin(h.index)]
        fig.add_scatter(x=t, y=h.loc[t, "prix"], name=nom, mode="markers",
                        marker=dict(symbol=symbole, size=12, color=couleur, line=dict(color="white", width=1.5)))
    fig.update_traces(hovertemplate="%{y:.2f}")
    fig.update_layout(hovermode="x unified", uirevision="prix")
    fig.update_xaxes(hoverformat="%d/%m/%Y %H:%M", tickformat="%d/%m/%y")
    return habiller(fig, hauteur)


# ---------- Barre latérale ----------
if st.session_state.pop("arreter", False):
    st.session_state["lecture"] = False

with st.sidebar:
    st.header("Réglages")
    fichier = st.file_uploader("Votre fichier CSV (format Bitstamp)", type="csv",
                               help="Colonnes attendues : " + ", ".join(service.COLONNES))
    st.caption("Sans fichier, l'application utilise les données du projet.")
    st.divider()
    lecture = st.toggle("Rejouer le marché", key="lecture",
                        help="Avance automatiquement dans le temps, comme si les données arrivaient en direct.")
    pas = st.select_slider("Heures par seconde", [1, 3, 6, 12, 24], value=6)
    st.divider()
    st.caption("Source des calculs : " + ("API FastAPI" if API_URL else "locale"))

try:
    r = analyser(fichier.getvalue() if fichier is not None else None)
except ValueError as e:
    st.error(str(e))
    st.stop()
except requests.RequestException:
    st.error(f"L'API ne répond pas à l'adresse {API_URL}. Vérifiez qu'elle est démarrée, puis rechargez la page.")
    st.stop()
changements = r["signal"].diff().fillna(0).astype(int)

origine = fichier.file_id if fichier is not None else "projet"
if st.session_state.get("origine") != origine:
    st.session_state["origine"] = origine
    st.session_state["instant"] = r.index[-1].to_pydatetime()

# ---------- Page ----------
st.title("Signal Bitcoin : achat ou vente")
st.caption(f"{'Fichier importé' if fichier is not None else 'Données Bitstamp du projet'} · "
           f"{nombre(len(r), 0)} heures analysées, du {r.index[0]:%d/%m/%Y} au {r.index[-1]:%d/%m/%Y}")
onglet_signal, onglet_perf, onglet_histo, onglet_info = st.tabs(
    ["Signal", "Performances", "Historique", "Méthode et limites"])


@st.fragment(run_every=1 if lecture else None)
def vue_signal():
    fin = r.index[-1].to_pydatetime()
    if st.session_state.get("lecture"):
        st.session_state["instant"] = min(st.session_state["instant"] + timedelta(hours=pas), fin)
    a, b = st.columns([3, 1.3], vertical_alignment="bottom")
    a.slider("Heure analysée", r.index[0].to_pydatetime(), fin, key="instant",
             step=timedelta(hours=1), format="DD/MM/YYYY HH:mm")
    jours = b.segmented_control("Période affichée", [7, 14, 30, 90], default=14, format_func=lambda j: f"{j} j") or 14

    t = r.index[r.index.get_indexer([pd.Timestamp(st.session_state["instant"])], method="nearest")[0]]
    p, achat = r.at[t, "probabilite_achat"], r.at[t, "signal"] == 1
    prix = r.at[t, "prix"]
    dernier = changements.loc[:t]
    dernier = dernier[dernier != 0]
    depuis = f"{dernier.index[-1]:%d/%m/%Y à %H\u00a0h}" if len(dernier) else "le début des données"

    gauche, droite = st.columns([1, 2.6], gap="large")
    with gauche:
        st.markdown(f"""
<div class="carte {'achat' if achat else 'vente'}">
<div class="petit">Signal du {t:%d/%m/%Y à %H h}</div>
<div class="signal">{'▲ ACHAT' if achat else '▼ VENTE'}</div>
<div class="petit">Prix</div><div class="prix">{nombre(prix)}</div>
<div class="petit">Probabilité selon le modèle</div>
<div class="jauge"><div style="width:{100 * p:.1f}%"></div></div>
<div class="bornes"><span>Achat {pct(p)}</span><span>Vente {pct(1 - p)}</span></div>
</div>""", unsafe_allow_html=True)
        st.caption(f"Signal inchangé depuis : {depuis}")
        avant = r["prix"].asof(t - pd.Timedelta("24h"))
        c1, c2 = st.columns(2)
        c1.metric("Variation 24 h", "n. d." if pd.isna(avant) else ("+" if prix > avant else "") + pct(prix / avant - 1), help="Évolution du prix sur les 24 dernières heures.")
        c2.metric("RSI 30 h", nombre(r.at[t, "RSI30"], 0), help="Au-dessus de 50, les hausses dominent.")
        if fichier is None:
            debut_test = r.index[int(len(r) * 0.8)]
            st.caption("Cette heure fait partie de la période de test." if t >= debut_test else
                       "Cette heure fait partie de la période d'entraînement : le modèle l'a déjà vue.")
    with droite:
        fenetre = r.loc[t - pd.Timedelta(days=jours):t]
        st.plotly_chart(graphique_prix(fenetre, changements), key="g_signal", config={"displaylogo": False})

    effets = r.loc[t].filter(like="effet_").astype(float)
    if len(effets):
        st.subheader("Pourquoi ce signal ?")
        effets = effets.rename(lambda c: c.removeprefix("effet_"))
        effets = effets.loc[effets.abs().nlargest(8).index[::-1]]
        fig = go.Figure(go.Bar(
            x=effets, y=[nom_variable(c) for c in effets.index], orientation="h", width=0.6,
            marker_color=[BLEU if v > 0 else ORANGE for v in effets],
            hovertemplate="%{y} : %{x:+.2f}<extra></extra>"))
        fig.update_xaxes(title="← pousse vers la vente      pousse vers l'achat →", zeroline=True, zerolinecolor=GRIS)
        st.plotly_chart(habiller(fig, 330, legende=False), key="g_effets", config={"displayModeBar": False})
        st.caption("Les 8 variables qui pèsent le plus à cette heure. Certaines se ressemblent et se compensent : "
                   "regardez l'ensemble plutôt qu'une barre isolée.")

    if st.session_state.get("lecture") and st.session_state["instant"] >= fin:
        st.session_state["arreter"] = True
        st.rerun()


with onglet_signal:
    vue_signal()

with onglet_perf:
    e = evaluer()
    tableau, matrice, a24 = pd.DataFrame(e["scores"]).T, e["matrice_confusion"], e["prevision_24h"]
    debut = pd.Timestamp(e["debut_test"])
    st.markdown(f"Résultats sur la période de test du projet, à partir du **{debut:%d/%m/%Y}**. "
                "Le modèle n'a pas appris sur ces heures.")
    c = st.columns(4)
    m = tableau.loc["Notre modèle"]
    c[0].metric("Exactitude", pct(m["Exactitude"]))
    c[1].metric("Exactitude équilibrée", pct(m["Exactitude équilibrée"]))
    c[2].metric("F1", nombre(m["F1"], 3))
    c[3].metric("Prévision à 24 h (hasard : 50 %)", pct(a24), help="Exactitude équilibrée quand on demande si le prix montera "
                                                "dans 24 h. Le hasard donne 50 %.")
    st.subheader("Comparaison avec deux règles simples")
    st.dataframe(tableau.style.format(lambda v: pct(v)))
    st.info("Répéter le signal de l'heure précédente fait mieux que le modèle, car le signal change rarement. "
            "Pour prévoir une hausse à 24 h, le modèle est proche du hasard.")
    g, d = st.columns(2, gap="large")
    with g:
        st.subheader("Matrice de confusion")
        fig = go.Figure(go.Heatmap(z=matrice, x=["Vente prédite", "Achat prédit"], y=["Vente réelle", "Achat réel"],
                                   colorscale=[[0, "#eaf3fd"], [1, "#6aabf1"]], showscale=False, text=matrice,
                                   texttemplate="%{text}", textfont=dict(size=20, color=ENCRE), xgap=3, ygap=3,
                                   hovertemplate="%{y}, %{x} : %{z} heures<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(habiller(fig, 340, legende=False), config={"displayModeBar": False})
    with d:
        st.subheader("Courbe ROC")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Hasard", line=dict(color=GRIS, dash="dash", width=1.3))
        fig.add_scatter(x=e["roc"]["faux_achats"], y=e["roc"]["vrais_achats"], name="Notre modèle", line=dict(color=BLEU, width=2.5))
        fig.update_xaxes(title="Taux de faux achats")
        fig.update_yaxes(title="Taux de vrais achats")
        st.plotly_chart(habiller(fig, 340), config={"displayModeBar": False})

with onglet_histo:
    bornes = (r.index[0].date(), r.index[-1].date())
    periode = st.date_input("Période", bornes, *bornes, format="DD/MM/YYYY", key=f"periode_{origine}")
    if len(periode) == 2:
        debut_p, fin_p = pd.Timestamp(periode[0]), pd.Timestamp(periode[1]) + pd.Timedelta("23h")
        choix = r.loc[debut_p:fin_p, "signal"]
        c = st.columns(3)
        c[0].metric("Heures en achat", pct((choix == 1).mean()))
        c[1].metric("Changements de signal", int((changements.loc[debut_p:fin_p] != 0).sum()))
        serie = r.loc[choix.index, "prix"]
        c[2].metric("Évolution du prix", pct(serie.iloc[-1] / serie.iloc[0] - 1))
        st.plotly_chart(graphique_prix(r.loc[choix.index], changements, 460), key="g_histo",
                        config={"displaylogo": False})
        export = pd.DataFrame({"Prix": serie, "Signal": choix.map({1: "ACHAT", 0: "VENTE"}),
                               "Probabilité d'achat": r.loc[choix.index, "probabilite_achat"].round(4)})
        export.index.name = "Heure"
        st.dataframe(export.iloc[::-1], height=300)
        st.download_button("Télécharger les signaux (CSV)", export.to_csv(sep=";", decimal=",").encode("utf-8-sig"),
                           "signaux_bitcoin.csv", "text/csv")
        if (changements.loc[debut_p:fin_p] != 0).sum() > 80:
            st.caption("Choisissez une période plus courte pour voir les changements de signal sur le graphique.")
    else:
        st.info("Choisissez aussi la date de fin.")

with onglet_info:
    st.markdown(f"""
### Comment le signal est obtenu
1. Les données à la minute sont regroupées par heure. Une heure sans transaction garde le dernier prix connu.
2. Seize indicateurs décrivent le mouvement du prix : moyennes, RSI, stochastiques, variation, volatilité et volume.
3. Le modèle a appris à reconnaître un **achat** (moyenne {COURT} h au-dessus de la moyenne {LONG} h) ou une **vente**.

### Ce qu'il faut savoir
- Le signal décrit la **tendance actuelle**. Il ne prévoit pas de façon fiable le prix futur.
- Le modèle a appris sur des données de 2012. Sur une autre période, ses résultats ne sont pas garantis.
- Les frais de transaction ne sont pas pris en compte.
- « Rejouer le marché » parcourt des données passées. L'application n'est pas connectée à une bourse.

*Projet pédagogique. Ceci n'est pas un conseil d'investissement.*
""")
