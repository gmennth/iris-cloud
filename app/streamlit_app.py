import sys
from pathlib import Path

# Ajouter le dossier src au chemin Python
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import altair as alt
import pandas as pd
import streamlit as st

from iris_cloud.data import FEATURES, load_data
from iris_cloud.predict import load_model, predict


# Configuration de la page
st.set_page_config(
    page_title="Iris Studio",
    page_icon="🌸",
    layout="wide"
)


# Style graphique
st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(135deg, #8b5cf6, #ec4899 60%, #f59e0b);
        padding: 2rem 2.2rem;
        border-radius: 22px;
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.4rem;
        color: white;
    }

    .hero p {
        margin: .3rem 0 0;
        color: white;
        opacity: .9;
        font-size: 1.05rem;
    }

    .result {
        background: #1a1433;
        border: 1px solid #3b2d6b;
        border-radius: 22px;
        padding: 1.6rem;
        text-align: center;
    }

    .result .emoji {
        font-size: 3.4rem;
    }

    .result .name {
        font-size: 2rem;
        font-weight: 800;
        color: #c4b5fd;
    }

    .result .conf {
        color: #a5b4fc;
        font-size: 1.1rem;
    }
    </style>

    <div class="hero">
        <h1>🌸 Iris Studio</h1>
        <p>
            Règle les mesures de ta fleur :
            le modèle devine son espèce en temps réel.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# Symboles associés aux espèces
EMOJI = {
    "setosa": "🌼",
    "versicolor": "🌺",
    "virginica": "🌷"
}


# Charger le modèle une seule fois
@st.cache_resource
def get_model():
    return load_model()


# Charger les données une seule fois
@st.cache_data
def get_data():
    X, y = load_data()
    return X.assign(espece=y)


model = get_model()
df = get_data()


# Barre latérale : saisie des mesures
with st.sidebar:

    st.header("🌱 Mesures de la fleur")

    values = []

    for f in FEATURES:

        lo = float(df[f].min())
        hi = float(df[f].max())
        mean = float(df[f].mean())

        value = st.slider(
            f,
            min_value=round(lo - 0.5, 1),
            max_value=round(hi + 1.0, 1),
            value=round(mean, 1),
            step=0.1
        )

        values.append(value)

    st.divider()

    st.caption(
        "Astuce : une longueur de pétale inférieure à 2 cm "
        "indique souvent une Iris setosa."
    )


# Effectuer la prédiction
species, probas = predict(model, *values)


# Organiser l'interface en deux colonnes
col1, col2 = st.columns([1, 1.4], gap="large")


# Première colonne : résultat de la prédiction
with col1:

    st.markdown(
        f"""
        <div class="result">
            <div class="emoji">{EMOJI[species]}</div>
            <div class="name">Iris {species}</div>
            <div class="conf">
                Confiance : {probas[species] * 100:.1f} %
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    # Tableau des probabilités
    proba_df = pd.DataFrame({
        "espece": list(probas),
        "probabilite": list(probas.values())
    })

    # Graphique des probabilités
    chart = alt.Chart(proba_df).mark_bar(
        cornerRadiusEnd=8
    ).encode(
        x=alt.X(
            "probabilite:Q",
            scale=alt.Scale(domain=[0, 1])
        ),
        y=alt.Y("espece:N", sort="-x"),
        color=alt.Color("espece:N", legend=None)
    ).properties(height=150)

    st.altair_chart(
        chart,
        use_container_width=True
    )


# Deuxième colonne : visualisation des fleurs
with col2:

    st.subheader("🌸 Ta fleur parmi les 150 du dataset")

    # Représentation des fleurs existantes
    pts = alt.Chart(df).mark_circle(
        size=70,
        opacity=0.65
    ).encode(
        x=alt.X(
            FEATURES[2],
            scale=alt.Scale(zero=False)
        ),
        y=alt.Y(
            FEATURES[3],
            scale=alt.Scale(zero=False)
        ),
        color="espece:N",
        tooltip=["espece"] + FEATURES
    )

    # Représentation de la fleur saisie
    you = alt.Chart(
        pd.DataFrame({
            FEATURES[2]: [values[2]],
            FEATURES[3]: [values[3]]
        })
    ).mark_point(
        shape="diamond",
        size=450,
        filled=True,
        color="white",
        stroke="#ec4899",
        strokeWidth=3
    ).encode(
        x=FEATURES[2],
        y=FEATURES[3]
    )

    # Afficher les deux graphiques ensemble
    st.altair_chart(
        (pts + you).properties(height=380),
        use_container_width=True
    )


# Afficher le jeu de données complet
with st.expander("📊 Voir le dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )