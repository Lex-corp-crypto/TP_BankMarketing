import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)


# ============================================================
# CONFIGURATION GLOBALE
# ============================================================

st.set_page_config(
    page_title="Bank Marketing - Machine Learning",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path("data/bank-full.csv")

# Variables retenues pour le TP (7 explicatives + cible)
FEATURES = ["age", "job", "marital", "education",
            "balance", "housing", "loan"]
TARGET = "y"

# Colonnes numériques et catégorielles
NUM_COLS = ["age", "balance"]
CAT_COLS = ["job", "marital", "education", "housing", "loan"]


# ============================================================
# CHARGEMENT DES DONNÉES (avec cache)
# ============================================================

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Charge le fichier bank-full.csv (séparateur ';')."""
    df = pd.read_csv(path, sep=";")
    return df


@st.cache_data
def get_prepared_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Prépare X/y et réalise le split train/test."""
    data = df[FEATURES + [TARGET]].copy()
    # Encodage binaire de la cible
    data[TARGET] = data[TARGET].map({"no": 0, "yes": 1})

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_pipeline(model) -> Pipeline:
    """Construit un pipeline prétraitement + modèle."""
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


# ============================================================
# INITIALISATION DU SESSION STATE
# ============================================================

def init_session_state():
    """Initialise les clés du session_state pour conserver les modèles."""
    if "models" not in st.session_state:
        st.session_state.models = {}          # {nom: pipeline entraîné}
    if "results" not in st.session_state:
        st.session_state.results = {}         # {nom: dict de métriques}
    if "data" not in st.session_state:
        st.session_state.data = None


# ============================================================
# PAGE : ACCUEIL
# ============================================================

def page_accueil():
    st.title("Bank Marketing")
    st.markdown("### Machine Learning Dashboard")
    st.write(
        "Bienvenue dans l'application d'analyse et de prédiction "
        "des souscriptions bancaires."
    )

    st.markdown("---")
    st.header("Bienvenue")

    if st.session_state.data is not None:
        df = st.session_state.data
        col1, col2, col3 = st.columns(3)
        col1.metric("Clients", f"{df.shape[0]:,}".replace(",", " "))
        col2.metric("Variables retenues", f"{len(FEATURES)}")
        col3.metric("Variables totales du fichier", f"{df.shape[1]}")
    else:
        st.info("📂 Chargez le jeu de données depuis la page **Données**.")

    st.markdown("---")
    st.markdown(
        """
        **Navigation** (menu latéral) :
        - **Données** : exploration et filtres
        - **Visualisation** : graphiques interactifs
        - **Apprentissage** : entraînement des modèles
        - **Évaluation** : métriques et comparaison
        - **Prédiction** : formulaire de prédiction
        """
    )


# ============================================================
# PAGE : DONNÉES
# ============================================================

def page_donnees():
    st.title("📊 Exploration des données")

    # --- 1. Chargement -------------------------------------------------
    st.header("1. Chargement du fichier")
    uploaded_file = st.file_uploader(
        "Charger bank-full.csv (ou utiliser le fichier du dossier data/)",
        type=["csv"]
    )

    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, sep=";")
        st.success("Fichier chargé via l'uploader.")
    elif DATA_PATH.exists():
        df = load_data(str(DATA_PATH))
        st.success(f"Fichier chargé depuis `{DATA_PATH}`.")
    else:
        st.error(
            "Aucun fichier trouvé. Téléchargez `bank-full.csv` depuis "
            "UCI et placez-le dans `data/`, ou utilisez l'uploader ci-dessus."
        )

    if df is None:
        return

    st.session_state.data = df

    # --- 2. Aperçu -----------------------------------------------------
    st.header("2. Dix premières observations")
    st.dataframe(df.head(10), use_container_width=True)

    # --- 3. Dimensions ------------------------------------------------
    st.header("3. Dimensions du jeu de données")
    col1, col2 = st.columns(2)
    col1.metric("Nombre de lignes", f"{df.shape[0]:,}".replace(",", " "))
    col2.metric("Nombre de colonnes", df.shape[1])

    # --- 4. Statistiques descriptives ---------------------------------
    st.header("4. Statistiques descriptives")
    st.dataframe(df.describe(include="all").transpose(),
                 use_container_width=True)

    # --- 5. Valeurs manquantes ----------------------------------------
    st.header("5. Valeurs manquantes")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.success("✅ Aucune valeur manquante détectée.")
    else:
        st.warning("Valeurs manquantes par colonne :")
        st.dataframe(missing.to_frame("manquants"))

    # --- 6. Filtre sur l'âge ------------------------------------------
    st.header("6. Filtre sur l'âge")
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.slider(
        "Sélectionnez une plage d'âge :",
        min_value=age_min, max_value=age_max,
        value=(age_min, age_max)
    )
    df_filtered = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])]
    st.write(f"**{len(df_filtered):,} clients** dans la plage "
             f"[{age_range[0]} ; {age_range[1]}].")
    st.dataframe(df_filtered.head(20), use_container_width=True)

    # --- Questions -----------------------------------------------------
    st.header("🔎 Réponses aux questions")
    st.markdown(f"- **Nombre de clients** : `{df.shape[0]:,}`".replace(",", " "))

    num_vars = df.select_dtypes(include=np.number).columns.tolist()
    cat_vars = df.select_dtypes(include="object").columns.tolist()
    st.markdown(f"- **Variables numériques** : `{', '.join(num_vars)}`")
    st.markdown(f"- **Variables catégorielles** : `{', '.join(cat_vars)}`")

    pct_yes = (df["y"].eq("yes").mean() * 100) if "y" in df.columns else float("nan")
    st.markdown(f"- **Pourcentage de souscription (`yes`)** : **{pct_yes:.2f} %**")


# ============================================================
# PAGE : VISUALISATION
# ============================================================

def page_visualisation():
    st.title("📈 Visualisation des données")

    if st.session_state.data is None:
        st.warning("Veuillez d'abord charger les données dans la page **Données**.")
        return

    df = st.session_state.data

    # 1. Distribution des souscriptions (donut)
    st.header("1. Distribution des souscriptions")
    counts = df["y"].value_counts().reset_index()
    counts.columns = ["Souscription", "Effectif"]
    counts["Souscription"] = counts["Souscription"].map({"no": "Non", "yes": "Oui"})
    fig1 = px.pie(
        counts, names="Souscription", values="Effectif",
        hole=0.45, color="Souscription",
        color_discrete_map={"Non": "#6c9ef8", "Oui": "#7ecb87"},
        title="Répartition Non / Oui"
    )
    fig1.update_traces(textinfo="percent+label")
    st.plotly_chart(fig1, use_container_width=True)

    # 2. Distribution de l'âge (histogramme par tranches)
    st.header("2. Distribution de l'âge des clients")
    bins = [17, 25, 35, 45, 55, 65, 120]
    labels = ["18–25", "26–35", "36–45", "46–55", "56–65", "66+"]
    df_age = df.copy()
    df_age["Tranche d'âge"] = pd.cut(df_age["age"], bins=bins,
                                     labels=labels, right=True)
    age_counts = (df_age["Tranche d'âge"].value_counts()
                  .reindex(labels).reset_index())
    age_counts.columns = ["Tranche d'âge", "Effectif"]
    fig2 = px.bar(age_counts, x="Tranche d'âge", y="Effectif",
                  title="Répartition par tranche d'âge",
                  color_discrete_sequence=["#6c9ef8"])
    st.plotly_chart(fig2, use_container_width=True)

    # 3. Taux de souscription par profession
    st.header("3. Taux de souscription par profession")
    df_job = df.copy()
    df_job["y_num"] = df_job["y"].map({"no": 0, "yes": 1})
    rate = (df_job.groupby("job")["y_num"].mean() * 100
            ).sort_values(ascending=False).reset_index()
    rate.columns = ["Profession", "Taux (%)"]
    # On garde les 5 professions ayant les plus forts taux (illustratif)
    rate_top = rate.head(10)
    fig3 = px.bar(rate_top, x="Profession", y="Taux (%)",
                  title="Taux de souscription par profession (top 10)",
                  color_discrete_sequence=["#6c9ef8"])
    fig3.update_yaxes(range=[0, rate["Taux (%)"].max() * 1.15])
    st.plotly_chart(fig3, use_container_width=True)

    # 4. Distribution du solde selon la souscription (boxplot)
    st.header("4. Distribution du solde bancaire selon la souscription")
    df_box = df.copy()
    df_box["Souscription"] = df_box["y"].map({"no": "Non", "yes": "Oui"})
    fig4 = px.box(df_box, x="Souscription", y="balance",
                  color="Souscription",
                  color_discrete_map={"Non": "#6c9ef8", "Oui": "#7ecb87"},
                  labels={"balance": "Solde (€)"},
                  title="Solde bancaire selon la souscription")
    st.plotly_chart(fig4, use_container_width=True)

    # --- Réponses aux questions ---------------------------------------
    st.header("🔎 Réponses aux questions")
    classe_maj = df["y"].value_counts().idxmax()
    st.markdown(f"- **Classe majoritaire** : `{classe_maj}` "
                f"({df['y'].value_counts(normalize=True).loc[classe_maj]*100:.1f} %).")
    top3 = rate.head(3)["Profession"].tolist()
    st.markdown(f"- **Professions avec les taux les plus élevés** : {', '.join(top3)}.")
    med_no = df_box.loc[df_box["Souscription"] == "Non", "balance"].median()
    med_yes = df_box.loc[df_box["Souscription"] == "Oui", "balance"].median()
    st.markdown(
        f"- **Solde médian** : Non = {med_no:.0f} €, Oui = {med_yes:.0f} € "
        f"→ les souscripteurs ont un solde médian **plus élevé**."
    )


# ============================================================
# PAGE : APPRENTISSAGE
# ============================================================

def page_apprentissage():
    st.title("🤖 Apprentissage des modèles")

    if st.session_state.data is None:
        st.warning("Veuillez d'abord charger les données dans la page **Données**.")
        return

    df = st.session_state.data

    # Split commun (identiques pour tous les modèles)
    X_train, X_test, y_train, y_test = get_prepared_data(df)

    st.info(
        f"**Données d'entraînement** : {len(X_train):,} | "
        f"**Données de test** : {len(X_test):,}".replace(",", " ")
    )

    st.header("Configuration de l'apprentissage")
    model_name = st.selectbox(
        "Algorithme",
        ["Logistic Regression", "Decision Tree", "Random Forest"]
    )

    # Hyperparamètre selon le modèle
    if model_name == "Logistic Regression":
        C = st.slider("Paramètre C (régularisation)", 0.01, 10.0, 1.0, 0.01)
        model = LogisticRegression(C=C, max_iter=1000)
    elif model_name == "Decision Tree":
        max_depth = st.slider("Profondeur maximale (max_depth)", 1, 30, 5)
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    else:  # Random Forest
        n_estimators = st.slider("Nombre d'arbres (n_estimators)", 10, 300, 100, 10)
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)

    if st.button("🚀 Lancer l'entraînement"):
        with st.spinner(f"Entraînement de {model_name}..."):
            pipeline = build_pipeline(model)
            pipeline.fit(X_train, y_train)

            # On conserve aussi les données de test pour l'évaluation
            st.session_state.models[model_name] = {
                "pipeline": pipeline,
                "X_test": X_test,
                "y_test": y_test,
            }
        st.success(f"✅ Modèle **{model_name}** entraîné et enregistré.")

    # Liste des modèles disponibles
    if st.session_state.models:
        st.markdown("---")
        st.subheader("Modèles entraînés")
        for name in st.session_state.models:
            st.markdown(f"- {name}")


# ============================================================
# PAGE : ÉVALUATION
# ============================================================

def page_evaluation():
    st.title("📋 Évaluation des modèles")

    if not st.session_state.models:
        st.warning("Aucun modèle entraîné. Rendez-vous dans la page **Apprentissage**.")
        return

    # Calcul des métriques pour chaque modèle
    rows = []
    for name, obj in st.session_state.models.items():
        pipeline = obj["pipeline"]
        X_test, y_test = obj["X_test"], obj["y_test"]
        y_pred = pipeline.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        rows.append({
            "Modèle": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
        })
        st.session_state.results[name] = {
            "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1,
            "y_pred": y_pred, "y_test": y_test,
        }

    results_df = pd.DataFrame(rows)
    st.header("1. Tableau comparatif des métriques")
    st.dataframe(results_df.style.format({
        "Accuracy": "{:.4f}", "Precision": "{:.4f}",
        "Recall": "{:.4f}", "F1-score": "{:.4f}",
    }), use_container_width=True)

    # --- Matrice de confusion pour un modèle choisi --------------------
    st.header("2. Matrice de confusion")
    selected = st.selectbox(
        "Choisissez un modèle pour afficher sa matrice :",
        list(st.session_state.results.keys())
    )
    y_test = st.session_state.results[selected]["y_test"]
    y_pred = st.session_state.results[selected]["y_pred"]

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Réel : Non", "Réel : Oui"],
        columns=["Prédit : Non", "Prédit : Oui"]
    )
    fig_cm = px.imshow(
        cm_df, text_auto=True, aspect="auto",
        color_continuous_scale="Blues",
        title=f"Matrice de confusion — {selected}"
    )
    fig_cm.update_layout(xaxis_title="Classe prédite",
                         yaxis_title="Classe réelle")
    st.plotly_chart(fig_cm, use_container_width=True)

    # --- Comparaison graphique des modèles -----------------------------
    st.header("3. Comparaison graphique des modèles")
    df_long = results_df.melt(
        id_vars="Modèle",
        value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
        var_name="Métrique", value_name="Valeur"
    )
    fig_cmp = px.bar(
        df_long, x="Modèle", y="Valeur", color="Métrique",
        barmode="group",
        title="Comparaison des métriques par modèle",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_cmp.update_yaxes(range=[0, 1.05])
    st.plotly_chart(fig_cmp, use_container_width=True)

    # --- Réponses aux questions ---------------------------------------
    st.header("🔎 Réponses aux questions")
    best_acc = results_df.loc[results_df["Accuracy"].idxmax(), "Modèle"]
    best_f1 = results_df.loc[results_df["F1-score"].idxmax(), "Modèle"]
    st.markdown(f"- **Meilleure Accuracy** : `{best_acc}`")
    st.markdown(f"- **Meilleur F1-score** : `{best_f1}`")
    st.markdown(
        "- **Pourquoi l'Accuracy seule est insuffisante ?** "
        "Les classes sont fortement déséquilibrées (~88 % de « non »). "
        "Un modèle qui prédit toujours « non » atteint déjà ~88 % d'accuracy "
        "sans être utile. Il faut donc considérer Precision, Recall et F1-score, "
        "qui mesurent la capacité à détecter les souscripteurs réels."
    )
    st.markdown(
        "- **Modèle retenu** : généralement **Random Forest** ou **Logistic Regression** "
        "avec un bon compromis Precision/Recall. Justifier selon les résultats obtenus."
    )


# ============================================================
# PAGE : PRÉDICTION
# ============================================================

def page_prediction():
    st.title("🔮 Prédiction d'un nouveau client")

    if not st.session_state.models:
        st.warning("Aucun modèle entraîné. Rendez-vous dans la page **Apprentissage**.")
        return

    model_name = st.selectbox(
        "Modèle utilisé pour la prédiction :",
        list(st.session_state.models.keys())
    )
    pipeline = st.session_state.models[model_name]["pipeline"]

    with st.form("form_prediction"):
        st.subheader("Caractéristiques du client")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Âge", min_value=18, max_value=100, value=35)
            job = st.selectbox(
                "Profession",
                ["admin.", "blue-collar", "entrepreneur", "housemaid",
                 "management", "retired", "self-employed", "services",
                 "student", "technician", "unemployed", "unknown"]
            )
            marital = st.selectbox(
                "Situation matrimoniale",
                ["divorced", "married", "single"]
            )
            education = st.selectbox(
                "Niveau d'études",
                ["primary", "secondary", "tertiary", "unknown"]
            )

        with col2:
            balance = st.number_input("Solde bancaire (€)",
                                      min_value=-10000, max_value=200000,
                                      value=2500, step=100)
            housing = st.selectbox("Crédit immobilier", ["no", "yes"])
            loan = st.selectbox("Prêt personnel", ["no", "yes"])

        submitted = st.form_submit_button("🔎 Prédire la souscription")

    if submitted:
        # Construction d'un DataFrame à une ligne avec les mêmes colonnes
        X_new = pd.DataFrame([{
            "age": age, "job": job, "marital": marital,
            "education": education, "balance": balance,
            "housing": housing, "loan": loan
        }])

        with st.spinner("Calcul de la prédiction..."):
            pred = pipeline.predict(X_new)[0]
            proba = pipeline.predict_proba(X_new)[0]

        label = "Oui" if pred == 1 else "Non"
        proba_yes = proba[1] * 100

        st.markdown("---")
        st.subheader("Résultat")
        if pred == 1:
            st.success(f"### Souscription : **Oui**")
        else:
            st.error(f"### Souscription : **Non**")

        st.metric("Probabilité de souscription", f"{proba_yes:.1f} %")
        st.progress(min(int(proba_yes), 100))
        st.caption(
            f"Probabilité de non-souscription : {(1 - proba[1]) * 100:.1f} %"
        )


# ============================================================
# NAVIGATION PRINCIPALE
# ============================================================

def main():
    init_session_state()

    # Menu latéral
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Menu",
        ["Accueil", "Données", "Visualisation",
         "Apprentissage", "Évaluation", "Prédiction"]
    )

    # Routage
    if page == "Accueil":
        page_accueil()
    elif page == "Données":
        page_donnees()
    elif page == "Visualisation":
        page_visualisation()
    elif page == "Apprentissage":
        page_apprentissage()
    elif page == "Évaluation":
        page_evaluation()
    elif page == "Prédiction":
        page_prediction()
    else:
        page_accueil()


if __name__ == "__main__":
    main()