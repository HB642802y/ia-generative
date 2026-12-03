
import requests
import streamlit as st

from urllib.parse import quote


API_URL = "http://127.0.0.1:8000"

TIMEOUT = 180


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MaintiDoc",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# STYLE
# ==========================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        max-width: 1250px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# COMMUNICATION API
# ==========================================

def api_get(endpoint, params=None):

    return requests.get(
        f"{API_URL}{endpoint}",
        params=params,
        timeout=TIMEOUT
    )


def api_search(
    username,
    query,
    mode,
    top_k,
    photo
):

    data = {
        "username": username,
        "query": query,
        "mode": mode,
        "top_k": top_k
    }

    files = None

    if photo is not None:

        files = {
            "photo": (
                photo.name,
                photo.getvalue(),
                photo.type
            )
        }

    return requests.post(
        f"{API_URL}/search",
        data=data,
        files=files,
        timeout=TIMEOUT
    )


def display_error(response):

    if response.status_code == 403:

        st.error(
            "Accès refusé : permissions insuffisantes."
        )

    else:

        try:
            detail = response.json().get(
                "detail",
                "Erreur inconnue."
            )

        except ValueError:
            detail = response.text

        st.error(
            f"Erreur HTTP {response.status_code} : "
            f"{detail}"
        )


# ==========================================
# ETAT DES SERVICES
# ==========================================

st.title("MaintiDoc")

st.caption(
    "Recherche documentaire multimodale "
    "pour la maintenance industrielle"
)

try:

    health_response = api_get("/health")

    health_response.raise_for_status()

    health = health_response.json()

    users_response = api_get("/users")

    users_response.raise_for_status()

    users = users_response.json()["users"]

except requests.RequestException:

    st.error(
        "Impossible de joindre FastAPI. "
        "Vérifiez le serveur sur le port 8000."
    )

    st.stop()


if health["status"] != "ok":

    st.error(
        "Certains services sont indisponibles."
    )

    st.json(health)

    st.stop()


services = health["services"]


# ==========================================
# BARRE LATERALE
# ==========================================

with st.sidebar:

    st.header("Configuration")

    st.success("API connectée")

    user_groups = {
        user["username"]: user["groups"]
        for user in users
    }

    username = st.selectbox(
        "Utilisateur",
        list(user_groups.keys())
    )

    st.caption("Groupes autorisés")

    for group in user_groups[username]:

        st.code(group)

    st.divider()

    mode = st.selectbox(
        "Mode de recherche",
        ["multimodal", "texte", "visuel"]
    )

    top_k = st.slider(
        "Nombre de résultats",
        min_value=1,
        max_value=10,
        value=5
    )

    st.divider()

    st.subheader("Infrastructure")

    for service in [
        "postgres",
        "qdrant",
        "minio"
    ]:

        status = services.get(service)

        if status == "up":

            st.success(f"{service} : UP")

        else:

            st.error(f"{service} : DOWN")

    st.metric(
        "Vecteurs textuels",
        services.get("text_vectors", 0)
    )

    st.metric(
        "Vecteurs visuels",
        services.get("image_vectors", 0)
    )

    st.caption(
        "MaintiDoc v0.2 — Livrable 2"
    )


# ==========================================
# GESTION DE SESSION
# ==========================================

if "search_result" not in st.session_state:

    st.session_state.search_result = None


if "active_user" not in st.session_state:

    st.session_state.active_user = username


if st.session_state.active_user != username:

    st.session_state.search_result = None

    st.session_state.active_user = username


# ==========================================
# ONGLETS
# ==========================================

search_tab, access_tab, info_tab = st.tabs(
    [
        "Recherche documentaire",
        "Contrôle d'accès",
        "À propos"
    ]
)


# ==========================================
# RECHERCHE DOCUMENTAIRE
# ==========================================

with search_tab:

    st.subheader("Nouvelle recherche")

    with st.form("search_form"):

        query = st.text_area(
            "Question",
            placeholder=(
                "Quels sont les défauts "
                "des cartes électroniques ?"
            ),
            height=100
        )

        photo = st.file_uploader(
            "Photo facultative",
            type=["jpg", "jpeg", "png", "webp"],
            disabled=(mode == "texte")
        )

        submitted = st.form_submit_button(
            "Rechercher",
            type="primary",
            use_container_width=True
        )

    if photo is not None and mode != "texte":

        st.image(
            photo.getvalue(),
            caption="Photo de recherche",
            width=300
        )

    if submitted:

        st.session_state.search_result = None

        effective_photo = (
            None if mode == "texte" else photo
        )

        if not query.strip() and effective_photo is None:

            st.warning(
                "Saisissez une question "
                "ou importez une photo."
            )

        else:

            try:

                with st.spinner(
                    "Recherche documentaire en cours..."
                ):

                    response = api_search(
                        username,
                        query,
                        mode,
                        top_k,
                        effective_photo
                    )

                if response.status_code == 200:

                    st.session_state.search_result = (
                        response.json()
                    )

                else:

                    display_error(response)

            except requests.RequestException as error:

                st.error(
                    f"Erreur de communication : {error}"
                )


    # ======================================
    # AFFICHAGE DES RESULTATS
    # ======================================

    data = st.session_state.search_result

    if data is not None:

        st.divider()

        st.subheader("Résultats de recherche")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Résultats",
            data["count"]
        )

        col2.metric(
            "Temps de réponse",
            f'{data["duration_seconds"]:.2f} s'
        )

        col3.metric(
            "Mode",
            data["mode"]
        )

        if not data["results"]:

            st.info(
                "Aucun résultat dans le corpus autorisé."
            )

        for rank, result in enumerate(
            data["results"],
            start=1
        ):

            document_id = result["document_id"]

            page = result["page"]

            safe_id = quote(
                document_id,
                safe=""
            )

            with st.container(border=True):

                st.markdown(
                    f'**{rank}. {result["filename"]}**'
                )

                c1, c2, c3 = st.columns(3)

                c1.write(f"Page : {page}")

                c2.write(
                    f'Version : {result["version"]}'
                )

                c3.write(
                    f'Score RRF : '
                    f'{result["score_rrf"]:.6f}'
                )

                st.caption(
                    "Sources : "
                    + " | ".join(result["sources"])
                )

                for index, element in enumerate(
                    result["elements"]
                ):

                    element_type = element["type"]

                    element_id = element["element_id"]

                    if element_type in {
                        "texte",
                        "tableau"
                    }:

                        with st.expander(
                            f"{element_type.capitalize()} "
                            f"— {element_id}"
                        ):

                            st.text(
                                element.get("content")
                                or ""
                            )

                    elif element_type == "image":

                        safe_element = quote(
                            element_id,
                            safe=""
                        )

                        if st.button(
                            f"Afficher {element_id}",
                            key=f"img_{rank}_{index}"
                        ):

                            try:

                                image_response = api_get(
                                    f"/documents/{safe_id}"
                                    f"/images/{safe_element}",
                                    params={
                                        "username": username
                                    }
                                )

                                if (
                                    image_response.status_code
                                    == 200
                                ):

                                    st.image(
                                        image_response.content,
                                        width=450
                                    )

                                else:

                                    display_error(
                                        image_response
                                    )

                            except requests.RequestException:

                                st.error(
                                    "Image indisponible."
                                )

                if st.button(
                    f"Consulter la page {page}",
                    key=f"page_{rank}"
                ):

                    try:

                        page_response = api_get(
                            f"/documents/{safe_id}"
                            f"/pages/{page}",
                            params={
                                "username": username
                            }
                        )

                        if page_response.status_code == 200:

                            st.image(
                                page_response.content,
                                use_container_width=True
                            )

                        else:

                            display_error(page_response)

                    except requests.RequestException:

                        st.error(
                            "Page indisponible."
                        )


# ==========================================
# DEMONSTRATION ACL
# ==========================================

with access_tab:

    st.subheader(
        "Démonstration des permissions ACL"
    )

    st.write(
        "Sélectionnez un document du pilote "
        "pour vérifier vos droits d'accès."
    )

    documents = {
        "PCB — Document natif":
            "DOC-d1419d8b11c3a541",

        "Câblage — Document natif":
            "DOC-256ae306de394a6b",

        "PCB — Document scanné":
            "DOC-1cd26ed185c155e7"
    }

    selected_document = st.selectbox(
        "Document à consulter",
        list(documents.keys())
    )

    selected_page = st.number_input(
        "Numéro de page",
        min_value=1,
        max_value=100,
        value=4
    )

    st.info(
        f"Utilisateur actif : {username}"
    )

    if st.button(
        "Vérifier l'accès",
        type="primary"
    ):

        document_id = documents[
            selected_document
        ]

        try:

            response = api_get(
                f"/documents/{document_id}"
                f"/pages/{selected_page}",
                params={
                    "username": username
                }
            )

            if response.status_code == 200:

                st.success(
                    "HTTP 200 — Accès autorisé"
                )

                st.image(
                    response.content,
                    use_container_width=True
                )

            elif response.status_code == 403:

                st.error(
                    "HTTP 403 — Accès refusé"
                )

                st.warning(
                    "Votre groupe ne possède pas "
                    "les permissions nécessaires."
                )

            else:

                display_error(response)

        except requests.RequestException:

            st.error(
                "Erreur de communication avec l'API."
            )


# ==========================================
# INFORMATIONS
# ==========================================

with info_tab:

    st.subheader("À propos de MaintiDoc")

    st.write(
        """
        MaintiDoc est un système de recherche
        documentaire multimodale destiné
        à la maintenance industrielle.

        Cette version correspond au livrable 2 :
        ingestion, indexation, recherche
        et contrôle d'accès.
        """
    )

    st.markdown(
        """
        **Technologies utilisées**

        - PyMuPDF : extraction documentaire
        - Tesseract : reconnaissance OCR
        - BGE-M3 : embeddings textuels
        - CLIP multilingue : embeddings visuels
        - RRF : fusion des résultats
        - Qdrant : recherche vectorielle
        - PostgreSQL : métadonnées
        - MinIO : stockage documentaire
        - FastAPI : API REST
        - Streamlit : interface utilisateur
        """
    )

    st.warning(
        "Démonstrateur académique local : "
        "les identités utilisateurs sont simulées. "
        "Aucune génération LLM dans cette version."
    )

    st.caption(
        "Équipe : Mohamed Amrane — Youssef Mammou"
    )
