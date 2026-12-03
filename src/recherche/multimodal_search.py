
from PIL import Image

from src.acces.permissions import get_user_groups

from src.recherche.search import SemanticSearch
from src.recherche.rrf import reciprocal_rank_fusion

from src.indexation.embeddings_image import ImageEmbedder
from src.indexation.qdrant_image_store import QdrantImageStore


class MultimodalSearch:

    def __init__(self):

        self.text_search = None
        self.image_embedder = None
        self.image_store = QdrantImageStore()

    def get_text_search(self):

        if self.text_search is None:
            self.text_search = SemanticSearch()

        return self.text_search

    def get_image_embedder(self):

        if self.image_embedder is None:

            self.image_embedder = ImageEmbedder(
                multilingual=True
            )

        return self.image_embedder

    def search(
        self,
        username,
        query=None,
        image_path=None,
        top_k=5,
        mode="multimodal"
    ):

        groups = get_user_groups(username)

        if not groups:
            raise PermissionError(
                "Aucun groupe autorise."
            )

        if not 1 <= top_k <= 20:
            raise ValueError("top_k invalide.")

        query = (query or "").strip()

        if not query and not image_path:
            raise ValueError(
                "Une question ou une photo est requise."
            )

        if mode not in {"texte", "visuel", "multimodal"}:
            raise ValueError("Mode inconnu.")

        if mode == "texte" and not query:
            raise ValueError(
                "Le mode texte exige une question."
            )

        rankings = {}

        candidates = max(20, top_k)

        # 1. Recherche textuelle BGE-M3

        if query and mode in {"texte", "multimodal"}:

            rankings["texte"] = (
                self.get_text_search().search(
                    query=query,
                    username=username,
                    top_k=candidates
                )
            )

        # 2. Recherche texte vers image

        if query and mode in {"visuel", "multimodal"}:

            embedder = self.get_image_embedder()

            vector = embedder.encode_text(query)

            rankings["texte_image"] = (
                self.image_store.search(
                    vector.tolist(),
                    groups,
                    top_k=candidates
                )
            )

        # 3. Recherche image vers image

        if image_path and mode in {
            "visuel", "multimodal"
        }:

            embedder = self.get_image_embedder()

            with Image.open(image_path) as image:

                vector = embedder.encode_image(image)

            rankings["image_image"] = (
                self.image_store.search(
                    vector.tolist(),
                    groups,
                    top_k=candidates
                )
            )

        # 4. Verification defensive des permissions

        for points in rankings.values():

            for point in points:

                payload = point.payload or {}

                allowed = set(
                    payload.get("access_groups", [])
                )

                if not allowed.intersection(groups):

                    raise PermissionError(
                        "Resultat non autorise detecte."
                    )

        # 5. Fusion des classements

        return reciprocal_rank_fusion(
            rankings,
            k=60,
            top_k=top_k
        )
