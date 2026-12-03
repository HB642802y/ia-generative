
from qdrant_client import models

from src.indexation.embeddings_text import TextEmbedder
from src.indexation.qdrant_store import QdrantStore
from src.acces.permissions import get_user_groups


class SemanticSearch:

    def __init__(self):

        self.store = QdrantStore()
        self.embedder = TextEmbedder()

    def search(self, query, username, top_k=5):

        groups = get_user_groups(username)

        query_vector = self.embedder.encode_query(
            query
        )

        # Filtrage avant la recherche vectorielle
        access_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="access_groups",
                    match=models.MatchAny(
                        any=groups
                    )
                )
            ]
        )

        response = self.store.client.query_points(
            collection_name=self.store.collection,
            query=query_vector.tolist(),
            query_filter=access_filter,
            limit=top_k,
            with_payload=True
        )

        return response.points
