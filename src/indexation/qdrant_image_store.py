
from qdrant_client import QdrantClient, models


class QdrantImageStore:

    def __init__(self):

        self.client = QdrantClient(
            url="http://localhost:6333"
        )

        self.collection = "maintidoc_image"
        self.dimension = 512

    def initialize(self):

        if not self.client.collection_exists(
            self.collection
        ):

            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.dimension,
                    distance=models.Distance.COSINE
                )
            )

            print("Collection visuelle creee.")

        info = self.client.get_collection(
            self.collection
        )

        config = info.config.params.vectors

        if config.size != self.dimension:
            raise RuntimeError(
                "Dimension vectorielle incompatible."
            )

        if config.distance != models.Distance.COSINE:
            raise RuntimeError(
                "Distance vectorielle incompatible."
            )

        for field in [
            "access_groups",
            "document_id",
            "famille",
            "version",
            "type"
        ]:

            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True
            )

        print("Collection :", self.collection)
        print("Dimension :", self.dimension)
        print("Distance : COSINE")

    def insert(self, points):

        if not points:
            return

        self.client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True
        )

    def count(self):

        return self.client.count(
            collection_name=self.collection,
            exact=True
        ).count

    def search(self, vector, groups, top_k=5):

        if not groups:
            raise PermissionError(
                "Aucun groupe autorise."
            )

        if len(vector) != self.dimension:
            raise ValueError(
                "Dimension vectorielle incorrecte."
            )

        if not 1 <= top_k <= 100:
            raise ValueError("top_k invalide.")

        access_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="access_groups",
                    match=models.MatchAny(
                        any=list(groups)
                    )
                )
            ]
        )

        response = self.client.query_points(
            collection_name=self.collection,
            query=list(vector),
            query_filter=access_filter,
            limit=top_k,
            with_payload=True
        )

        return response.points
