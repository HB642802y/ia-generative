
from qdrant_client import QdrantClient
from qdrant_client import models


class QdrantStore:

    def __init__(self):

        self.client = QdrantClient(
            url="http://localhost:6333"
        )

        self.collection = "maintidoc_text"
        self.dimension = 1024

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

        print("Collection :", self.collection)

    def insert(self, points):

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
