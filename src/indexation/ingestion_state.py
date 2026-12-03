
import json
import hashlib

from src.indexation.postgres_store import PostgresStore


PIPELINE_VERSION = "2.1"

MODEL_NAME = (
    "BAAI/bge-m3"
    "+clip-ViT-B-32"
    "+clip-ViT-B-32-multilingual-v1"
)


class IngestionState:

    def __init__(self):
        self.postgres = PostgresStore()

    def initialize(self):

        connection = self.postgres.connect()

        try:
            with connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS ingestion_state (
                            document_id TEXT PRIMARY KEY,
                            fingerprint TEXT NOT NULL,
                            pipeline_version TEXT NOT NULL,
                            model_name TEXT NOT NULL,
                            status TEXT NOT NULL
                                CHECK (
                                    status IN (
                                        'processing',
                                        'success',
                                        'failed'
                                    )
                                ),
                            elements_count INTEGER DEFAULT 0,
                            vectors_count INTEGER DEFAULT 0,
                            images_count INTEGER DEFAULT 0,
                            error_message TEXT,
                            updated_at TIMESTAMPTZ DEFAULT NOW()
                        );
                    """)

        finally:
            connection.close()

    @staticmethod
    def fingerprint(row):

        metadata = {
            "document_id": row["document_id"],
            "sha256": row["sha256"],
            "filename": row["filename"],
            "relative_path": row["relative_path"],
            "format": row["format"],
            "version": row["version"],
            "famille": row["famille"],
            "equipement_id": row["equipement_id"],
            "description": row["description"],
            "duplicate_of": row["duplicate_of"],
            "access_groups": sorted({
                group.strip()
                for group in row["access_groups"].split(";")
                if group.strip()
            }),
            "pipeline_version": PIPELINE_VERSION,
            "model_name": MODEL_NAME,
        }

        serialized = json.dumps(
            metadata,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(self, document_id):

        connection = self.postgres.connect()

        try:
            with connection.cursor() as cursor:

                cursor.execute("""
                    SELECT fingerprint, status,
                           elements_count,
                           vectors_count,
                           images_count
                    FROM ingestion_state
                    WHERE document_id = %s
                """, (document_id,))

                result = cursor.fetchone()

                if result is None:
                    return None

                return {
                    "fingerprint": result[0],
                    "status": result[1],
                    "elements_count": result[2],
                    "vectors_count": result[3],
                    "images_count": result[4],
                }

        finally:
            connection.close()

    def save(
        self,
        row,
        status,
        elements=0,
        vectors=0,
        images=0,
        error=None
    ):

        connection = self.postgres.connect()

        try:
            with connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        INSERT INTO ingestion_state (
                            document_id,
                            fingerprint,
                            pipeline_version,
                            model_name,
                            status,
                            elements_count,
                            vectors_count,
                            images_count,
                            error_message,
                            updated_at
                        )
                        VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, NOW()
                        )
                        ON CONFLICT (document_id)
                        DO UPDATE SET
                            fingerprint = EXCLUDED.fingerprint,
                            pipeline_version =
                                EXCLUDED.pipeline_version,
                            model_name = EXCLUDED.model_name,
                            status = EXCLUDED.status,
                            elements_count =
                                EXCLUDED.elements_count,
                            vectors_count =
                                EXCLUDED.vectors_count,
                            images_count =
                                EXCLUDED.images_count,
                            error_message =
                                EXCLUDED.error_message,
                            updated_at = NOW()
                    """, (
                        row["document_id"],
                        self.fingerprint(row),
                        PIPELINE_VERSION,
                        MODEL_NAME,
                        status,
                        elements,
                        vectors,
                        images,
                        error
                    ))

        finally:
            connection.close()

    def needs_ingestion(self, row):

        state = self.get(row["document_id"])

        if state is None:
            return True

        if state["status"] != "success":
            return True

        return (
            state["fingerprint"]
            != self.fingerprint(row)
        )
