
import pymupdf as fitz

from src.acces.permissions import get_user_groups
from src.indexation.postgres_store import PostgresStore
from src.indexation.minio_store import MinioStore


class DocumentAccess:

    def __init__(self):

        self.postgres = PostgresStore()
        self.minio = MinioStore()

    def get_document(self, username, document_id):

        groups = set(get_user_groups(username))

        connection = self.postgres.connect()

        try:

            with connection.cursor() as cursor:

                cursor.execute("""
                    SELECT
                        document_id,
                        filename,
                        version,
                        sha256,
                        access_groups
                    FROM documents
                    WHERE document_id = %s
                """, (document_id,))

                row = cursor.fetchone()

        finally:

            connection.close()

        if row is None:
            raise PermissionError("Acces refuse.")

        document = {
            "document_id": row[0],
            "filename": row[1],
            "version": row[2],
            "sha256": row[3],
            "access_groups": row[4] or []
        }

        if not groups.intersection(
            document["access_groups"]
        ):
            raise PermissionError("Acces refuse.")

        return document

    def get_page(self, username, document_id, page):

        document = self.get_document(
            username,
            document_id
        )

        if not isinstance(page, int) or page < 1:
            raise ValueError("Numero de page invalide.")

        object_key = (
            f"documents/{document_id}/"
            f"{document['version']}/"
            f"{document['sha256']}/original.pdf"
        )

        data = self.minio.download_bytes(object_key)

        with fitz.open(
            stream=data,
            filetype="pdf"
        ) as pdf:

            if page > len(pdf):
                raise ValueError("Page inexistante.")

            pixmap = pdf[page - 1].get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False
            )

            return pixmap.tobytes("png")

    def get_image(self, username, document_id, element_id):

        self.get_document(
            username,
            document_id
        )

        connection = self.postgres.connect()

        try:

            with connection.cursor() as cursor:

                cursor.execute("""
                    SELECT object_key
                    FROM elements
                    WHERE document_id = %s
                    AND element_id = %s
                    AND element_type = 'image'
                """, (document_id, element_id))

                row = cursor.fetchone()

        finally:

            connection.close()

        if row is None or not row[0]:
            raise PermissionError("Acces refuse.")

        return self.minio.download_bytes(row[0])
