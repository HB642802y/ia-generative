
import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")


class PostgresStore:

    def connect(self):

        return psycopg2.connect(
            host="localhost",
            port=5433,
            database="maintidoc",
            user="maintidoc",
            password=os.environ["POSTGRES_PASSWORD"]
        )

    def initialize(self):

        connection = self.connect()

        try:
            with connection:

                with connection.cursor() as cursor:

                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS documents (
                            document_id TEXT PRIMARY KEY,
                            filename TEXT NOT NULL,
                            relative_path TEXT NOT NULL,
                            document_type TEXT NOT NULL,
                            format TEXT,
                            version TEXT,
                            equipement_id TEXT,
                            famille TEXT,
                            access_groups TEXT[],
                            description TEXT,
                            sha256 TEXT NOT NULL,
                            size_bytes BIGINT,
                            duplicate_of TEXT
                        );
                    """)

                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS elements (
                            id TEXT PRIMARY KEY,
                            document_id TEXT NOT NULL
                                REFERENCES documents(document_id),
                            page INTEGER,
                            element_id TEXT NOT NULL,
                            element_type TEXT NOT NULL,
                            content TEXT,
                            object_key TEXT
                        );
                    """)

        finally:
            connection.close()

        print("Tables PostgreSQL initialisees.")

    def save_document(self, row):

        groups = [
            g.strip()
            for g in row["access_groups"].split(";")
            if g.strip()
        ]

        connection = self.connect()

        try:
            with connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        INSERT INTO documents (
                            document_id, filename,
                            relative_path, document_type,
                            format, version,
                            equipement_id, famille,
                            access_groups, description,
                            sha256, size_bytes, duplicate_of
                        )
                        VALUES (
                            %s, %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s, %s, %s
                        )
                        ON CONFLICT (document_id)
                        DO UPDATE SET
                            filename = EXCLUDED.filename,
                            relative_path = EXCLUDED.relative_path,
                            document_type = EXCLUDED.document_type,
                            format = EXCLUDED.format,
                            version = EXCLUDED.version,
                            equipement_id = EXCLUDED.equipement_id,
                            famille = EXCLUDED.famille,
                            access_groups = EXCLUDED.access_groups,
                            description = EXCLUDED.description,
                            sha256 = EXCLUDED.sha256,
                            size_bytes = EXCLUDED.size_bytes,
                            duplicate_of = EXCLUDED.duplicate_of
                    """, (
                        row["document_id"],
                        row["filename"],
                        row["relative_path"],
                        row["document_type"],
                        row["format"],
                        row["version"],
                        row["equipement_id"],
                        row["famille"],
                        groups,
                        row["description"],
                        row["sha256"],
                        int(row["size_bytes"]),
                        row["duplicate_of"]
                    ))

        finally:
            connection.close()

    def save_element(self, point_id, document_id,
                     element, object_key=None):

        connection = self.connect()

        content = (
            element["content"]
            if element["type"] != "image"
            else None
        )

        try:
            with connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        INSERT INTO elements (
                            id, document_id, page,
                            element_id, element_type,
                            content, object_key
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id)
                        DO UPDATE SET
                            content = EXCLUDED.content,
                            object_key = EXCLUDED.object_key
                    """, (
                        point_id,
                        document_id,
                        element["page"],
                        element["element_id"],
                        element["type"],
                        content,
                        object_key
                    ))

        finally:
            connection.close()
