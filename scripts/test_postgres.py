
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexation.postgres_store import PostgresStore


def main():

    print("===== TEST POSTGRESQL =====")

    store = PostgresStore()
    store.initialize()

    connection = store.connect()

    try:

        with connection.cursor() as cursor:

            cursor.execute("SELECT version();")
            print("Serveur :", cursor.fetchone()[0])

            cursor.execute("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                AND table_name IN ('documents', 'elements')
                ORDER BY table_name;
            """)

            tables = [row[0] for row in cursor.fetchall()]

            for table in tables:
                print("Table :", table)

            success = set(tables) == {
                "documents",
                "elements"
            }

    finally:
        connection.close()

    print("TEST :", "PASS" if success else "FAIL")

    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
