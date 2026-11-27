
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
OUTPUT = CORPUS / "inventaire.csv"

TYPES = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".json": "annotation",
    ".txt": "texte"
}


def calculate_sha256(path):
    sha = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)

    return sha.hexdigest()


def generate_inventory():

    rows = []
    seen = {}

    if not CORPUS.is_dir():
        raise FileNotFoundError(CORPUS)

    if OUTPUT.exists():
        if OUTPUT.read_text(
            encoding="utf-8-sig"
        ).strip():
            raise FileExistsError(
                "Inventaire non vide : écrasement refusé."
            )

    for path in sorted(CORPUS.rglob("*")):

        if not path.is_file():
            continue

        extension = path.suffix.lower()

        if extension not in TYPES:
            continue

        relative_path = path.relative_to(
            CORPUS
        ).as_posix()

        sha256 = calculate_sha256(path)

        document_id = "DOC-" + hashlib.sha256(
            relative_path.encode("utf-8")
        ).hexdigest()[:16]

        duplicate_of = seen.get(sha256, "")

        if not duplicate_of:
            seen[sha256] = document_id

        rows.append({
            "document_id": document_id,
            "filename": path.name,
            "relative_path": relative_path,
            "document_type": TYPES[extension],
            "version": "1.0",
            "equipement_id": "",
            "famille": "",
            "access_groups": "",
            "description": "",
            "size_bytes": path.stat().st_size,
            "sha256": sha256,
            "duplicate_of": duplicate_of
        })

    fields = [
        "document_id",
        "filename",
        "relative_path",
        "document_type",
        "version",
        "equipement_id",
        "famille",
        "access_groups",
        "description",
        "size_bytes",
        "sha256",
        "duplicate_of"
    ]

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    duplicates = sum(
        bool(row["duplicate_of"])
        for row in rows
    )

    print("Inventaire genere avec succes")
    print(f"Fichiers inventories : {len(rows)}")
    print(f"Fichiers uniques : {len(seen)}")
    print(f"Doublons detectes : {duplicates}")
    print(f"Fichier CSV : {OUTPUT}")


if __name__ == "__main__":
    generate_inventory()
