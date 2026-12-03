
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

FIELDS = [
    "document_id",
    "filename",
    "relative_path",
    "document_type",
    "format",
    "version",
    "equipement_id",
    "famille",
    "access_groups",
    "description",
    "size_bytes",
    "sha256",
    "duplicate_of"
]


def calculate_sha256(path):

    sha = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)

    return sha.hexdigest()


def load_existing_inventory():

    existing = {}

    if OUTPUT.exists():

        with OUTPUT.open(
            encoding="utf-8-sig",
            newline=""
        ) as f:

            for row in csv.DictReader(f):

                existing[row["relative_path"]] = row

    return existing


def generate_inventory():

    existing = load_existing_inventory()

    rows = []
    seen = {}

    for path in sorted(CORPUS.rglob("*")):

        if not path.is_file():
            continue

        extension = path.suffix.lower()

        if extension not in TYPES:
            continue

        relative_path = path.relative_to(CORPUS).as_posix()

        sha256 = calculate_sha256(path)

        old = existing.get(relative_path, {})

        document_id = old.get("document_id") or (
            "DOC-" + hashlib.sha256(
                relative_path.encode("utf-8")
            ).hexdigest()[:16]
        )

        duplicate_of = seen.get(sha256, "")

        if not duplicate_of:
            seen[sha256] = document_id

        unchanged = old.get("sha256") == sha256

        row = {
            "document_id": document_id,
            "filename": path.name,
            "relative_path": relative_path,
            "document_type": TYPES[extension],
            "format": old.get("format", "") if unchanged else "",
            "version": old.get("version", "") if unchanged else "",
            "equipement_id": old.get("equipement_id", ""),
            "famille": old.get("famille", ""),
            "access_groups": old.get("access_groups", "") if unchanged else "",
            "description": old.get("description", ""),
            "size_bytes": path.stat().st_size,
            "sha256": sha256,
            "duplicate_of": duplicate_of
        }

        rows.append(row)

    temporary = OUTPUT.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(OUTPUT)

    duplicates = sum(
        bool(row["duplicate_of"]) for row in rows
    )

    print("===== INVENTAIRE ACTUALISE =====")
    print("Fichiers inventories :", len(rows))
    print("Fichiers uniques :", len(seen))
    print("Doublons :", duplicates)
    print("Fichier CSV :", OUTPUT)


if __name__ == "__main__":
    generate_inventory()
