
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INVENTORY = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "inventaire.csv"
)

with INVENTORY.open(
    encoding="utf-8-sig",
    newline=""
) as f:

    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)

updated = 0

for row in rows:

    if row["relative_path"] == (
        "documents/articles_scientifiques/boite-cart.pdf"
    ):

        row["format"] = "pdf_natif"
        row["version"] = "1.0"
        row["equipement_id"] = "PCB-001"
        row["famille"] = "PCB"
        row["access_groups"] = "maintenance_pcb"
        row["description"] = (
            "Article scientifique sur les defauts PCB"
        )

        updated += 1

if updated != 1:
    raise RuntimeError(
        f"Un document attendu, {updated} trouve(s)"
    )

temporary = INVENTORY.with_suffix(".tmp")

with temporary.open(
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

temporary.replace(INVENTORY)

print("===== METADONNEES =====")
print("Documents modifies :", updated)
print("TEST : PASS")
