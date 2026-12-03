
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter
from PIL import Image


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

PCB_IMAGES = CORPUS / "images" / "images"
PCB_LABELS = CORPUS / "documents" / "labels"

CABLE_DIR = (
    CORPUS
    / "documents"
    / "plug_calbe_tie_detection"
)

OUTPUT = ROOT / "eval" / "visual_corpus.csv"

UNANNOTATED_OUTPUT = (
    ROOT / "eval" / "visual_unannotated.csv"
)

# Correspondance provisoire, a confirmer.
PCB_CLASSES = {
    0: "missing_hole",
    1: "mouse_bite",
    2: "open_circuit",
    3: "short_circuit",
    4: "spur",
    5: "spurious_copper"
}

records = {}
errors = []
unannotated = []

duplicates = 0
conflicts = 0


# ==================================================
# 2. CALCUL SHA-256
# ==================================================

def sha256_file(path):

    sha = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha.update(block)

    return sha.hexdigest()


# ==================================================
# 3. VALIDATION ET AJOUT DES IMAGES
# ==================================================

def add_image(path, labels, source, annotation):

    global duplicates, conflicts

    path = path.resolve()

    if not path.is_file():

        errors.append(f"Image absente : {path}")
        return

    # Verification de l'integrite de l'image
    try:

        with Image.open(path) as image:

            width, height = image.size
            image.verify()

    except Exception as exc:

        errors.append(f"{path.name} : {exc}")
        return

    digest = sha256_file(path)

    labels = sorted(set(labels))

    # Images sans annotation :
    # exclusion du benchmark sans erreur technique.
    if not labels:

        unannotated.append({
            "image_id": digest[:20],
            "image_path": path.relative_to(ROOT).as_posix(),
            "source": source,
            "width": width,
            "height": height,
            "sha256": digest,
            "annotation_path": (
                annotation.relative_to(ROOT).as_posix()
            ),
            "status": "unannotated"
        })

        return

    # Detection des doublons
    if digest in records:

        duplicates += 1

        old = records[digest]

        if set(old["labels"].split(";")) != set(labels):

            conflicts += 1

            old["annotation_status"] = "conflict"

            errors.append(
                f"Annotations contradictoires : {path.name}"
            )

        return

    # Enregistrement de l'image
    records[digest] = {
        "image_id": digest[:20],
        "image_path": path.relative_to(ROOT).as_posix(),
        "source": source,
        "labels": ";".join(labels),
        "width": width,
        "height": height,
        "sha256": digest,
        "annotation_path": (
            annotation.relative_to(ROOT).as_posix()
        ),
        "annotation_status": (
            "provisional"
            if source == "pcb"
            else "parsed"
        )
    }


print("===== PREPARATION CORPUS VISUEL =====")


# ==================================================
# 4. IMAGES PCB ET ANNOTATIONS YOLO
# ==================================================

print("\nAnalyse des images PCB...")

for annotation in sorted(PCB_LABELS.glob("*.txt")):

    image_path = PCB_IMAGES / f"{annotation.stem}.jpg"

    try:

        labels = []

        lines = annotation.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for line in lines:

            if not line.strip():
                continue

            values = line.split()

            if len(values) != 5:

                raise ValueError("Format YOLO invalide")

            class_id = int(values[0])

            if class_id not in PCB_CLASSES:

                raise ValueError(
                    f"Classe inconnue : {class_id}"
                )

            x, y, w, h = map(float, values[1:])

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):

                raise ValueError(
                    "Coordonnees YOLO invalides"
                )

            labels.append(PCB_CLASSES[class_id])

        add_image(
            image_path,
            labels,
            "pcb",
            annotation
        )

    except Exception as exc:

        errors.append(
            f"{annotation.name} : {exc}"
        )


# ==================================================
# 5. IMAGES CABLAGE ET ANNOTATIONS LABELME
# ==================================================

print("Analyse des images de cablage...")

for annotation in sorted(CABLE_DIR.glob("*.json")):

    try:

        data = json.loads(
            annotation.read_text(
                encoding="utf-8-sig"
            )
        )

        image_path = (
            annotation.parent
            / data["imagePath"]
        ).resolve()

        if not image_path.is_relative_to(
            CABLE_DIR.resolve()
        ):

            raise ValueError(
                "Chemin image invalide"
            )

        shapes = data["shapes"]

        if not isinstance(shapes, list):

            raise ValueError(
                "Champ shapes invalide"
            )

        labels = []

        for shape in shapes:

            label = shape["label"].strip().lower()

            if not label:

                raise ValueError(
                    "Label vide dans une annotation"
                )

            labels.append(label)

        add_image(
            image_path,
            labels,
            "cablage",
            annotation
        )

    except Exception as exc:

        errors.append(
            f"{annotation.name} : {exc}"
        )


# ==================================================
# 6. EXCLUSION DES CONFLITS
# ==================================================

valid_records = [
    record
    for record in records.values()
    if record["annotation_status"] != "conflict"
]


# ==================================================
# 7. GENERATION DU CSV PRINCIPAL
# ==================================================

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fields = [
    "image_id",
    "image_path",
    "source",
    "labels",
    "width",
    "height",
    "sha256",
    "annotation_path",
    "annotation_status"
]

with OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fields
    )

    writer.writeheader()
    writer.writerows(valid_records)


# ==================================================
# 8. CSV DES IMAGES SANS ANNOTATION
# ==================================================

unannotated_fields = [
    "image_id",
    "image_path",
    "source",
    "width",
    "height",
    "sha256",
    "annotation_path",
    "status"
]

with UNANNOTATED_OUTPUT.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=unannotated_fields
    )

    writer.writeheader()
    writer.writerows(unannotated)


# ==================================================
# 9. CALCUL DES STATISTIQUES
# ==================================================

sources = Counter()
classes = Counter()
statuses = Counter()

for record in valid_records:

    sources[record["source"]] += 1

    statuses[record["annotation_status"]] += 1

    for label in record["labels"].split(";"):

        classes[label] += 1


# ==================================================
# 10. AFFICHAGE DES RESULTATS
# ==================================================

print("\n===== STATISTIQUES =====")

print("Images uniques :", len(valid_records))
print("Doublons :", duplicates)
print("Conflits :", conflicts)
print("Erreurs techniques :", len(errors))
print("Images sans annotation :", len(unannotated))

print("\nImages par source :")

for source, count in sources.items():

    print(f"  {source} : {count}")

print("\nImages par classe :")

for label, count in classes.most_common():

    print(f"  {label} : {count}")

print("\nStatut des annotations :")

for status, count in statuses.items():

    print(f"  {status} : {count}")


# ==================================================
# 11. IMAGES EXCLUES
# ==================================================

if unannotated:

    print("\n===== IMAGES SANS ANNOTATION =====")

    for record in unannotated:

        print(
            "  ",
            Path(record["image_path"]).name
        )

    print(
        "\nCes images sont conservees dans le corpus"
        " mais exclues du benchmark."
    )


# ==================================================
# 12. ERREURS TECHNIQUES
# ==================================================

if errors:

    print("\n===== ERREURS TECHNIQUES =====")

    for error in errors:

        print(error)


# ==================================================
# 13. VALIDATION FINALE
# ==================================================

print("\n===== FICHIERS GENERES =====")

print("Corpus visuel :", OUTPUT)

print(
    "Images sans annotation :",
    UNANNOTATED_OUTPUT
)

assert valid_records, "Corpus visuel vide"

assert OUTPUT.is_file(), "CSV principal absent"

assert UNANNOTATED_OUTPUT.is_file(), (
    "CSV des images exclues absent"
)

assert len({
    record["sha256"]
    for record in valid_records
}) == len(valid_records), "Doublons detectes"

if errors or conflicts:

    print("\nTEST : A VERIFIER")

    raise SystemExit(1)

else:

    print("\nTEST TECHNIQUE : PASS")

print(
    "ATTENTION : les classes PCB restent provisoires."
)

print(
    "Les images sans annotation ne sont pas"
    " considerees comme des exemples negatifs."
)
