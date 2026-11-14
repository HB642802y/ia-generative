import json
import re
import shutil
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
CORPUS_DIR = PROJECT_DIR / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
OUTPUT_DIR = CORPUS_DIR / "images" / "tri_par_classe"


def safe_folder_name(label):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("._")
    if not name:
        raise ValueError(f"Nom de classe invalide : {label!r}")
    return name


def copy_to_class(image_path, dataset_name, class_name):
    if not image_path.is_file():
        raise FileNotFoundError(f"Image introuvable pour l'annotation : {image_path}")

    destination = OUTPUT_DIR / dataset_name / safe_folder_name(class_name)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, destination / image_path.name)


def separate_json_annotated_images():
    source_dir = CORPUS_DIR / "documents" / "plug_calbe_tie_detection"
    annotation_files = sorted(source_dir.glob("*.json"))
    if not annotation_files:
        raise FileNotFoundError(f"Aucune annotation JSON trouvée dans {source_dir}")

    copied = 0
    for annotation_file in annotation_files:
        with annotation_file.open(encoding="utf-8") as file:
            annotation = json.load(file)

        labels = {
            shape["label"].strip()
            for shape in annotation.get("shapes", [])
            if isinstance(shape.get("label"), str) and shape["label"].strip()
        }
        if not labels:
            raise ValueError(f"Aucune classe trouvée dans {annotation_file}")

        image_path = source_dir / f"{annotation_file.stem}.png"
        for label in sorted(labels):
            copy_to_class(image_path, "plug_calbe_tie_detection", label)
            copied += 1

    return copied


def get_yolo_class_ids(annotation_file):
    class_ids = set()
    with annotation_file.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.split()
            if not values:
                continue
            try:
                class_id = int(values[0])
            except ValueError as error:
                raise ValueError(
                    f"ID de classe invalide dans {annotation_file}, ligne {line_number}"
                ) from error
            if class_id < 0:
                raise ValueError(
                    f"ID de classe négatif dans {annotation_file}, ligne {line_number}"
                )
            class_ids.add(class_id)

    if not class_ids:
        raise ValueError(f"Aucune classe trouvée dans {annotation_file}")
    return class_ids


def separate_yolo_annotated_images():
    labels_dir = CORPUS_DIR / "documents" / "labels"
    images_dir = CORPUS_DIR / "images" / "images"
    annotation_files = sorted(labels_dir.glob("*.txt"))
    if not annotation_files:
        raise FileNotFoundError(f"Aucune annotation TXT trouvée dans {labels_dir}")

    copied = 0
    for annotation_file in annotation_files:
        image_path = images_dir / f"{annotation_file.stem}.jpg"
        class_ids = get_yolo_class_ids(annotation_file)
        for class_id in sorted(class_ids):
            copy_to_class(image_path, "pcb", f"classe_{class_id}")
            copied += 1

    return copied


def main():
    json_copies = separate_json_annotated_images()
    yolo_copies = separate_yolo_annotated_images()
    print(f"Images copiées par classe JSON : {json_copies}")
    print(f"Images copiées par classe TXT : {yolo_copies}")
    print(f"Dossiers de sortie : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
