
import sys
import csv
import gc
import time
import random
import argparse
import threading
import statistics

from pathlib import Path
from collections import defaultdict

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from PIL import Image


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

CSV_PATH = ROOT / "eval" / "visual_corpus.csv"

BATCH_SIZE = 4
SEED = 42

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================
# 2. ARGUMENTS
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--modele",
    required=True,
    choices=["clip", "siglip2"]
)

parser.add_argument(
    "--repetitions",
    type=int,
    default=3
)

args = parser.parse_args()

if args.repetitions < 1:
    parser.error("Repetitions invalides")

if DEVICE != "cuda":
    raise RuntimeError("GPU CUDA indisponible")


# ==================================================
# 3. REQUETES TEXTUELLES
# ==================================================

TEXT_QUERIES = [
    ("fr", "plug", "Connecteur electrique"),
    ("fr", "plug", "Prise de connexion electrique"),
    ("fr", "cable_tie", "Collier de serrage de cables"),
    ("fr", "cable_tie", "Attache plastique pour cables"),
    ("fr", "short_circuit", "Court-circuit sur une carte electronique"),
    ("fr", "open_circuit", "Piste de cuivre interrompue"),
    ("fr", "mouse_bite", "Encoche sur une piste de cuivre"),
    ("fr", "missing_hole", "Trou manquant sur un circuit imprime"),
    ("fr", "spur", "Excroissance de cuivre sur PCB"),
    ("fr", "spurious_copper", "Cuivre indesirable sur PCB"),

    ("en", "plug", "Electrical connector"),
    ("en", "plug", "Electrical wiring plug"),
    ("en", "cable_tie", "Cable tie"),
    ("en", "cable_tie", "Plastic cable fastening strap"),
    ("en", "short_circuit", "Short circuit defect on PCB"),
    ("en", "open_circuit", "Broken copper trace on PCB"),
    ("en", "mouse_bite", "Mouse bite defect on PCB"),
    ("en", "missing_hole", "Missing hole on printed circuit board"),
    ("en", "spur", "Copper spur defect"),
    ("en", "spurious_copper", "Spurious copper defect")
]


# ==================================================
# 4. MESURE DE LA MEMOIRE
# ==================================================

PROCESS = psutil.Process()


def ram_usage():

    total = PROCESS.memory_info().rss

    for child in PROCESS.children(recursive=True):

        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass

    return total / 1024**2


class MemoryMonitor:

    def __init__(self):

        self.peak = ram_usage()
        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self.run,
            daemon=True
        )

    def run(self):

        while not self.stop_event.is_set():

            self.peak = max(
                self.peak,
                ram_usage()
            )

            self.stop_event.wait(0.02)

    def start(self):
        self.thread.start()

    def stop(self):

        self.stop_event.set()
        self.thread.join()

        self.peak = max(
            self.peak,
            ram_usage()
        )


def synchronize():

    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ==================================================
# 5. ENCODEUR CLIP
# ==================================================

class CLIPEncoder:

    def __init__(self):

        from sentence_transformers import SentenceTransformer

        self.image_model = SentenceTransformer(
            "clip-ViT-B-32",
            device=DEVICE
        )

        self.text_model = SentenceTransformer(
            "sentence-transformers/clip-ViT-B-32-multilingual-v1",
            device=DEVICE
        )

        self.dimension = 512

    def encode_images(self, images):

        return self.image_model.encode(
            images,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    def encode_text(self, texts):

        return self.text_model.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )


# ==================================================
# 6. ENCODEUR SIGLIP2
# ==================================================

class SigLIP2Encoder:

    def __init__(self):

        from transformers import AutoModel, AutoProcessor

        model_name = "google/siglip2-base-patch16-224"

        self.processor = AutoProcessor.from_pretrained(
            model_name
        )

        self.model = AutoModel.from_pretrained(
            model_name
        ).to(DEVICE)

        self.model.eval()

        self.dimension = 768

    @staticmethod
    def get_tensor(output):

        if isinstance(output, torch.Tensor):
            return output

        if getattr(output, "pooler_output", None) is not None:
            return output.pooler_output

        raise TypeError(
            f"Sortie inattendue : {type(output)}"
        )

    def encode_images(self, images):

        inputs = self.processor(
            images=images,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            output = self.model.get_image_features(
                **inputs
            )

            features = self.get_tensor(output)

            features = F.normalize(
                features.float(),
                p=2,
                dim=-1
            )

        return features.cpu().numpy()

    def encode_text(self, texts):

        inputs = self.processor(
            text=texts,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            output = self.model.get_text_features(
                **inputs
            )

            features = self.get_tensor(output)

            features = F.normalize(
                features.float(),
                p=2,
                dim=-1
            )

        return features.cpu().numpy()


# ==================================================
# 7. CHARGEMENT DU CORPUS
# ==================================================

with CSV_PATH.open(
    encoding="utf-8-sig",
    newline=""
) as file:

    records = list(csv.DictReader(file))

records = sorted(
    records,
    key=lambda row: row["image_id"]
)

assert records, "Corpus vide"

for record in records:

    record["label_set"] = set(
        record["labels"].split(";")
    )

    path = ROOT / record["image_path"]

    if not path.is_file():
        raise FileNotFoundError(path)


def load_image(record):

    with Image.open(
        ROOT / record["image_path"]
    ) as image:

        return image.convert("RGB")


# ==================================================
# 8. SELECTION DES REQUETES PHOTO
# ==================================================

rng = random.Random(SEED)

pcb_indices = [
    i for i, row in enumerate(records)
    if row["source"] == "pcb"
]

cable_indices = [
    i for i, row in enumerate(records)
    if row["source"] == "cablage"
]

photo_indices = (
    rng.sample(pcb_indices, min(5, len(pcb_indices)))
    + rng.sample(cable_indices, min(5, len(cable_indices)))
)

print("===== BENCHMARK VISUEL =====")

print("Modele :", args.modele)
print("GPU :", torch.cuda.get_device_name(0))
print("Images :", len(records))
print("Requetes texte :", len(TEXT_QUERIES))
print("Requetes photo :", len(photo_indices))
print("Repetitions :", args.repetitions)
print("Batch size :", BATCH_SIZE)


# ==================================================
# 9. CHARGEMENT DU MODELE
# ==================================================

print("\nChargement du modele...")

monitor = MemoryMonitor()
monitor.start()

torch.cuda.reset_peak_memory_stats()

if args.modele == "clip":
    encoder = CLIPEncoder()
else:
    encoder = SigLIP2Encoder()

synchronize()

print("Dimension :", encoder.dimension)


# ==================================================
# 10. ECHAUFFEMENT GPU
# ==================================================

print("\nEchauffement GPU...")

warmup_images = [
    load_image(record)
    for record in records[:BATCH_SIZE]
]

encoder.encode_images(warmup_images)

encoder.encode_text([
    "Electrical connector"
])

synchronize()

for image in warmup_images:
    image.close()

del warmup_images

gc.collect()


# ==================================================
# 11. INDEXATION DES IMAGES
# ==================================================

def encode_corpus():

    vectors = []

    for start in range(
        0,
        len(records),
        BATCH_SIZE
    ):

        batch = records[
            start:start + BATCH_SIZE
        ]

        images = [
            load_image(record)
            for record in batch
        ]

        try:

            embeddings = encoder.encode_images(
                images
            )

            vectors.append(embeddings)

        finally:

            for image in images:
                image.close()

        processed = min(
            start + BATCH_SIZE,
            len(records)
        )

        if processed % 40 == 0 or processed == len(records):

            print(
                f"Images : {processed}/{len(records)}",
                flush=True
            )

    return np.concatenate(vectors, axis=0)


index_times = []

for repetition in range(args.repetitions):

    print(
        f"\nIndexation {repetition + 1}/{args.repetitions}"
    )

    synchronize()

    start = time.perf_counter()

    image_vectors = encode_corpus()

    synchronize()

    elapsed = time.perf_counter() - start

    index_times.append(elapsed)

    print(
        f"Temps indexation : {elapsed:.3f} s"
    )

    gc.collect()

assert image_vectors.shape == (
    len(records),
    encoder.dimension
)

assert np.isfinite(image_vectors).all()


# ==================================================
# 12. METRIQUES DE RECHERCHE
# ==================================================

def evaluate_ranking(ranking, relevant):

    relevant = set(relevant)

    if not relevant:
        raise ValueError("Aucun resultat pertinent")

    top5 = ranking[:5]

    found = len(
        set(top5) & relevant
    )

    hit5 = int(found > 0)

    recall5 = found / len(relevant)

    precision5 = found / 5

    rr10 = 0.0

    for rank, index in enumerate(
        ranking[:10],
        start=1
    ):

        if index in relevant:

            rr10 = 1 / rank
            break

    return {
        "hit_at_5": hit5,
        "recall_at_5": recall5,
        "precision_at_5": precision5,
        "rr_at_10": rr10
    }


# ==================================================
# 13. RECHERCHE TEXTE-IMAGE
# ==================================================

results = []

print("\n===== RECHERCHE TEXTE-IMAGE =====")

for query_id, (language, label, query) in enumerate(
    TEXT_QUERIES,
    start=1
):

    relevant = [
        i for i, record in enumerate(records)
        if label in record["label_set"]
    ]

    times = []

    for repetition in range(args.repetitions):

        synchronize()

        start = time.perf_counter()

        query_vector = encoder.encode_text(
            [query]
        )[0]

        scores = image_vectors @ query_vector

        ranking = np.argsort(
            -scores,
            kind="stable"
        ).tolist()

        synchronize()

        times.append(
            time.perf_counter() - start
        )

    metrics = evaluate_ranking(
        ranking,
        relevant
    )

    source = (
        "cablage"
        if label in {"plug", "cable_tie"}
        else "pcb"
    )

    row = {
        "modele": args.modele,
        "query_id": f"T{query_id:02d}",
        "query_type": "texte",
        "language": language,
        "source": source,
        "query": query,
        "expected_labels": label,
        "annotation_status": (
            "parsed"
            if source == "cablage"
            else "provisional"
        ),
        "relevant_count": len(relevant),
        "temps_moyen_s": statistics.mean(times),
        "temps_median_s": statistics.median(times),
        "top5": ";".join(
            records[i]["image_id"]
            for i in ranking[:5]
        ),
        **metrics
    }

    results.append(row)

    print(
        f"T{query_id:02d} | {label}"
        f" | Hit@5={metrics['hit_at_5']}"
        f" | Recall@5={metrics['recall_at_5']:.4f}"
        f" | RR@10={metrics['rr_at_10']:.4f}"
    )


# ==================================================
# 14. RECHERCHE PHOTO-IMAGE
# ==================================================

print("\n===== RECHERCHE PHOTO-IMAGE =====")

for query_id, image_index in enumerate(
    photo_indices,
    start=1
):

    record = records[image_index]

    labels = record["label_set"]

    # Pertinence : au moins une classe commune.
    # La photo de requete est exclue.

    relevant = [
        i for i, candidate in enumerate(records)
        if i != image_index
        and candidate["label_set"] & labels
    ]

    if not relevant:

        print(
            "Requete ignoree : aucun autre resultat pertinent"
        )

        continue

    times = []

    for repetition in range(args.repetitions):

        synchronize()

        start = time.perf_counter()

        with load_image(record) as image:

            query_vector = encoder.encode_images(
                [image]
            )[0]

        scores = image_vectors @ query_vector

        scores[image_index] = -np.inf

        ranking = [
            int(i)
            for i in np.argsort(
                -scores,
                kind="stable"
            )
            if i != image_index
        ]

        synchronize()

        times.append(
            time.perf_counter() - start
        )

    metrics = evaluate_ranking(
        ranking,
        relevant
    )

    row = {
        "modele": args.modele,
        "query_id": f"P{query_id:02d}",
        "query_type": "photo",
        "language": "",
        "source": record["source"],
        "query": record["image_path"],
        "expected_labels": ";".join(sorted(labels)),
        "annotation_status": record["annotation_status"],
        "relevant_count": len(relevant),
        "temps_moyen_s": statistics.mean(times),
        "temps_median_s": statistics.median(times),
        "top5": ";".join(
            records[i]["image_id"]
            for i in ranking[:5]
        ),
        **metrics
    }

    results.append(row)

    print(
        f"P{query_id:02d} | {record['source']}"
        f" | Hit@5={metrics['hit_at_5']}"
        f" | Recall@5={metrics['recall_at_5']:.4f}"
        f" | RR@10={metrics['rr_at_10']:.4f}"
    )


# ==================================================
# 15. MESURES DES RESSOURCES
# ==================================================

synchronize()

monitor.stop()

ram_peak = monitor.peak

vram_peak = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)


# ==================================================
# 16. EXPORT DES RESULTATS DETAILLES
# ==================================================

output = (
    ROOT
    / "eval"
    / f"benchmark_visual_{args.modele}_{args.repetitions}rep.csv"
)

with output.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)


# ==================================================
# 17. SYNTHESE PAR GROUPE
# ==================================================

groups = defaultdict(list)

for row in results:

    groups["global"].append(row)

    groups[row["query_type"]].append(row)

    groups[row["source"]].append(row)

    groups[
        row["annotation_status"]
    ].append(row)

    groups[
        row["query_type"] + "_" + row["source"]
    ].append(row)

    if row["language"]:

        groups[
            "langue_" + row["language"]
        ].append(row)

    if row["query_type"] == "texte":

        groups[
            "classe_" + row["expected_labels"]
        ].append(row)


summary = []

for group, rows in groups.items():

    summary.append({
        "modele": args.modele,
        "groupe": group,
        "images": len(records),
        "dimension": encoder.dimension,
        "requetes": len(rows),
        "repetitions": args.repetitions,
        "batch_size": BATCH_SIZE,
        "hit_at_5": statistics.mean(
            r["hit_at_5"] for r in rows
        ),
        "recall_at_5": statistics.mean(
            r["recall_at_5"] for r in rows
        ),
        "precision_at_5": statistics.mean(
            r["precision_at_5"] for r in rows
        ),
        "mrr_at_10": statistics.mean(
            r["rr_at_10"] for r in rows
        ),
        "temps_requete_moyen_s": statistics.mean(
            r["temps_moyen_s"] for r in rows
        ),
        "temps_indexation_moyen_s": statistics.mean(
            index_times
        ),
        "temps_indexation_median_s": statistics.median(
            index_times
        ),
        "ram_pic_mo": ram_peak,
        "vram_pic_mo": vram_peak,
        "device": DEVICE
    })


summary_path = (
    ROOT
    / "eval"
    / f"benchmark_visual_{args.modele}_{args.repetitions}rep_summary.csv"
)

with summary_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)


# ==================================================
# 18. AFFICHAGE FINAL
# ==================================================

print("\n===== SYNTHESE =====")

for row in summary:

    if row["groupe"] not in {
        "global",
        "texte",
        "photo",
        "pcb",
        "cablage"
    }:
        continue

    print("\nGroupe :", row["groupe"])

    print(
        "Hit@5 :",
        round(row["hit_at_5"] * 100, 2),
        "%"
    )

    print(
        "Recall@5 :",
        round(row["recall_at_5"] * 100, 2),
        "%"
    )

    print(
        "MRR@10 :",
        round(row["mrr_at_10"], 4)
    )

    print(
        "Temps requete :",
        round(row["temps_requete_moyen_s"], 4),
        "s"
    )

print(
    "\nTemps indexation moyen :",
    round(statistics.mean(index_times), 3),
    "s"
)

print("RAM maximale :", round(ram_peak, 2), "Mo")

print("VRAM maximale :", round(vram_peak, 2), "Mo")

print("Resultats detailles :", output)

print("Synthese :", summary_path)

assert len(results) == (
    len(TEXT_QUERIES) + len(photo_indices)
), "Nombre de requetes incomplet"

print("\nTEST TECHNIQUE : PASS")

print(
    "ATTENTION : les resultats PCB sont exploratoires."
)
