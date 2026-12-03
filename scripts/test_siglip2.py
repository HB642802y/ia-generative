
import time
import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_NAME = "google/siglip2-base-patch16-224"

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    ROOT
    / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"
    / "images"
    / "images"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("===== TEST SIGLIP2 =====")
print("Modele :", MODEL_NAME)
print("Device :", device)

if device == "cuda":
    print("GPU :", torch.cuda.get_device_name(0))

print("\nChargement du modele...")

processor = AutoProcessor.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME)
model = model.to(device)
model.eval()


def get_tensor(output):

    if isinstance(output, torch.Tensor):
        return output

    if getattr(output, "pooler_output", None) is not None:
        return output.pooler_output

    raise TypeError(
        f"Format de sortie inattendu : {type(output)}"
    )


paths = sorted(IMAGE_DIR.glob("*.jpg"))

if not paths:
    raise RuntimeError("Aucune image JPG trouvee")

images = []

for path in paths:
    with Image.open(path) as image:
        images.append(image.convert("RGB"))

print("Images :", len(images))

query = input("\nVotre requete : ").strip()

if not query:
    raise ValueError("Requete vide")

if device == "cuda":
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

vectors = []

with torch.inference_mode():

    for image in images:

        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(device)

        features = get_tensor(
            model.get_image_features(**inputs)
        )

        features = F.normalize(
            features,
            p=2,
            dim=-1
        )

        vectors.append(features.cpu())

    if device == "cuda":
        torch.cuda.synchronize()

    image_time = time.perf_counter() - start

    image_vectors = torch.cat(vectors, dim=0)

    start = time.perf_counter()

    text_inputs = processor(
        text=[query],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt"
    ).to(device)

    text_vector = get_tensor(
        model.get_text_features(**text_inputs)
    )

    text_vector = F.normalize(
        text_vector,
        p=2,
        dim=-1
    ).cpu()

    if device == "cuda":
        torch.cuda.synchronize()

    query_time = time.perf_counter() - start

scores = (image_vectors @ text_vector.T).squeeze(1)

ranking = torch.argsort(
    scores,
    descending=True
)

print("\n===== RESULTATS =====")

print("Dimension images :", image_vectors.shape)
print("Dimension requete :", text_vector.shape)

print("Temps images :", round(image_time, 3), "s")
print("Temps requete :", round(query_time, 3), "s")

if device == "cuda":

    vram = torch.cuda.max_memory_allocated() / 1024**2

    print("VRAM maximale :", round(vram, 2), "Mo")

print("\n===== TOP 5 =====")

for rank, index in enumerate(ranking[:5], 1):

    index = index.item()

    print(
        f"{rank}. {paths[index].name}"
        f" | Score : {scores[index].item():.4f}"
    )

assert image_vectors.shape[0] == len(paths)
assert image_vectors.shape[1] == text_vector.shape[1]
assert torch.isfinite(scores).all()

print("\nTEST : PASS")
