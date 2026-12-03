
import torch
import torch.nn.functional as F
import transformers

from transformers import AutoModel, AutoProcessor

MODEL_NAME = "google/siglip2-base-patch16-224"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

QUERIES = [
    "Une carte electronique avec un court-circuit",
    "Un connecteur electrique",
    "Une piste de cuivre interrompue",
    "Short circuit defect on PCB",
    "Electrical wiring connector",
    "Broken copper trace on PCB",
]


def main():
    print("===== DIAGNOSTIC SIGLIP2 =====")

    print("Modele :", MODEL_NAME)
    print("Device :", DEVICE)
    print("PyTorch :", torch.__version__)
    print("Transformers :", transformers.__version__)

    print("\nChargement du modele...")

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    ).to(DEVICE).eval()

    tokenizer = processor.tokenizer

    print("\n===== TOKENIZER =====")

    print("Classe :", type(tokenizer).__name__)
    print("Vocabulaire :", tokenizer.vocab_size)
    print("Taille totale :", len(tokenizer))
    print("BOS token :", tokenizer.bos_token)
    print("BOS ID :", tokenizer.bos_token_id)
    print("EOS token :", tokenizer.eos_token)
    print("EOS ID :", tokenizer.eos_token_id)
    print("PAD ID :", tokenizer.pad_token_id)
    print("UNK ID :", tokenizer.unk_token_id)

    print("\n===== CONFIGURATION =====")

    text_config = model.config.text_config

    for name in [
        "vocab_size",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "max_position_embeddings",
        "hidden_size",
    ]:
        print(
            name,
            ":",
            getattr(text_config, name, None)
        )

    print("\n===== COUCHE EMBEDDINGS =====")

    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Embedding)
        and "token_embedding" in name
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            "Impossible d'identifier une couche "
            "token_embedding unique."
        )

    name, embedding = candidates[0]

    vocab_capacity = embedding.num_embeddings

    print("Couche :", name)
    print("Capacite :", vocab_capacity)
    print("Dimension :", embedding.embedding_dim)

    print("\n===== TEST DES REQUETES =====")

    inputs = processor(
        text=QUERIES,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    ).to(DEVICE)

    input_ids = inputs["input_ids"]

    minimum = int(input_ids.min().item())
    maximum = int(input_ids.max().item())

    print("Shape :", tuple(input_ids.shape))
    print("Token ID minimum :", minimum)
    print("Token ID maximum :", maximum)

    assert minimum >= 0
    assert maximum < vocab_capacity

    print("IDs des requetes valides : PASS")

    print("\n===== TOKENS SPECIAUX =====")

    for name in [
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "unk_token_id",
    ]:
        value = getattr(tokenizer, name, None)

        valid = (
            value is None
            or 0 <= value < vocab_capacity
        )

        print(
            name,
            ":",
            value,
            "|",
            "PASS" if valid else "FAIL"
        )

        assert valid

    print("\n===== TEST EMBEDDINGS =====")

    with torch.inference_mode():
        output = model.get_text_features(**inputs)

        if isinstance(output, torch.Tensor):
            vectors = output
        else:
            vectors = output.pooler_output

        vectors = F.normalize(
            vectors.float(),
            p=2,
            dim=-1,
        )

    print("Shape :", tuple(vectors.shape))
    print(
        "Valeurs finies :",
        torch.isfinite(vectors).all().item()
    )

    assert vectors.shape == (len(QUERIES), 768)
    assert torch.isfinite(vectors).all()

    norms = torch.linalg.vector_norm(
        vectors,
        dim=-1
    )

    print("Normes :", norms.cpu().tolist())

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-5,
    )

    print("\n===== SIMILARITE FR / EN =====")

    for i in range(3):
        score = torch.dot(
            vectors[i],
            vectors[i + 3]
        ).item()

        print("\nFR :", QUERIES[i])
        print("EN :", QUERIES[i + 3])
        print("Cosinus :", round(score, 4))

    print("\n===== VALIDATION =====")

    print("Tokenisation des requetes : PASS")
    print("Generation des embeddings : PASS")
    print("Normalisation des vecteurs : PASS")

    print(
        "ATTENTION : les avertissements de "
        "configuration restent a analyser."
    )

    print("TEST TECHNIQUE : PASS")


if __name__ == "__main__":
    main()
