
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.pdf_extractor import extract_pdf
from src.ingestion.chunking import chunk_elements, chunk_text

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

pdfs = list(CORPUS.rglob("*.pdf"))

if not pdfs:
    print("Aucun PDF trouve.")
    raise SystemExit(1)

success = True

for pdf in pdfs:

    elements = extract_pdf(pdf)
    chunks = chunk_elements(elements)

    counts = Counter(e["type"] for e in chunks)

    print("\n===== TEST CHUNKING =====")
    print("Document :", pdf.name)
    print("Elements avant :", len(elements))
    print("Elements apres :", len(chunks))
    print("Chunks texte :", counts["texte"])
    print("Tableaux :", counts["tableau"])
    print("Images :", counts["image"])

    texts = [
        e for e in chunks
        if e["type"] == "texte"
    ]

    for element in texts:

        print(
            "ID :", element["element_id"],
            "| Page :", element["page"],
            "| Mots :", len(element["content"].split())
        )

    passed = (
        len(texts) > 0
        and all(
            0 < len(e["content"].split()) <= 200
            for e in texts
        )
        and counts["image"] ==
        sum(e["type"] == "image" for e in elements)
        and counts["tableau"] ==
        sum(e["type"] == "tableau" for e in elements)
    )

    success = success and passed

# Verification du chevauchement
sample = " ".join(str(i) for i in range(500))
parts = chunk_text(sample)

overlap_ok = (
    parts[0].split()[-40:] ==
    parts[1].split()[:40]
)

print("\nOverlap :", "PASS" if overlap_ok else "FAIL")

success = success and overlap_ok

print("TEST :", "PASS" if success else "FAIL")

raise SystemExit(0 if success else 1)
