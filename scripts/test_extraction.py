
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.pdf_extractor import extract_pdf

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

pdfs = list(CORPUS.rglob("*.pdf"))

if not pdfs:
    print("Aucun PDF trouve.")
    raise SystemExit(1)

success = True

for pdf in pdfs:

    print("\n===== EXTRACTION PDF =====")
    print("Document :", pdf.name)

    elements = extract_pdf(pdf)

    counts = Counter(
        e["type"] for e in elements
    )

    print("Textes :", counts["texte"])
    print("Tableaux :", counts["tableau"])
    print("Images :", counts["image"])
    print("Total :", len(elements))

    for element in elements:

        print(
            "Page :", element["page"],
            "| Type :", element["type"],
            "| ID :", element["element_id"]
        )

    passed = counts["texte"] > 0

    if pdf.name == "boite-cart.pdf":
        passed = (
            passed
            and counts["image"] > 0
            and counts["tableau"] > 0
        )

    print("\nTEST :", "PASS" if passed else "FAIL")

    success = success and passed

raise SystemExit(0 if success else 1)
