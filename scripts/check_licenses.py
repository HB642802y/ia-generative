
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]

CORPUS = ROOT / "L1_MaintiDoc_AMRANE-MAMMOU_Corpus"

DOCUMENTS = [
    "boite-cart.pdf",
    "electronics-15-05047-v2.pdf",
    "NASA-STD-8739.12A.pdf",
    "NASA_8739.4A_change3.pdf",
    "NASA_8739.4A_change4.pdf"
]

KEYWORDS = [
    "copyright",
    "license",
    "licence",
    "creative commons",
    "cc by",
    "public domain",
    "distribution",
    "all rights reserved",
    "permission",
    "redistribution",
    "approved for public release"
]

for filename in DOCUMENTS:

    print("\n" + "=" * 60)
    print("DOCUMENT :", filename)

    matches = list(CORPUS.rglob(filename))

    if len(matches) != 1:
        print("Fichier absent ou ambigu.")
        continue

    with pymupdf.open(matches[0]) as pdf:

        print("Nombre de pages :", len(pdf))
        print("Titre :", pdf.metadata.get("title"))
        print("Auteur :", pdf.metadata.get("author"))

        found = set()

        for page_number, page in enumerate(pdf, 1):

            lines = page.get_text().splitlines()

            for i, line in enumerate(lines):

                if any(
                    word in line.lower()
                    for word in KEYWORDS
                ):

                    excerpt = " ".join(
                        lines[max(0, i - 1):i + 3]
                    )

                    key = (page_number, excerpt)

                    if key in found:
                        continue

                    found.add(key)

                    print(
                        f"Page {page_number} :",
                        excerpt
                    )

        if not found:
            print("Aucune mention de licence detectee.")

print("\n===== VERIFICATION TERMINEE =====")
