# MaintiDoc — Livrable 1

## Membres
- AMRANE
- MAMMOU

## Objectif
Créer un assistant documentaire multimodal d'aide à la maintenance, capable de rechercher des informations dans des documents techniques, d'exploiter des images et de préparer des tickets soumis à validation humaine.

## Familles étudiées
- Famille 1 : boîtiers électroniques automobiles (ECU, calculateurs, PCB).
- Famille 2 : faisceaux électriques, câbles et connecteurs automobiles.

## Contenu du ZIP
- `L1_MaintiDoc_AMRANE-MAMMOU_Rapport.pdf` : rapport (parties 2.1 à 2.6).
- `L1_MaintiDoc_AMRANE-MAMMOU_LienGitHub.txt` : URL du dépôt GitHub.
- `README.md` : membres, objectif et structure.
- `L1_MaintiDoc_AMRANE-MAMMOU_Corpus/` : documents, inventaire et prompts.

## Structure GitHub attendue
```text
maintidoc/
├── README.md
├── .gitignore
├── docs/diagrammes/
└── corpus/
    ├── inventaire.csv
    ├── prompts_corpus.md
    ├── documents/
    │   ├── famille_1/
    │   └── famille_2/
    └── images/
```

## Règles
Chaque document doit être nommé avec son `document_id` et figurer dans `inventaire.csv`, et inversement. Vérifier les licences et les informations techniques. Identifier les documents synthétiques. Ne déposer aucun secret, mot de passe, clé API ou donnée personnelle.

**État :** squelette de démarrage à compléter. Le corpus réel et le rapport complet restent à produire et vérifier.

## Séparer les images par classe

Depuis la racine du projet, lancer :

```powershell
python separer_images_par_classe.py
```

Le script copie les images annotées dans `L1_MaintiDoc_AMRANE-MAMMOU_Corpus/images/tri_par_classe/`, sans modifier les fichiers d'origine. Une image avec plusieurs classes est copiée dans chaque dossier de classe correspondant. Les classes JSON (`plug`, `cable_tie`) sont reprises des annotations. Pour les annotations TXT, les identifiants numériques sont conservés sous la forme `classe_0`, `classe_1`, etc., car le corpus ne contient pas de fichier donnant leurs noms.
