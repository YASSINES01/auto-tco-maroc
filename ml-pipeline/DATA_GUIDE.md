# Guide d'ingestion de données — AutoVal & TCO Maroc

Ce pipeline est agnostique à la source de données : tout fichier CSV conforme au schéma standardisé ci-dessous peut être utilisé pour ré-entraîner le modèle, régénérer les graphiques SHAP et exporter un nouvel artefact JSON prêt pour le frontend TypeScript.

---

## 1. Schéma CSV standardisé strict

Le fichier CSV en entrée (encodage `UTF-8`, séparateur `,`) doit contenir **exactement** les 10 colonnes suivantes :

| Colonne | Type | Valeurs acceptées / Contraintes | Exemple |
| :--- | :--- | :--- | :--- |
| `marque` | `string` | Constructeur normalisé | `Volkswagen` |
| `modele` | `string` | Nom du modèle | `Tiguan` |
| `annee` | `int` | `[2008, 2026]` | `2021` |
| `kilometrage` | `int` | `[0, 450000]` (en km) | `85000` |
| `carburant` | `string` | `Diesel`, `Essence`, `Hybride`, `Électrique` | `Diesel` |
| `boite` | `string` | `Manuelle`, `Automatique` | `Automatique` |
| `puissance_fiscale` | `int` | `[4, 25]` (chevaux fiscaux CV) | `8` |
| `ville` | `string` | Ville marocaine (ex. `Casablanca`, `Rabat`, `Marrakech`, `Tanger`, `Fès`, `Agadir`) | `Casablanca` |
| `premiere_main` | `int` | `0` ou `1` | `1` |
| `prix_mad` | `int` | `[30000, 1500000]` (en Dirhams MAD) | `268000` |

> [!NOTE]
> `src/data_prep.py` normalise automatiquement la casse et les variantes courantes (`BVA`/`Auto` → `Automatique`, `Gasoil` → `Diesel`, `Fes` → `Fès`), supprime les doublons exacts, élimine les valeurs aberrantes hors bornes et applique un filtre IQR par modèle (pour `n >= 20`).

---

## 2. Exemple de mapping depuis un CSV Kaggle (Avito / Moteur.ma)

Si vous téléchargez un export brut Kaggle (ex. colonnes `Brand`, `Model`, `Year`, `Mileage`, `Fuel`, `Gearbox`, `Fiscal_Power`, `City`, `First_Owner`, `Price_DH`), utilisez un script de mapping simple avant de lancer le pipeline :

```python
import pandas as pd

raw = pd.read_csv("data/raw/kaggle_avito_raw.csv")

mapped = pd.DataFrame({
    "marque": raw["Brand"].str.strip(),
    "modele": raw["Model"].str.strip(),
    "annee": pd.to_numeric(raw["Year"], errors="coerce"),
    "kilometrage": (
        raw["Mileage"].astype(str)
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", pd.NA)
        .astype("Float64")
    ),
    "carburant": raw["Fuel"].replace({
        "Diesel": "Diesel",
        "Essence": "Essence",
        "Hybride": "Hybride",
        "Electrique": "Électrique",
    }),
    "boite": raw["Gearbox"].replace({
        "Automatique": "Automatique",
        "Manuelle": "Manuelle",
    }),
    "puissance_fiscale": pd.to_numeric(raw["Fiscal_Power"], errors="coerce"),
    "ville": raw["City"].str.strip(),
    "premiere_main": raw["First_Owner"].map({True: 1, False: 0, "Oui": 1, "Non": 0}).fillna(0),
    "prix_mad": (
        raw["Price_DH"].astype(str)
        .str.replace(r"[^\d]", "", regex=True)
        .replace("", pd.NA)
        .astype("Float64")
    ),
})

mapped.to_csv("data/raw/mon_dataset_kaggle.csv", index=False, encoding="utf-8")
```

---

## 3. Commande unique de ré-entraînement

Activez le `venv` depuis `c:\Dev\auto-tco-maroc\ml-pipeline`, puis exécutez :

```powershell
# Pipeline complet sur le dataset calibré par défaut
.\.venv\Scripts\python.exe -m src.run_pipeline

# Ré-entraînement complet sur votre propre CSV Kaggle standardisé
.\.venv\Scripts\python.exe -m src.run_pipeline --input data/raw/mon_dataset_kaggle.csv
```

L'exécution met à jour automatiquement :
- `data/processed/clean_dataset.csv`
- `artifacts/cv_metrics.json`
- `artifacts/model_artifact.json` (consommé directement par le frontend TypeScript)
- `artifacts/reports/*.png` (4 graphiques exécutifs à 150 DPI)
