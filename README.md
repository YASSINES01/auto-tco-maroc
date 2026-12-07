# AutoVal & TCO Maroc

> **Démo en ligne (Cloudflare Pages)** : `https://<votre-projet>.pages.dev` *(URL à renseigner après déploiement)*

Plateforme analytique dédiée à la **valorisation automobile** et au **Coût Total de Détention (TCO)** sur le marché marocain. Le projet combine un pipeline d'apprentissage supervisé hors-ligne (Python) et un moteur d'inférence + explicabilité **TreeSHAP** exécuté à 100 % côté client (TypeScript), sans serveur applicatif.

---

## 1. Problématique métier

Le marché marocain de l'occasion souffre de deux asymétries majeures :

1. **Opacité de la cote réelle** : les annonces présentent une forte dispersion selon l'âge, le kilométrage, la motorisation (prime Diesel vs Essence/Hybride) et la ville, rendant difficile la distinction entre un prix juste et une surcote.
2. **Sous-estimation du coût complet (TCO)** : la décision d'achat se focalise sur le prix facial en négligeant la **décote résiduelle**, la consommation réelle (mix ville/autoroute), l'entretien et le poids fiscal de la **vignette TSAVA 2026** (CGI Art. 260-15° et 262 : jusqu'à 6 000 MAD/an pour un Diesel 11–14 CV, contre **0 MAD/an** pour une motorisation Hybride ou Électrique).

---

## 2. Architecture hybride « 0 DH » (Zéro backend)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  1. PIPELINE HORS-LIGNE (Python 3.13 · ml-pipeline/)                    │
│     CSV marché marocain (6 000 lignes) ──▶ Nettoyage IQR & bornes       │
│     ──▶ Encodage One-Hot + Contraintes monotones                        │
│     ──▶ Benchmark 5-Fold CV (Ridge, RF, XGBoost, LightGBM)              │
│     ──▶ Export unifié : model_artifact.json (351.8 Ko, 220 arbres)      │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ sync-artifact (prebuild / pretest)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. FRONTEND STATIQUE (Astro 5 + React + TS · Cloudflare Pages)         │
│     Chargement unique de /data/model_artifact.json                      │
│     ├── inference.ts  : Encodage déterministe + traversée 220 arbres    │
│     ├── treeshap.ts   : Algorithme exact de Lundberg côté navigateur    │
│     └── calculator.ts : Décote ML + Carburant + TSAVA 2026 + Entretien  │
│     Latence mesurée : 4.26 ms / véhicule (prédiction + TreeSHAP)        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Performance ML & Parité Python / TypeScript

### Benchmark 5-Fold Cross-Validation (5 864 véhicules nettoyés)

Les métriques sont évaluées hors-échantillon (Out-of-Fold) après retour à l'échelle réelle en MAD (`np.expm1`), avec ajustement strict du préprocesseur à l'intérieur de chaque fold :

| Modèle | RMSE (MAD) | MAE (MAD) | MedAE (MAD) | R² | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge** (baseline) | 14 582 ± 948 | 9 672 ± 323 | 6 175 ± 152 | 0.9840 ± 0.0018 | 5.64 ± 0.11 % |
| **RandomForest** | 12 419 ± 767 | 8 091 ± 341 | 5 283 ± 172 | 0.9884 ± 0.0009 | 4.92 ± 0.12 % |
| **XGBoost (Champion)** | **11 876 ± 605** | **7 706 ± 273** | **4 676 ± 216** | **0.9894 ± 0.0010** | **4.55 ± 0.12 %** |
| **LightGBM** | 11 923 ± 480 | 7 766 ± 238 | 4 791 ± 188 | 0.9893 ± 0.0008 | 4.61 ± 0.13 % |

### Preuve mathématique de parité (Vitest sur `parity_samples`)

- **Écart de prédiction (`predictMad` TS vs Python natif)** : erreur maximale de **`2.27 MAD`** (erreur relative max **`1.48e-5`**).
- **Écart TreeSHAP par groupe métier** : **`2.4e-6`** unités log, additivité exacte vérifiée.
- **Temps d'exécution client-side** : **`4.26 ms`** en moyenne par véhicule (prédiction + décomposition TreeSHAP complète).

---

## 4. Rapports analytiques générés

| Importance globale SHAP | Explication locale (VW Tiguan 2021) |
| :---: | :---: |
| ![Importance globale SHAP](ml-pipeline/artifacts/reports/shap_global_importance.png) | ![Explication locale SHAP](ml-pipeline/artifacts/reports/shap_local_example.png) |

| Validation Out-of-Fold (Réel vs Prédit) | Courbes de décote simulées sur 5 ans |
| :---: | :---: |
| ![Validation Out-of-Fold](ml-pipeline/artifacts/reports/actual_vs_predicted.png) | ![Courbes de décote 5 ans](ml-pipeline/artifacts/reports/depreciation_curves.png) |

---

## 5. Guide rapide & Déploiement

### Ré-entraîner le modèle ML en une commande

```powershell
cd ml-pipeline
.\.venv\Scripts\Activate.ps1
python -m src.run_pipeline
# Ou sur un CSV externe conforme à DATA_GUIDE.md :
# python -m src.run_pipeline --input data/raw/mon_dataset_kaggle.csv
```

### Exécuter les suites de tests (Python + TypeScript)

```powershell
# 1. Tests qualité ML, monotonie, TSAVA 2026 & parité Python
cd ml-pipeline
.\.venv\Scripts\pytest.exe -v

# 2. Tests de parité mathématique TypeScript vs Python (Vitest)
cd ..\web-app
npx vitest run
```

### Lancer l'application en local

```powershell
cd web-app
npm install
npm run dev
```

### Paramètres de déploiement Cloudflare Pages

| Paramètre | Valeur |
| :--- | :--- |
| **Root directory** | `web-app` |
| **Build command** | `npm run build` |
| **Build output directory** | `dist` |
