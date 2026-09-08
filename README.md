# Klasifikacija srčanih bolesti

Projekat iz predmeta Mašinsko učenje. Cilj je binarno klasifikovanje pacijenata na osnovu kliničkih parametara — predviđanje prisustva ili odsustva srčane bolesti.

## Dataset

**Fajl:** `heart.csv`
**Veličina:** 270 uzoraka, 13 feature-a + 1 target kolona
**Target:** `Heart Disease` — `Presence` (1) ili `Absence` (0)
**Balans klasa:** 150 Absence (55.6%) / 120 Presence (44.4%)
**Nedostajuće vrednosti:** nema
**Duplikati:** nema

### Atributi

| Kolona | Tip | Opis |
|---|---|---|
| Age | Numerički | Starost pacijenta |
| Sex | Kategorijski | Pol (0/1) |
| Chest pain type | Kategorijski | Tip bola u grudima (1–4) |
| BP | Numerički | Krvni pritisak |
| Cholesterol | Numerički | Holesterol |
| FBS over 120 | Kategorijski | Šećer u krvi > 120 mg/dl (0/1) |
| EKG results | Kategorijski | Rezultati EKG-a (0/1/2) |
| Max HR | Numerički | Maksimalni puls |
| Exercise angina | Kategorijski | Angina izazvana fizičkom aktivnošću (0/1) |
| ST depression | Numerički | ST depresija na EKG-u |
| Slope of ST | Kategorijski | Nagib ST segmenta (1/2/3) |
| Number of vessels fluro | Kategorijski | Broj zahvaćenih krvnih sudova (0–3) |
| Thallium | Kategorijski | Nalaz Thallium testa (3/6/7) |

## Struktura projekta

```
prviProjekat/
├── heart.csv           # Dataset
├── Untitled.ipynb      # Glavni notebook (analiza i modeli)
├── Untitled1.ipynb     # Instalacija zavisnosti
├── requirements.txt    # Python paketi
└── venv/               # Virtuelno okruženje
```

## Tok analize (Untitled.ipynb)

### 1. Eksplorativna analiza (EDA)
- Pregled prvih redova, dimenzija i tipova kolona
- Provjera nedostajucih vrednosti i duplikata
- Distribucija target klase
- Histogrami numeričkih atributa
- Boxplot po klasama
- Korelaciona matrica (heatmap)

### 2. Preprocessing
- Mapiranje target kolone u numeričke vrednosti (Absence→0, Presence→1)
- Podela na trening/test skup — **80%/20%**, stratifikovano
- `ColumnTransformer` pipeline:
  - Numeričke kolone: `StandardScaler`
  - Kategorijske kolone: `OneHotEncoder`
- Rezultat: 13 originalnih → 28 transformisanih feature-a

### 3. Poređenje modela

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | **0.870** | 0.815 | **0.917** | **0.863** | 0.914 |
| kNN | 0.852 | 0.786 | **0.917** | 0.846 | **0.919** |
| SVM (RBF) | 0.852 | 0.786 | **0.917** | 0.846 | 0.911 |
| Random Forest | 0.852 | **0.833** | 0.833 | 0.833 | 0.899 |
| Decision Tree | 0.759 | 0.704 | 0.792 | 0.745 | 0.763 |
| Naive Bayes | 0.759 | 0.762 | 0.667 | 0.711 | 0.816 |

> Kao glavna metrika koriscen je **F1-score**, jer balansira precision i recall, sto je kljucno u medicinskom kontekstu.

Testiran je i efekat **SMOTE** (oversampling manjinske klase) u kombinaciji sa Logistic Regression — rezultat je neznatno slabiji po accuracy (0.833), ali identičan recall (0.917).

### 4. Optimizacija hiperparametara (GridSearchCV)

Korišćena je 5-struka stratifikovana unakrsna validacija, optimizacioni kriterijum: F1.

| Model | Optimalni parametri | CV F1 |
|---|---|---|
| Logistic Regression | `C=1` | 0.798 |
| kNN | `n_neighbors=5, p=2, weights=uniform` | 0.812 |
| SVM (RBF) | `C=1, gamma=0.1` | 0.807 |

**Odabrani model:** Logistic Regression (`C=1`) — visok F1, interpretabilnost.

### 5. Interpretabilnost modela

**Feature importance (koeficijenti LogReg):** globalni uvid u uticaj atributa
**LIME:** lokalno objašnjenje pojedinačnih predikcija (posebno False Negative slučajeva)
**SHAP (LinearExplainer):** globalna važnost — `mean(|SHAP|)` po atributu

Najvažniji atributi prema SHAP i feature importance:
- `Max HR` (maksimalni puls)
- `Chest pain type` (tip bola u grudima)
- `Number of vessels fluro` (broj zahvaćenih krvnih sudova)
- `Thallium` (nalaz Thallium testa)

### 6. Redukcija dimenzionalnosti (PCA)

| Konfiguracija | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Bez PCA (28 feature-a) | **0.870** | **0.863** | 0.914 |
| PCA 2D (vizualizacija) | - | - | - |
| PCA 90% varijanse | malo nize | malo nize | vise |

PCA nije poboljšala osnovne metrike, ali je pokazala potencijal u smanjenju šuma (viši ROC-AUC sa 90% varijanse).

## Pokretanje

### Instalacija

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### Pokretanje notebook-a

```bash
jupyter lab
# ili
jupyter notebook
```

Otvoriti `Untitled.ipynb` i pokrenuti ćelije redom.

## Glavne zavisnosti

| Paket | Verzija |
|---|---|
| Python | 3.14 |
| pandas | 2.3.3 |
| numpy | 2.4.0 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| imbalanced-learn | 0.14.1 |
| lime | 0.2.0.1 |
| shap | 0.50.0 |

Puna lista zavisnosti nalazi se u `requirements.txt`.

## Rezultati

Najbolji model je **Logistička regresija** sa sledecim performansama na test skupu:

- **Accuracy:** 0.870
- **Precision:** 0.815
- **Recall:** 0.917
- **F1-score:** 0.863
- **ROC-AUC:** 0.914

Model pravilno identifikuje 91.7% stvarno obolelih pacijenata (visok recall), sto je posebno vazno u medicinskom kontekstu gde propustanje bolesnog pacijenta ima ozbiljne posledice.
