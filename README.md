# METABRIC Explorer

An interactive visual analytics dashboard for exploring the METABRIC breast
cancer cohort: 1,904 patients described by 31 clinical attributes, mRNA
expression z-scores for 489 genes and mutation status for 173 genes.

It is aimed at a researcher who wants to understand how the molecular subtypes
of breast cancer relate to clinical features, mutations and survival.

**Authors:** Lays Zandomingos and Renan Groto
**Year:** 2026

---

## 1. Dataset

The dataset is **not included** in the submission.

1. Download `METABRIC_RNA_Mutation.csv` from Kaggle:
   <https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric>
2. Put it, without renaming it, in the `data` folder at the root of the project:

```
<project root>/
├── app.py
├── data/
│   └── METABRIC_RNA_Mutation.csv   <-- here
└── ...
```

If the file is missing, the application stops with a message saying where to
put it.

---

## 2. Installation and running

Requires Python 3.10 or newer. From the project root:

```bash
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:8050> in a browser. A short guide opens on the first visit.

---

## 3. Project structure

```
├── app.py                  entry point of the dashboard (layout shell)
├── requirements.txt        Python dependencies
├── data/                   the dataset goes here (not included)
├── pages/                  one module per dashboard page (Dash Pages)
│   ├── overview.py
│   ├── relationships.py
│   └── clusters.py
├── assets/style.css        page layout and component styles
├── src/
│   ├── data.py             loading and cleaning (decisions documented inside), filters and
│   │                       selection, clinical / gene / mutation variables
│   ├── analysis.py         survival share, mutual information, dimensionality reduction,
│   │                       clustering, quality measures, cached heavy computations
│   ├── __init__.py         marks src as a Python package
│   ├── figures.py          colours and Plotly template, every chart builder (one section per page)
│   └── layout.py           header, filter sidebar, selection bar, cards, help + app-wide callbacks
├── notebooks/
│   └── Exploratory.ipynb   exploratory data analysis
└── report/                 project report
```

All file paths in the code are relative to the project root.

---

## 4. Exploratory notebook

`notebooks/Exploratory.ipynb` contains the exploratory analysis behind the
design of the dashboard. Besides `requirements.txt`, it needs:

```bash
pip install jupyter
```
