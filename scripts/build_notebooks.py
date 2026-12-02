"""Generate clean, functional Jupyter notebooks in notebooks/ for every CivicLens pipeline stage."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = PROJECT_ROOT / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)


def make_nb(title: str, md_intro: str, code_cells: list[str]) -> dict:
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n\n{md_intro}"]},
    ]
    for code in code_cells:
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.strip().split("\n")],
            }
        )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS = {
    "01_data_inspection.ipynb": (
        "01. Dataset Inspection & Leakage Audit",
        "Inspects BBMP Sahaaya 2.0, NYC 311, COMI-LINGUA, and the curated multilingual benchmark.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\nmeta = json.loads(Path('../reports/documentation/datasets_metadata.json').read_text())\npd.DataFrame(meta)[['name', 'num_samples', 'license']]",
            "train_df = pd.read_parquet('../data/splits/train.parquet')\nff_df = pd.read_parquet('../data/splits/freeform_test.parquet')\nprint('Incident-disjoint train:', len(train_df), 'Free-form Staff Remarks:', len(ff_df))",
        ],
    ),
    "02_eda.ipynb": (
        "02. Exploratory Data Analysis",
        "Loads EDA summary statistics and displays generated visualizations from `reports/figures/`.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\neda = json.loads(Path('../reports/metrics/eda_summary.json').read_text())\nprint(json.dumps(eda, indent=2))",
            "from IPython.display import Image, display\nfor img in ['eda_category_distribution.png', 'eda_wordcloud_hindi.png', 'eda_embedding_pca.png']:\n    display(Image(filename=f'../reports/figures/{img}'))",
        ],
    ),
    "03_preprocessing.ipynb": (
        "03. Multilingual NLP Preprocessing",
        "Demonstrates Unicode NFC, PII redaction, script/language ID, Hinglish/Devanagari glossing, and negation preservation.",
        [
            "import sys; sys.path.insert(0, '..')\nfrom src.preprocessing.pipeline import MultilingualPreprocessor, PreprocessingConfig\npre = MultilingualPreprocessor(PreprocessingConfig(mode='classical'))\nfor txt in [\n    'My name is Rahul, call 9876543210. No fire anymore in transformer!',\n    'गांधी नगर में पानी की पाइपलाइन लीक हो रही है',\n    'Koramangala me 4 din se kachra nahi utha hai'\n]:\n    r = pre.process(txt)\n    print(r.detected_language, '|', r.model_input_text)",
        ],
    ),
    "04_feature_extraction.ipynb": (
        "04. Feature Extraction (TF-IDF, Word2Vec, FastText Subword)",
        "Demonstrates Word+Char TF-IDF, from-scratch Skip-gram Word2Vec, and FastText-style subword hashing.",
        [
            "import sys; sys.path.insert(0, '..')\nfrom src.classification.embeddings import FastTextSubwordVectorizer\nft = FastTextSubwordVectorizer(dim=128)\nvecs = ft.transform(['streetlight not working', 'stretlight not wrking'])\nprint('Cosine sim with typo:', float((vecs[0] @ vecs[1])))",
        ],
    ),
    "05_classical_models.ipynb": (
        "05. Classical Machine Learning Models",
        "Compares MultinomialNB, LogisticRegression, LinearSVC (Calibrated), and RandomForest on incident-disjoint splits.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\nres = json.loads(Path('../reports/metrics/classical_baselines.json').read_text())\npd.DataFrame(res['models'])[['model', 'features', 'val_macro_f1', 'test_macro_f1', 'test_accuracy', 'train_time_sec']]",
        ],
    ),
    "06_neural_models.ipynb": (
        "06. From-Scratch Deep Learning Models",
        "Compares TextCNN, LSTM, BiLSTM, and BiLSTM+Attention trained from scratch in PyTorch.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\nres = json.loads(Path('../reports/metrics/neural_models.json').read_text())\npd.DataFrame(res['models'])[['model', 'mode', 'val_macro_f1', 'test_macro_f1', 'test_accuracy', 'freeform_staff_remarks_acc']]",
        ],
    ),
    "07_urgency_prediction.ipynb": (
        "07. Context-Aware Urgency Prediction",
        "Evaluates ordinal cost-sensitive urgency prediction with negation-scoped hazard discounting.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\nurg = json.loads(Path('../reports/metrics/urgency_eval.json').read_text())\npd.DataFrame({k: v for k, v in urg.items() if isinstance(v, dict)}).T",
        ],
    ),
    "08_duplicate_detection.ipynb": (
        "08. Cross-Lingual Duplicate Detection",
        "Evaluates lexical, semantic, location-aware, and temporal duplicate scoring under gold and predicted locations.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\ndup = json.loads(Path('../reports/metrics/duplicate_eval.json').read_text())\nprint('Gold location:')\ndisplay(pd.DataFrame(dup['gold_location']))\nprint('Predicted NER location:')\ndisplay(pd.DataFrame(dup['predicted_location_end_to_end']))",
        ],
    ),
    "09_ner_extraction.ipynb": (
        "09. Named Entity Recognition (COMI-LINGUA CRF + Civic Rules)",
        "Evaluates general-purpose COMI-LINGUA BIO-CRF NER and civic-specific rule/gazetteer NER.",
        [
            "import json, sys; sys.path.insert(0, '..')\nfrom pathlib import Path\nfrom src.ner.extractor import CivicNERExtractor\nner = CivicNERExtractor('../models/comi_crf_ner.joblib')\nprint(ner.extract('Exposed wire near Primary School in Indiranagar for 2 days'))\nprint(json.loads(Path('../reports/metrics/ner_eval.json').read_text()))",
        ],
    ),
    "10_explainability_uncertainty.ipynb": (
        "10. Explainability & Uncertainty Estimation",
        "Demonstrates linear attributions, Temperature Scaling calibration, and TF-IDF Centroid OOD detection.",
        [
            "import json, joblib, sys; sys.path.insert(0, '..')\nfrom pathlib import Path\nfrom src.explainability.explainer import explain_linear_prediction\nb = joblib.load('../models/best_classical_classifier.joblib')\nprint(explain_linear_prediction(b['vectorizer'], b['classifier'], 'exposed electrical wire fallen', b['categories']))",
        ],
    ),
    "11_evaluation_ablation.ipynb": (
        "11. Comprehensive Evaluation & Ablation Studies",
        "Summarizes ablation studies, robustness stress tests, and evaluation figures.",
        [
            "import json, pandas as pd\nfrom pathlib import Path\nabl = json.loads(Path('../reports/ablation/ablation_results.json').read_text())\npd.DataFrame(abl['multilingual_processing'])",
            "rob = json.loads(Path('../reports/metrics/robustness_results.json').read_text())\nprint('Robustness pass rate:', rob['pass_rate'])\npd.DataFrame(rob['cases'])[['id', 'type', 'predicted_category', 'predicted_urgency', 'requires_human_review', 'passed']]",
        ],
    ),
}


def main() -> None:
    for fname, (title, intro, cells) in NOTEBOOKS.items():
        nb = make_nb(title, intro, cells)
        (NB_DIR / fname).write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated {len(NOTEBOOKS)} notebooks in {NB_DIR}")


if __name__ == "__main__":
    main()
