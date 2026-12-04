"""
Model eğitimi.

Çalıştırma (proje ana klasöründe):
    python src/train.py           -> temel modeller + Rassal Orman
    python src/train.py --tune    -> ek olarak GridSearchCV ile hiperparametre ayarı (3. hafta)

Yapılanlar:
1. Veri yüklenir, temizlenir, eğitim/test olarak ayrılır.
2. Üç model eğitilir: Lojistik Regresyon, tek Karar Ağacı, Rassal Orman.
3. Eğitim verisinde 5 katlı çapraz doğrulama yapılır.
4. Test verisinde metrikler hesaplanır, grafikler çizilir.
5. Rassal Orman modeli models/ klasörüne kaydedilir.
"""

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parent))
from evaluate import (  # noqa: E402
    compute_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curves,
    plot_trees_vs_accuracy,
)
from preprocess import (  # noqa: E402
    RANDOM_STATE,
    RAW_DATA_PATH,
    ROOT,
    build_preprocessor,
    clean_data,
    load_data,
    split_data,
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def make_rf_pipeline(**rf_params):
    """Ön işleme + Rassal Orman'ı tek bir pipeline'da birleştirir."""
    params = {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": -1}
    params.update(rf_params)
    return Pipeline([
        ("preprocess", build_preprocessor(scale_numeric=False)),
        ("model", RandomForestClassifier(**params)),
    ])


def build_models():
    """Karşılaştırılacak modeller."""
    return {
        "Lojistik Regresyon": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]),
        "Karar Ağacı": Pipeline([
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        "Rassal Orman": make_rf_pipeline(),
    }


def tune_random_forest(X_train, y_train, cv):
    """
    GridSearchCV: verilen parametre kombinasyonlarının hepsini çapraz doğrulama ile dener,
    en iyisini seçer. Skor olarak ROC-AUC kullanılır.
    """
    param_grid = {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [None, 5, 10],
        "model__max_features": ["sqrt", "log2"],
        "model__min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(
        make_rf_pipeline(), param_grid, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    search.fit(X_train, y_train)
    print("\nEn iyi parametreler:", search.best_params_)
    print(f"En iyi çapraz doğrulama ROC-AUC: {search.best_score_:.3f}")
    return search.best_estimator_, search.best_params_


def main(data_path=RAW_DATA_PATH, tune=False):
    # 1) Veri
    df = clean_data(load_data(data_path))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Toplam: {len(df)} hasta | Eğitim: {len(X_train)} | Test: {len(X_test)}")
    print(f"Hasta oranı (eğitim): %{100 * y_train.mean():.1f}")

    # 2) Çapraz doğrulama (sadece eğitim verisinde)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()

    print("\n--- 5 katlı çapraz doğrulama (eğitim verisi) ---")
    cv_rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train, cv=cv,
            scoring=["accuracy", "recall", "f1", "roc_auc"],
        )
        row = {
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1": scores["test_f1"].mean(),
            "ROC-AUC": scores["test_roc_auc"].mean(),
        }
        cv_rows.append(row)
    print(pd.DataFrame(cv_rows).round(3).to_string(index=False))

    # 3) İsteğe bağlı: hiperparametre ayarı
    if tune:
        models["Rassal Orman"], best_params = tune_random_forest(X_train, y_train, cv)

    # 4) Tüm eğitim verisiyle eğit, test verisinde değerlendir
    print("\n--- Test verisi sonuçları ---")
    test_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        test_rows.append({"Model": name, **compute_metrics(model, X_test, y_test)})
    results = pd.DataFrame(test_rows).round(3)
    print(results.to_string(index=False))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORT_DIR / "sonuclar.csv", index=False)

    # 5) Grafikler
    rf = models["Rassal Orman"]
    plot_confusion_matrix(rf, X_test, y_test)
    plot_roc_curves(models, X_test, y_test)
    _, importances = plot_feature_importance(rf)
    print("\nEn önemli 5 özellik:")
    print(importances.head(5).round(3).to_string())
    _, tree_scores = plot_trees_vs_accuracy(
        make_rf_pipeline, X_train, y_train, X_test, y_test
    )
    print("\nAğaç sayısına göre test doğruluğu:",
          {k: round(v, 3) for k, v in tree_scores.items()})

    # 6) Modeli kaydet
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "rassal_orman.pkl"
    joblib.dump(rf, model_path)
    print(f"\nModel kaydedildi: {model_path.relative_to(ROOT)}")
    print("Grafikler: reports/figures/ | Sonuç tablosu: reports/sonuclar.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kalp hastalığı - Rassal Orman eğitimi")
    parser.add_argument("--data", default=str(RAW_DATA_PATH), help="CSV dosya yolu")
    parser.add_argument("--tune", action="store_true", help="GridSearchCV ile ayar yap")
    args = parser.parse_args()
    main(data_path=args.data, tune=args.tune)
