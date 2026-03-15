"""
reports.py
DeepCSATProject – Generates Final PDF Submission Report

Includes:
1. Dataset summary
2. Training configuration
3. Multiclass CSAT pipeline summary
4. Training history summary
5. Classification report summary
6. Per-class classification metrics
7. Confusion matrix
8. Model artifact summary
9. Prediction pipeline summary
10. Test pipeline summary
11. Project problem statement
12. Business insights
13. Client recommendations
14. Five important conclusions
15. EDA charts appendix
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Any

import pandas as pd
from config import Config

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)


# =========================================================
# Utility helpers
# =========================================================

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8", errors="ignore")


def list_pngs(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(folder.glob("*.png"))


def format_float(x: Any, n: int = 4) -> str:
    try:
        if x is None:
            return "N/A"
        return f"{float(x):.{n}f}"
    except Exception:
        return "N/A"


def safe_int(x: Any) -> str:
    try:
        return str(int(x))
    except Exception:
        return "N/A"


def summarize_series(s: pd.Series) -> Dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(x),
        "mean": x.mean(),
        "median": x.median(),
        "std": x.std(),
        "min": x.min(),
        "max": x.max(),
    }


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="ignore")
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception:
            return None


def short_bool(flag: bool) -> str:
    return "Yes" if flag else "No"


def add_bullets(story, lines: List[str], style) -> None:
    for line in lines:
        story.append(Paragraph(f"• {line}", style))
    story.append(Spacer(1, 8))


# =========================================================
# Styles
# =========================================================

def build_styles():
    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="TitleCustom",
            fontSize=20,
            leading=24,
            alignment=1,
            spaceAfter=10,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SubTitleCustom",
            fontSize=12,
            leading=16,
            alignment=1,
            textColor=colors.HexColor("#444444"),
            spaceAfter=14,
        )
    )

    styles.add(
        ParagraphStyle(
            name="HeadingCustom",
            fontSize=13,
            leading=18,
            spaceBefore=6,
            spaceAfter=8,
            textColor=colors.white,
            backColor=colors.HexColor("#1F4E78"),
            borderPadding=6,
        )
    )

    styles.add(
        ParagraphStyle(
            name="BodyCustom",
            fontSize=10,
            leading=14,
            spaceAfter=4,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallCustom",
            fontSize=9,
            leading=12,
            spaceAfter=3,
        )
    )

    return styles


# =========================================================
# Table helper
# =========================================================

def info_table(rows, col_widths=None):
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F8FBFD")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


# =========================================================
# PDF Sections
# =========================================================

def build_title_page(story, styles):
    story.append(Spacer(1, 20))
    story.append(Paragraph("DeepCSATProject", styles["TitleCustom"]))
    story.append(Paragraph("Final Multiclass CSAT Prediction Report", styles["TitleCustom"]))
    story.append(Paragraph("Training, Prediction, Test Validation, Business Insights, and Recommendations", styles["SubTitleCustom"]))
    story.append(Spacer(1, 20))


def build_dataset_section(story, df: Optional[pd.DataFrame], cfg, styles):
    story.append(Paragraph("1. Dataset Summary", styles["HeadingCustom"]))

    if df is None:
        story.append(Paragraph("Dataset could not be loaded.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    story.append(Paragraph(f"Dataset rows: {len(df)}", styles["BodyCustom"]))
    story.append(Paragraph(f"Dataset columns: {df.shape[1]}", styles["BodyCustom"]))
    story.append(Paragraph(f"Target column: {cfg.target_col}", styles["BodyCustom"]))
    story.append(Paragraph(f"Text column: {cfg.text_col}", styles["BodyCustom"]))

    stats = summarize_series(df[cfg.target_col]) if cfg.target_col in df.columns else None

    rows = [["Metric", "Value"]]
    rows.append(["Row count", len(df)])
    rows.append(["Column count", df.shape[1]])

    if stats:
        rows.extend(
            [
                ["Target count", stats["count"]],
                ["Target mean", format_float(stats["mean"], 2)],
                ["Target median", format_float(stats["median"], 2)],
                ["Target std", format_float(stats["std"], 2)],
                ["Target min", stats["min"]],
                ["Target max", stats["max"]],
            ]
        )

    story.append(info_table(rows, col_widths=[7 * cm, 7 * cm]))
    story.append(Spacer(1, 10))

    if cfg.target_col in df.columns:
        dist = (
            pd.to_numeric(df[cfg.target_col], errors="coerce")
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
        )

        dist_rows = [["CSAT Class", "Count"]]
        for cls, cnt in dist.items():
            dist_rows.append([cls, cnt])

        story.append(Paragraph("Target Class Distribution", styles["BodyCustom"]))
        story.append(info_table(dist_rows, col_widths=[7 * cm, 7 * cm]))

    story.append(Spacer(1, 16))


def build_pipeline_section(story, styles):
    story.append(Paragraph("2. Updated Multiclass Pipeline Summary", styles["HeadingCustom"]))

    text = [
        "The project has been updated to perform true multiclass CSAT classification for classes 1, 2, 3, 4, and 5.",
        "The training pipeline filters the target to valid labels 1 to 5 only, converts them internally to 0 to 4, trains with a 5-unit softmax output layer, and maps predictions back to 1 to 5 for reporting.",
        "The preprocessing pipeline includes text cleaning, categorical cleaning, datetime feature engineering, engineered numeric features, class-weighted training, and stratified splitting.",
        "The prediction pipeline uses the saved metadata in feature_info.json so class decoding remains aligned with the training run.",
    ]
    for t in text:
        story.append(Paragraph(t, styles["BodyCustom"]))

    rows = [
        ["Pipeline Item", "Updated Behavior"],
        ["Target labels", "Raw labels restricted to CSAT 1, 2, 3, 4, 5"],
        ["Internal label encoding", "1..5 converted to 0..4 for training"],
        ["Output layer", "5-class softmax"],
        ["Loss function", "Sparse categorical crossentropy"],
        ["Split strategy", "Stratified train / validation / test"],
        ["Class balancing", "Balanced class weights used"],
        ["Metadata saved", "classes, label mapping, feature column metadata"],
        ["Production model", "best_model.keras"],
    ]

    story.append(info_table(rows, col_widths=[6 * cm, 8 * cm]))
    story.append(Spacer(1, 16))


def build_model_config_section(story, cfg, feature_info, styles):
    story.append(Paragraph("3. Model Configuration", styles["HeadingCustom"]))

    rows = [
        ["Parameter", "Value"],
        ["Batch Size", cfg.batch_size],
        ["Epochs", cfg.epochs],
        ["Learning Rate", cfg.learning_rate],
        ["Hidden Units", str(cfg.hidden_units)],
        ["Dropout", cfg.dropout],
        ["Text Embedding Dimension", cfg.text_embed_dim],
        ["Categorical Embedding Dimension", cfg.cat_embed_dim],
        ["Text Sequence Length", getattr(cfg, "text_seq_len", "N/A")],
        ["Text Max Tokens", getattr(cfg, "max_tokens", "N/A")],
        ["Categorical Max Tokens", getattr(cfg, "cat_max_tokens", "N/A")],
        ["Target Column", cfg.target_col],
    ]

    story.append(info_table(rows, col_widths=[7 * cm, 7 * cm]))
    story.append(Spacer(1, 10))

    if feature_info:
        rows2 = [["Metadata Item", "Value"]]
        rows2.append(["Text Column", feature_info.get("text_col", "N/A")])
        rows2.append(["Target Column", feature_info.get("target_col", "N/A")])
        rows2.append(["Categorical Columns Count", len(feature_info.get("categorical_cols", []))])
        rows2.append(["Numeric Columns Count", len(feature_info.get("numeric_cols", []))])
        rows2.append(["Saved Classes", str(feature_info.get("classes", []))])

        story.append(Paragraph("Saved Feature Metadata", styles["BodyCustom"]))
        story.append(info_table(rows2, col_widths=[7 * cm, 7 * cm]))

    story.append(Spacer(1, 16))


def build_training_section(story, history, styles):
    story.append(Paragraph("4. Training Summary", styles["HeadingCustom"]))

    if history is None:
        story.append(Paragraph("No training history found.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    rows = [["Metric", "Value"]]

    for metric_name in ["loss", "val_loss", "accuracy", "val_accuracy"]:
        if metric_name in history and history[metric_name]:
            rows.append([f"Final {metric_name}", format_float(history[metric_name][-1])])

    if "val_accuracy" in history and history["val_accuracy"]:
        best_val_acc = max(history["val_accuracy"])
        best_epoch = history["val_accuracy"].index(best_val_acc) + 1
        rows.append(["Best validation accuracy", format_float(best_val_acc)])
        rows.append(["Best epoch by val_accuracy", best_epoch])

    if "val_loss" in history and history["val_loss"]:
        best_val_loss = min(history["val_loss"])
        best_loss_epoch = history["val_loss"].index(best_val_loss) + 1
        rows.append(["Best validation loss", format_float(best_val_loss)])
        rows.append(["Best epoch by val_loss", best_loss_epoch])

    story.append(info_table(rows, col_widths=[8 * cm, 6 * cm]))
    story.append(Spacer(1, 16))


def build_classification_summary_section(story, report, styles):
    story.append(Paragraph("5. Classification Report Summary", styles["HeadingCustom"]))

    if report is None:
        story.append(Paragraph("Classification report not found.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    rows = [["Metric", "Value"]]
    rows.append(["Accuracy", format_float(report.get("accuracy"))])

    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})

    rows.append(["Macro Precision", format_float(macro.get("precision"))])
    rows.append(["Macro Recall", format_float(macro.get("recall"))])
    rows.append(["Macro F1", format_float(macro.get("f1-score"))])

    rows.append(["Weighted Precision", format_float(weighted.get("precision"))])
    rows.append(["Weighted Recall", format_float(weighted.get("recall"))])
    rows.append(["Weighted F1", format_float(weighted.get("f1-score"))])

    story.append(info_table(rows, col_widths=[8 * cm, 6 * cm]))
    story.append(Spacer(1, 16))


def build_per_class_report_section(story, report, styles):
    story.append(Paragraph("6. Per-Class Performance (CSAT 1 to 5)", styles["HeadingCustom"]))

    if report is None:
        story.append(Paragraph("Per-class classification metrics unavailable.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    rows = [["Class", "Precision", "Recall", "F1-Score", "Support"]]

    for cls in ["1", "2", "3", "4", "5"]:
        if cls in report:
            cls_report = report[cls]
            rows.append(
                [
                    cls,
                    format_float(cls_report.get("precision")),
                    format_float(cls_report.get("recall")),
                    format_float(cls_report.get("f1-score")),
                    safe_int(cls_report.get("support")),
                ]
            )

    story.append(info_table(rows, col_widths=[2 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]))
    story.append(Spacer(1, 16))


def build_confusion_section(story, cm_json, styles):
    story.append(Paragraph("7. Confusion Matrix", styles["HeadingCustom"]))

    if cm_json is None:
        story.append(Paragraph("Confusion matrix missing.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    labels = cm_json.get("labels", [])
    matrix = cm_json.get("matrix", [])

    rows = [["True / Pred"] + [str(x) for x in labels]]
    for i, row in enumerate(matrix):
        rows.append([str(labels[i])] + row)

    story.append(info_table(rows))
    story.append(Spacer(1, 16))


def build_artifact_section(story, artifacts_dir: Path, styles):
    story.append(Paragraph("8. Saved Artifact Summary", styles["HeadingCustom"]))

    best_model = artifacts_dir / "best_model.keras"
    final_model = artifacts_dir / "model_saved.keras"
    config_json = artifacts_dir / "config.json"
    feature_json = artifacts_dir / "feature_info.json"
    history_json = artifacts_dir / "train_history.json"
    report_json = artifacts_dir / "classification_report.json"
    cm_json = artifacts_dir / "confusion_matrix.json"

    rows = [["Artifact", "Exists", "Purpose"]]
    rows.append(["best_model.keras", short_bool(best_model.exists()), "Best checkpointed validation model for production"])
    rows.append(["model_saved.keras", short_bool(final_model.exists()), "Last saved model after training completion"])
    rows.append(["config.json", short_bool(config_json.exists()), "Saved project configuration"])
    rows.append(["feature_info.json", short_bool(feature_json.exists()), "Saved feature metadata and class mapping"])
    rows.append(["train_history.json", short_bool(history_json.exists()), "Training history by epoch"])
    rows.append(["classification_report.json", short_bool(report_json.exists()), "Structured evaluation metrics"])
    rows.append(["confusion_matrix.json", short_bool(cm_json.exists()), "Confusion matrix for classes 1 to 5"])

    story.append(info_table(rows, col_widths=[5 * cm, 2.5 * cm, 6.5 * cm]))
    story.append(Spacer(1, 16))


def build_predict_section(story, feature_info, prediction_df: Optional[pd.DataFrame], styles):
    story.append(Paragraph("9. Prediction Pipeline Summary (predict.py)", styles["HeadingCustom"]))

    paragraphs = [
        "The updated prediction pipeline loads best_model.keras with compile=False, loads feature_info.json, applies the same text and categorical cleaning used in training, performs datetime feature engineering, ensures all expected columns exist, builds the feature dictionary, predicts class probabilities, and decodes classes using the saved metadata mapping.",
        "This ensures predict.py remains aligned with the updated train.py multiclass pipeline for CSAT classes 1 to 5.",
    ]
    for p in paragraphs:
        story.append(Paragraph(p, styles["BodyCustom"]))

    if feature_info:
        rows = [["Predict Pipeline Item", "Value"]]
        rows.append(["Classes used for decoding", str(feature_info.get("classes", []))])
        rows.append(["Text column", feature_info.get("text_col", "N/A")])
        rows.append(["Target column", feature_info.get("target_col", "N/A")])
        rows.append(["Categorical column count", len(feature_info.get("categorical_cols", []))])
        rows.append(["Numeric column count", len(feature_info.get("numeric_cols", []))])
        story.append(info_table(rows, col_widths=[7 * cm, 7 * cm]))
        story.append(Spacer(1, 10))

    if prediction_df is not None and not prediction_df.empty:
        rows2 = [["Prediction Output Check", "Value"]]
        rows2.append(["Prediction file rows", len(prediction_df)])
        rows2.append(["Predicted class column present", short_bool("predicted_csat" in prediction_df.columns)])
        rows2.append(["Contains p1..p5", short_bool(all(c in prediction_df.columns for c in ["p1", "p2", "p3", "p4", "p5"]))])

        if "predicted_csat" in prediction_df.columns:
            uniq = sorted(pd.to_numeric(prediction_df["predicted_csat"], errors="coerce").dropna().unique().tolist())
            rows2.append(["Unique predicted classes in predictions.csv", str(uniq)])

        story.append(info_table(rows2, col_widths=[7 * cm, 7 * cm]))

    story.append(Spacer(1, 16))


def build_test_section(story, test_df: Optional[pd.DataFrame], styles):
    story.append(Paragraph("10. Test / Validation Pipeline Summary (test.py)", styles["HeadingCustom"]))

    paragraphs = [
        "The final test pipeline was updated to recreate the training preprocessing path closely: dataset loading, text and categorical cleaning, datetime feature engineering, numeric feature reconstruction, stratified splitting, and prediction on the recreated test split.",
        "This test pipeline is more reliable than earlier row-level direct tests because it follows the same feature-building logic used during training evaluation.",
    ]
    for p in paragraphs:
        story.append(Paragraph(p, styles["BodyCustom"]))

    if test_df is None or test_df.empty:
        story.append(Paragraph("test_results_v2.csv not found or empty.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    rows = [["Test Artifact Metric", "Value"]]
    rows.append(["Rows in test_results_v2.csv", len(test_df)])
    rows.append(["Contains predicted_csat", short_bool("predicted_csat" in test_df.columns)])
    rows.append(["Contains p1..p5", short_bool(all(c in test_df.columns for c in ["p1", "p2", "p3", "p4", "p5"]))])

    if "predicted_csat" in test_df.columns:
        unique_preds = (
            pd.to_numeric(test_df["predicted_csat"], errors="coerce")
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        unique_preds = sorted(unique_preds)
        rows.append(["Unique predicted classes in test_results_v2.csv", str(unique_preds)])

    if "CSAT Score" in test_df.columns and "predicted_csat" in test_df.columns:
        actual_unique = (
            pd.to_numeric(test_df["CSAT Score"], errors="coerce")
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        rows.append(["Unique actual classes in test_results_v2.csv", str(sorted(actual_unique))])

    story.append(info_table(rows, col_widths=[8 * cm, 6 * cm]))
    story.append(Spacer(1, 10))

    if "predicted_csat" in test_df.columns:
        pred_dist = (
            pd.to_numeric(test_df["predicted_csat"], errors="coerce")
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
        )
        dist_rows = [["Predicted Class", "Count"]]
        for cls, cnt in pred_dist.items():
            dist_rows.append([cls, cnt])

        story.append(Paragraph("Predicted Class Distribution on Recreated Test Split", styles["BodyCustom"]))
        story.append(info_table(dist_rows, col_widths=[7 * cm, 7 * cm]))

    story.append(Spacer(1, 16))


def build_problem_statement_section(story, styles):
    story.append(Paragraph("11. Project Problem Statement", styles["HeadingCustom"]))

    text = [
        "The business problem addressed in this project is the inability of e-commerce support teams to quickly anticipate customer satisfaction outcomes after each service interaction.",
        "Without an early prediction of CSAT score, service leaders cannot proactively identify dissatisfied customers, service breakdowns, weak process areas, or support channels that reduce customer retention.",
        "This project aims to build a multiclass machine learning solution that predicts CSAT scores from 1 to 5 using support interaction data, customer remarks, categorical support attributes, and engineered operational timing features.",
    ]
    for t in text:
        story.append(Paragraph(t, styles["BodyCustom"]))

    story.append(Spacer(1, 16))


def build_business_insights_section(story, report, test_df, styles):
    story.append(Paragraph("12. Business Insights", styles["HeadingCustom"]))

    insights = [
        "Customer satisfaction is not binary. A 1-to-5 multiclass approach gives richer operational intelligence than a single satisfied vs dissatisfied label.",
        "Textual customer remarks and service context together are important for predicting CSAT, which means both operational and sentiment-related information matter.",
        "The model predicts across multiple classes on the recreated test split, indicating that the pipeline can distinguish more than one satisfaction state.",
        "Model performance should be interpreted carefully: moderate accuracy implies that support quality drivers are complex and influenced by overlapping patterns across classes.",
        "Prediction outputs can help operations teams prioritize follow-up actions, identify risky service interactions, and monitor service-quality trends across channels and issue types.",
    ]
    add_bullets(story, insights, styles["BodyCustom"])


def build_client_recommendation_section(story, styles):
    story.append(Paragraph("13. Client Recommendations", styles["HeadingCustom"]))

    recommendations = [
        "Use best_model.keras as the production model because it represents the best checkpointed validation model.",
        "Integrate the prediction pipeline into post-interaction workflows so high-risk or low-CSAT cases can be flagged immediately for recovery action.",
        "Use dataset-aligned categorical dropdowns in any deployed application to reduce out-of-vocabulary values and improve prediction consistency.",
        "Track predicted class distributions regularly and compare them with actual observed CSAT outcomes to monitor drift and retraining needs.",
        "Improve future model versions by reducing noisy identity-based features, enriching sentiment-rich text, and strengthening class-level balance for underperforming classes.",
    ]
    add_bullets(story, recommendations, styles["BodyCustom"])


def build_five_conclusions_section(story, report, test_df, styles):
    story.append(Paragraph("14. Five Important Conclusions", styles["HeadingCustom"]))

    accuracy_text = "N/A"
    if report and "accuracy" in report:
        accuracy_text = format_float(report["accuracy"])

    unique_pred_text = "N/A"
    if test_df is not None and not test_df.empty and "predicted_csat" in test_df.columns:
        unique_pred_text = str(
            sorted(
                pd.to_numeric(test_df["predicted_csat"], errors="coerce")
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            )
        )

    conclusions = [
        f"The project now supports full multiclass CSAT prediction for classes 1 to 5, rather than collapsing the problem into fewer classes.",
        f"The saved evaluation artifacts show a measurable test accuracy of {accuracy_text}, providing a realistic performance benchmark for this dataset.",
        f"The recreated test validation pipeline predicts across these classes: {unique_pred_text}, confirming that the model is not restricted to a single output class.",
        "The finalized deployment model for production use is best_model.keras, while model_saved.keras remains a useful training-state artifact.",
        "For the most reliable business usage, the entire workflow must keep train.py, predict.py, feature_info.json, and the reporting pipeline fully aligned.",
    ]
    add_bullets(story, conclusions, styles["BodyCustom"])


def build_charts_section(story, charts: List[Path], styles):
    story.append(Paragraph("15. EDA Charts Appendix", styles["HeadingCustom"]))

    if not charts:
        story.append(Paragraph("No EDA charts found.", styles["BodyCustom"]))
        story.append(Spacer(1, 12))
        return

    for i, chart in enumerate(charts[:12], 1):
        story.append(Paragraph(f"Chart {i}: {chart.name}", styles["BodyCustom"]))
        try:
            story.append(Image(str(chart), width=14 * cm, height=8 * cm))
        except Exception:
            story.append(Paragraph(f"Unable to render image: {chart.name}", styles["BodyCustom"]))
        story.append(Spacer(1, 8))

    story.append(PageBreak())


# =========================================================
# Main
# =========================================================

def main():
    cfg = Config()

    final_dir = Path("outputs/final_submission")
    ensure_dir(final_dir)

    artifacts = cfg.artifacts_dir
    charts_dir = Path("outputs/eda/charts")

    # Core data
    df = safe_read_csv(cfg.data_path)

    # Training / evaluation artifacts
    history = read_json(artifacts / "train_history.json")
    report = read_json(artifacts / "classification_report.json")
    cm_json = read_json(artifacts / "confusion_matrix.json")
    feature_info = read_json(artifacts / "feature_info.json")

    # Prediction / test artifacts
    prediction_df = safe_read_csv(Path("predictions.csv"))
    test_results_v2_df = safe_read_csv(Path("test_results_v2.csv"))

    # Charts
    charts = list_pngs(charts_dir)

    # Output PDF
    pdf_path = final_dir / "project_submission_report.pdf"

    styles = build_styles()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )

    story = []

    build_title_page(story, styles)
    build_dataset_section(story, df, cfg, styles)
    build_pipeline_section(story, styles)
    build_model_config_section(story, cfg, feature_info, styles)
    build_training_section(story, history, styles)
    build_classification_summary_section(story, report, styles)
    build_per_class_report_section(story, report, styles)
    build_confusion_section(story, cm_json, styles)
    build_artifact_section(story, artifacts, styles)
    build_predict_section(story, feature_info, prediction_df, styles)
    build_test_section(story, test_results_v2_df, styles)
    build_problem_statement_section(story, styles)
    build_business_insights_section(story, report, test_results_v2_df, styles)
    build_client_recommendation_section(story, styles)
    build_five_conclusions_section(story, report, test_results_v2_df, styles)
    build_charts_section(story, charts, styles)

    doc.build(story)

    print("PDF REPORT GENERATED")
    print(pdf_path.resolve())


if __name__ == "__main__":
    main()