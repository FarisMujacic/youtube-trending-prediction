"""Run the frozen final evaluation once and write reproducible aggregate artifacts."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, TARGET_COLUMN
from src.final_evaluation import *
from src.freezing import load_frozen

METRICS = PROJECT_ROOT / "results" / "metrics" / "final"
FIGURES = PROJECT_ROOT / "results" / "figures" / "final"

def save_figure(name):
    plt.tight_layout(); plt.savefig(FIGURES/name, dpi=220, bbox_inches="tight"); plt.close()

def main():
    METRICS.mkdir(parents=True, exist_ok=True); FIGURES.mkdir(parents=True, exist_ok=True)
    config = load_frozen()
    rows = load_partitioned_rows(PROCESSED_DATA_DIR/"modeling_dataset.csv", INTERIM_DATA_DIR/"split_definition.csv")
    results, matrices, fitted, scores = evaluate_frozen(rows, config)
    comparison = paired_comparison(results); val_test = validation_vs_test(results, config)
    test = rows.loc[rows.split.eq("test")]
    roc, pr = curve_tables(test, scores)
    coefficients = logistic_coefficients(fitted, config)
    importance = permutation_table(fitted, rows, config)
    errors = error_summary(rows, config, scores)
    outputs = {"final_test_results.csv":results, "final_confusion_matrices.csv":matrices,
        "final_experiment_ab_comparison.csv":comparison, "validation_vs_test_comparison.csv":val_test,
        "logistic_regression_coefficients.csv":coefficients, "permutation_importance.csv":importance,
        "error_analysis_summary.csv":errors, "roc_curve_points.csv":roc, "precision_recall_curve_points.csv":pr}
    for name, table in outputs.items(): table.to_csv(METRICS/name, index=False)
    write_json(METRICS/"final_evaluation_metadata.json", metadata(rows, config))
    sns.set_theme(style="whitegrid", context="paper")
    palette = sns.color_palette("colorblind", n_colors=7)
    plt.figure(figsize=(7,5))
    for (name,g), color in zip(roc.groupby("model", sort=False), palette): plt.plot(g.fpr,g.tpr,label=name,color=color)
    plt.plot([0,1],[0,1],"--",color="grey"); plt.xlabel("False-positive rate"); plt.ylabel("True-positive rate"); plt.legend(fontsize=7); save_figure("combined_roc_curves.png")
    plt.figure(figsize=(7,5))
    for (name,g), color in zip(pr.groupby("model", sort=False), palette): plt.plot(g.recall,g.precision,label=name,color=color)
    plt.axhline(test[TARGET_COLUMN].mean(),ls="--",color="grey",label="Prevalence"); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=7); save_figure("precision_recall_curves.png")
    for metric in ("balanced_accuracy","f1","average_precision"):
        plt.figure(figsize=(8,4)); order=results.sort_values(metric).model
        sns.barplot(data=results,x=metric,y="model",order=order,color="#4472C4"); plt.xlim(0,1); save_figure(f"final_{metric}_comparison.png")
    long = comparison.melt(id_vars="family", value_vars=["B_minus_A_balanced_accuracy","B_minus_A_f1","B_minus_A_average_precision"], var_name="metric",value_name="B minus A")
    plt.figure(figsize=(7,4)); sns.barplot(data=long,x="family",y="B minus A",hue="metric"); plt.axhline(0,color="black",lw=.8); plt.xticks(rotation=15); save_figure("experiment_ab_comparison.png")
    piv=val_test.loc[val_test.metric.isin(["balanced_accuracy","f1","average_precision"])].melt(id_vars=["model","metric"],value_vars=["validation","test"],var_name="partition",value_name="score")
    plt.figure(figsize=(10,5)); sns.pointplot(data=piv,x="model",y="score",hue="partition",dodge=.25); plt.xticks(rotation=35,ha="right"); save_figure("validation_vs_test.png")
    fig, axes=plt.subplots(2,4,figsize=(12,6)); axes=axes.ravel()
    for ax,(name,g) in zip(axes,matrices.groupby("model",sort=False)):
        table=g.pivot(index="actual",columns="predicted",values="count").reindex(index=[0,1],columns=[0,1]); sns.heatmap(table,annot=True,fmt="d",cbar=False,ax=ax,cmap="Blues"); ax.set_title(name,fontsize=8)
    axes[-1].axis("off"); fig.tight_layout(); fig.savefig(FIGURES/"confusion_matrices.png",dpi=220,bbox_inches="tight"); plt.close(fig)
    top=coefficients.groupby("model").head(12)
    g=sns.catplot(data=top,x="coefficient",y="feature",col="model",kind="bar",sharey=False,height=5,aspect=.9); g.set_titles("{col_name}"); g.figure.savefig(FIGURES/"logistic_coefficients.png",dpi=220,bbox_inches="tight"); plt.close(g.figure)
    for family in ("Random Forest","Gradient Boosting"):
        top=importance.loc[importance.model.str.startswith(family)].groupby("model").head(10)
        g=sns.catplot(data=top,x="importance_mean",y="feature",col="model",kind="bar",sharey=False,height=5,aspect=.9); g.set_titles("{col_name}"); g.figure.savefig(FIGURES/f"{family.lower().replace(' ','_')}_importance.png",dpi=220,bbox_inches="tight"); plt.close(g.figure)
    overall=errors.loc[errors.dimension.eq("overall")].melt(id_vars="model",value_vars=["false_positive","false_negative"],var_name="error",value_name="count")
    plt.figure(figsize=(8,4)); sns.barplot(data=overall,x="model",y="count",hue="error"); plt.xticks(rotation=35,ha="right"); save_figure("error_analysis.png")
    print(results.to_string(index=False)); print("\nB minus A\n",comparison.to_string(index=False))

if __name__ == "__main__": main()
