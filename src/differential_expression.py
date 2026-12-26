
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from pathlib import Path

from data_loader import load_expression_data
from preprocessing import preprocess_expression


def perform_differential_analysis(expression):

    print("Starting differential gene expression analysis...")

    tumour_samples = [
        s for s in expression.columns if s.split("-")[3][:2] == "01"
    ]

    normal_samples = [
        s for s in expression.columns if s.split("-")[3][:2] == "11"
    ]

    results = []

    for gene in expression.index:

        tumour = expression.loc[gene, tumour_samples].values
        normal = expression.loc[gene, normal_samples].values

        mean_tumour = np.mean(tumour)
        mean_normal = np.mean(normal)

        statistic, p_value = mannwhitneyu(
            tumour, normal, alternative="two-sided"
        )

        results.append({
            "Gene": gene,
            "Mean_Tumour": mean_tumour,
            "Mean_Normal": mean_normal,
            "Mean_Expression_Difference": mean_tumour - mean_normal,
            "P_Value": p_value
        })

    deg = pd.DataFrame(results)

    deg["Adjusted_P_Value"] = multipletests(
        deg["P_Value"], method="fdr_bh"
    )[1]

    deg["Significant"] = (
        (deg["Adjusted_P_Value"] < 0.05) &
        (deg["Mean_Expression_Difference"].abs() >= 1)
    )

    deg = deg.sort_values("Adjusted_P_Value")

    output_dir = Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "differential_expression_results.csv"
    deg.to_csv(output_file, index=False)

    print("\nAnalysis completed!")
    print("Genes analysed:", len(deg))
    print("Significant genes:", deg["Significant"].sum())
    print("Results saved:", output_file)

    return deg


if __name__ == "__main__":
    raw_data = load_expression_data()
    processed_data = preprocess_expression(raw_data)

    results = perform_differential_analysis(processed_data)

    print("\nTop 10 differentially expressed genes:")
    print(results.head(10).to_string(index=False))
