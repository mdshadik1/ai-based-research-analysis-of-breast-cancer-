
import pandas as pd


def analyze_biomarkers(deg):

    print("Starting biomarker analysis...")

    significant = deg[deg["Significant"]].copy()

    upregulated = significant[
        significant["Mean_Expression_Difference"] > 0
    ].sort_values("Adjusted_P_Value")

    downregulated = significant[
        significant["Mean_Expression_Difference"] < 0
    ].sort_values("Adjusted_P_Value")

    top_upregulated = upregulated.head(20)
    top_downregulated = downregulated.head(20)

    print("\nBIOMARKER ANALYSIS SUMMARY")

    print("Total significant genes:", len(significant))
    print("Upregulated genes:", len(upregulated))
    print("Downregulated genes:", len(downregulated))

    print("\nTOP 10 UPREGULATED GENES")
    print(
        top_upregulated[
            ["Gene", "Mean_Expression_Difference", "Adjusted_P_Value"]
        ].head(10).to_string(index=False)
    )

    print("\nTOP 10 DOWNREGULATED GENES")
    print(
        top_downregulated[
            ["Gene", "Mean_Expression_Difference", "Adjusted_P_Value"]
        ].head(10).to_string(index=False)
    )

    return {
        "significant": significant,
        "upregulated": upregulated,
        "downregulated": downregulated,
        "top_upregulated": top_upregulated,
        "top_downregulated": top_downregulated
    }


if __name__ == "__main__":

    from data_loader import load_expression_data
    from preprocessing import preprocess_expression
    from differential_expression import perform_differential_analysis

    raw_data = load_expression_data()
    processed_data = preprocess_expression(raw_data)

    deg = perform_differential_analysis(processed_data)

    biomarkers = analyze_biomarkers(deg)
