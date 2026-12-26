
import pandas as pd


def preprocess_expression(expression):

    print("Starting preprocessing...")

    # Convert gene identifiers to strings
    expression.index = expression.index.astype(str)

    # Remove duplicate gene identifiers
    expression = expression.groupby(expression.index).mean()

    # Remove genes with zero variance
    expression = expression.loc[
        expression.var(axis=1) > 0
    ]

    # Identify TCGA sample types
    sample_types = {}

    for sample in expression.columns:
        parts = str(sample).split("-")

        if len(parts) >= 4 and len(parts[3]) >= 2:
            sample_types[sample] = parts[3][:2]

    # Select primary tumour and normal samples only
    selected_samples = [
        sample for sample, sample_type in sample_types.items()
        if sample_type in ["01", "11"]
    ]

    expression = expression[selected_samples]

    print("\nPreprocessing completed!")
    print("Genes:", expression.shape[0])
    print("Selected samples:", expression.shape[1])
    print("Tumour samples:", sum(sample_types[s] == "01" for s in selected_samples))
    print("Normal samples:", sum(sample_types[s] == "11" for s in selected_samples))

    return expression


if __name__ == "__main__":
    from data_loader import load_expression_data

    data = load_expression_data()
    processed_data = preprocess_expression(data)

    print("\nProcessed data preview:")
    print(processed_data.head())
