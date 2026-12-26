
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "HiSeqV2.gz"


def load_expression_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading TCGA-BRCA dataset...")

    expression = pd.read_csv(
        DATA_PATH,
        sep="\t",
        compression="gzip",
        index_col=0,
        low_memory=False
    )

    expression = expression.apply(pd.to_numeric, errors="coerce")

    print("\nDataset loaded successfully!")
    print("Genes:", expression.shape[0])
    print("Samples:", expression.shape[1])
    print("Missing values:", expression.isna().sum().sum())

    return expression


if __name__ == "__main__":
    data = load_expression_data()
    print("\nFirst 5 genes:")
    print(data.head())
