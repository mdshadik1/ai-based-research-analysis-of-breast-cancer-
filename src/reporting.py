
import pandas as pd
from pathlib import Path
from datetime import datetime


def generate_research_report(deg, metrics, biomarkers):

    print("Generating research report...")

    project_dir = Path(__file__).resolve().parents[1]
    report_dir = project_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "Breast_Cancer_Research_Report.txt"

    significant = deg[deg["Significant"]]

    upregulated = biomarkers["upregulated"]
    downregulated = biomarkers["downregulated"]

    with open(report_path, "w", encoding="utf-8") as file:

        file.write("=" * 65 + "\n")
        file.write("BREAST CANCER GENE EXPRESSION RESEARCH REPORT\n")
        file.write("=" * 65 + "\n\n")

        file.write(
            f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M')}\n\n"
        )

        file.write("1. DATASET SUMMARY\n")
        file.write("-" * 40 + "\n")
        file.write("Dataset: TCGA-BRCA\n")
        file.write("Total genes analysed: " + str(len(deg)) + "\n")
        file.write(
            "Significant genes: " + str(len(significant)) + "\n"
        )

        file.write("\n2. DIFFERENTIAL EXPRESSION ANALYSIS\n")
        file.write("-" * 40 + "\n")
        file.write(
            "Upregulated genes: " + str(len(upregulated)) + "\n"
        )
        file.write(
            "Downregulated genes: " + str(len(downregulated)) + "\n"
        )

        file.write("\n3. TOP UPREGULATED GENES\n")
        file.write("-" * 40 + "\n")
        file.write(
            biomarkers["top_upregulated"].to_string(index=False)
        )

        file.write("\n\n4. TOP DOWNREGULATED GENES\n")
        file.write("-" * 40 + "\n")
        file.write(
            biomarkers["top_downregulated"].to_string(index=False)
        )

        file.write("\n\n5. MACHINE LEARNING PERFORMANCE\n")
        file.write("-" * 40 + "\n")

        for name, value in metrics.items():
            file.write(f"{name}: {value:.4f}\n")

        file.write("\n6. SCIENTIFIC LIMITATIONS\n")
        file.write("-" * 40 + "\n")
        file.write(
            "This is an exploratory computational research project.\n"
            "The classification model is not a clinically validated "
            "diagnostic tool.\n"
            "Candidate biomarkers require independent biological "
            "and clinical validation.\n"
        )

    print("\nResearch report generated successfully!")
    print("Location:", report_path)

    return report_path
