
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. TOP SIGNIFICANT GENES
# ==========================================

def create_top_genes_chart(deg, top_n=20):

    data = deg[deg["Significant"]].nsmallest(
        top_n, "Adjusted_P_Value"
    )

    fig = px.bar(
        data.sort_values("Mean_Expression_Difference"),
        x="Mean_Expression_Difference",
        y="Gene",
        color="Mean_Expression_Difference",
        color_continuous_scale="RdYlGn",
        orientation="h",
        title=f"Top {top_n} Significant Genes"
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Mean Expression Difference",
        yaxis_title="Gene",
        height=650
    )

    return fig


# ==========================================
# 2. VOLCANO PLOT
# ==========================================

def create_volcano_plot(deg):

    data = deg.copy()

    data["-Log10 Adjusted P"] = -np.log10(
        data["Adjusted_P_Value"].clip(lower=1e-300)
    )

    data["Category"] = data["Significant"].map({
        True: "Significant",
        False: "Not Significant"
    })

    fig = px.scatter(
        data,
        x="Mean_Expression_Difference",
        y="-Log10 Adjusted P",
        color="Category",
        hover_name="Gene",
        title="Differential Gene Expression Volcano Plot",
        color_discrete_map={
            "Significant": "#22C55E",
            "Not Significant": "#94A3B8"
        },
        opacity=0.7
    )

    fig.update_layout(
        template="plotly_dark",
        height=600,
        xaxis_title="Mean Expression Difference",
        yaxis_title="-Log10 Adjusted P-value"
    )

    return fig


# ==========================================
# 3. GENE EXPRESSION COMPARISON
# ==========================================

def create_expression_comparison(expression, gene):

    if gene not in expression.index:
        raise ValueError(f"Gene not found: {gene}")

    records = []

    for sample in expression.columns:

        sample_type = sample.split("-")[3][:2]

        if sample_type not in ["01", "11"]:
            continue

        records.append({
            "Sample": sample,
            "Expression": expression.loc[gene, sample],
            "Sample Type": (
                "Tumour" if sample_type == "01" else "Normal"
            )
        })

    data = pd.DataFrame(records)

    fig = px.box(
        data,
        x="Sample Type",
        y="Expression",
        color="Sample Type",
        points="outliers",
        color_discrete_map={
            "Tumour": "#F87171",
            "Normal": "#34D399"
        },
        title=f"{gene} Expression: Tumour vs Normal"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    return fig


# ==========================================
# 4. CONFUSION MATRIX
# ==========================================

def create_confusion_matrix_chart(matrix):

    fig = px.imshow(
        matrix,
        text_auto=True,
        x=["Predicted Normal", "Predicted Tumour"],
        y=["Actual Normal", "Actual Tumour"],
        color_continuous_scale="Teal",
        title="ML Model Confusion Matrix"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    return fig


# ==========================================
# 5. PCA PLOT
# ==========================================

def create_pca_plot(expression):

    X = expression.T

    # Standardize gene expression values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA dimensionality reduction
    pca = PCA(
        n_components=2,
        random_state=42
    )

    components = pca.fit_transform(X_scaled)

    # Identify tumour and normal samples
    sample_types = [
        "Tumour" if sample.split("-")[3][:2] == "01"
        else "Normal"
        for sample in expression.columns
    ]

    data = pd.DataFrame({
        "PC1": components[:, 0],
        "PC2": components[:, 1],
        "Sample Type": sample_types,
        "Sample": expression.columns
    })

    variance = pca.explained_variance_ratio_ * 100

    fig = px.scatter(
        data,
        x="PC1",
        y="PC2",
        color="Sample Type",
        hover_name="Sample",
        color_discrete_map={
            "Tumour": "#F87171",
            "Normal": "#34D399"
        },
        title="PCA: Tumour vs Normal Samples"
    )

    fig.update_traces(
        marker=dict(size=8, opacity=0.75)
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        xaxis_title=f"PC1 ({variance[0]:.2f}% variance)",
        yaxis_title=f"PC2 ({variance[1]:.2f}% variance)"
    )

    return fig


# ==========================================
# 6. GENE EXPRESSION HEATMAP
# ==========================================

def create_gene_expression_heatmap(expression, deg, top_n=30):

    # Select top significant genes
    top_genes = deg[
        deg["Significant"]
    ].nsmallest(
        top_n, "Adjusted_P_Value"
    )["Gene"].tolist()

    # Select a manageable number of samples
    tumour_samples = [
        s for s in expression.columns
        if s.split("-")[3][:2] == "01"
    ]

    normal_samples = [
        s for s in expression.columns
        if s.split("-")[3][:2] == "11"
    ]

    # Select up to 30 samples from each group
    selected_samples = (
        tumour_samples[:30] + normal_samples[:30]
    )

    heatmap_data = expression.loc[
        top_genes, selected_samples
    ]

    # Standardize each gene across selected samples
    row_means = heatmap_data.mean(axis=1)
    row_stds = heatmap_data.std(axis=1).replace(0, 1)

    scaled_data = heatmap_data.sub(
        row_means, axis=0
    ).div(
        row_stds, axis=0
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=scaled_data.values,
            x=scaled_data.columns,
            y=scaled_data.index,
            colorscale="RdBu_r",
            zmid=0,
            colorbar=dict(title="Z-score")
        )
    )

    fig.update_layout(
        template="plotly_dark",
        title=f"Top {len(top_genes)} Significant Genes Heatmap",
        xaxis_title="Samples",
        yaxis_title="Genes",
        height=850
    )

    return fig


# ==========================================
# 7. ROC CURVE
# ==========================================

def create_roc_curve(model, expression):

    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import roc_curve, roc_auc_score

    samples = expression.columns

    labels = []
    patient_ids = []

    for sample in samples:

        parts = sample.split("-")

        labels.append(
            1 if parts[3][:2] == "01" else 0
        )

        patient_ids.append("-".join(parts[:3]))

    X = expression.T
    y = np.array(labels)
    groups = np.array(patient_ids)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    probabilities = model.predict_proba(
        X.iloc[test_idx]
    )[:, 1]

    y_test = y[test_idx]

    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )

    auc_value = roc_auc_score(
        y_test, probabilities
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC Curve (AUC = {auc_value:.4f})",
            line=dict(color="#34D399", width=3)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(dash="dash", color="gray")
        )
    )

    fig.update_layout(
        template="plotly_dark",
        title="Receiver Operating Characteristic Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=550
    )

    return fig
