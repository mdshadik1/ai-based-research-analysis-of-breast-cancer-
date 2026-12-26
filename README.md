🧬 OncoInsight AI

AI-based research analysis of breast cancer gene expression (TCGA-BRCA)

🔗 Live app: https://v67ynbpcfphitwl7vdvgpz.streamlit.app

For research and education only. This is not a clinically validated diagnostic tool.

Features
Research Dashboard: runs the full analysis and shows model metrics, a volcano plot, top genes, PCA, a heatmap and an ROC curve
Gene Analysis: compares a selected gene between tumour and normal samples
Biomarkers: lists the top upregulated and downregulated candidate genes
AI Research Chatbot: answers questions about the results using Llama 3.2 through Ollama (local use only)
Research Reports: generates a downloadable text report
Method
Data: TCGA-BRCA HiSeqV2 gene expression (data/HiSeqV2.gz)
Preprocessing: averages duplicate genes, removes zero-variance genes and keeps primary tumour (01) and normal (11) samples
Differential expression: Mann-Whitney U test with Benjamini-Hochberg correction. A gene is significant if adjusted p < 0.05 and the absolute mean difference is at least 1
Machine learning: Logistic Regression with balanced class weights and a 75/25 split grouped by patient
