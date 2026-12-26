
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"


def build_research_context(deg, metrics=None, biomarkers=None):

    significant = deg[deg["Significant"]]

    context = f"""
BREAST CANCER RESEARCH RESULTS (TCGA-BRCA)

Total genes analysed: {len(deg)}
Significant genes: {len(significant)}
Upregulated genes: {
    len(biomarkers["upregulated"]) if biomarkers else "Not available"
}
Downregulated genes: {
    len(biomarkers["downregulated"]) if biomarkers else "Not available"
}

TOP UPREGULATED GENES:
"""

    if biomarkers:
        for _, row in biomarkers["top_upregulated"].head(5).iterrows():
            context += (
                f"{row['Gene']}: Expression difference "
                f"{row['Mean_Expression_Difference']:.3f}, "
                f"Adjusted p-value {row['Adjusted_P_Value']:.3e}\n"
            )

        context += "\nTOP DOWNREGULATED GENES:\n"

        for _, row in biomarkers["top_downregulated"].head(5).iterrows():
            context += (
                f"{row['Gene']}: Expression difference "
                f"{row['Mean_Expression_Difference']:.3f}, "
                f"Adjusted p-value {row['Adjusted_P_Value']:.3e}\n"
            )

    if metrics:
        context += "\nMACHINE LEARNING PERFORMANCE:\n"

        for name, value in metrics.items():
            context += f"{name}: {value:.4f}\n"

    return context


def ask_research_chatbot(question, context=""):

    prompt = f"""
You are an AI research assistant for a breast cancer
gene expression analysis project using TCGA-BRCA data.

Answer in simple, clear language.
Prioritize the supplied research results.
Never invent results or claim clinical validation.
Clearly distinguish computational findings from
clinically validated biomarkers.

RESEARCH CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        return response.json().get("response", "No response received.")

    except requests.exceptions.ConnectionError:
        return "Ollama is not running. Please start Ollama."

    except requests.exceptions.Timeout:
        return "The AI response timed out. Please try again."

    except requests.exceptions.RequestException as error:
        return f"Chatbot error: {error}"


if __name__ == "__main__":

    print("Chatbot module loaded successfully!")
