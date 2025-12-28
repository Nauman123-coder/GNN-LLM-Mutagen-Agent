# GNN-LLM Mutagenicity Agent

An advanced, hybrid AI framework designed for molecular safety screening. This project cross-validates structural predictions from a **Graph Convolutional Network (GCN)** with high-level clinical reasoning from a **Large Language Model (LLM)** agent.

![Streamlit App Screenshot](img/streamlit-screenshot.png)

## 🧪 Project Overview
In pharmaceutical development, identifying mutagenicity (the potential to damage DNA) is a critical safety step. Standard deep learning models often struggle with "False Negatives" due to limited training datasets or complex structural nuances.

This project implements a dual-validation pipeline:
1. **Structural Analysis (GCN):** A custom-built Graph Neural Network processes the molecular graph (SMILES) to predict mutagenic potential based on learned structural patterns.
2. **Clinical Reasoning (LLM):** A Groq-powered Llama-3.3 agent identifies specific toxicophores (like nitro groups or aromatic amines) and provides medical context to explain or challenge the GNN's output.

---

## 🛠️ Technical Architecture

### Graph Neural Network (GCN)
The model is implemented using **PyTorch Geometric**. It utilizes a graph convolution operation defined as:

$$X' = \hat{D}^{-1/2} \hat{A} \hat{D}^{-1/2} X \Theta$$

* **Input:** SMILES strings converted into molecular graphs.
* **Features:** 7-dimensional node feature vectors (atomic properties).
* **Layers:** Three Graph Convolutional layers followed by Global Mean Pooling and a Dropout layer for regularization.



### Medical AI Agent
The reasoning layer utilizes the **Groq Llama-3.3-70b-versatile** model. 
* **Explainable AI (XAI):** It translates abstract graph predictions into clinical insights.
* **Safety Override:** The agent acts as a "human-in-the-loop" replacement, flagging potent mutagens that simple models might misclassify (e.g., identifying Nitrobenzanthrone as a hazard even when GNN confidence is low).

---

## 🚀 Key Features
* **Hybrid Validation:** Mitigates data bias by combining pattern recognition (GNN) with medical knowledge (LLM).
* **Real-time Inference:** Fast chemical-to-graph processing and sub-second LLM responses via Groq.
* **Interactive UI:** A Streamlit dashboard allowing users to input SMILES strings and receive a full toxicological report.

---

## 📂 File Structure
* `app.py`: The Streamlit interface and integration logic.
* `gcn_model.pt`: Pre-trained weights for the Graph Convolutional Network.
* `img/`: Contains the application screenshot (`streamlit-screenshot.png`).
* `requirements.txt`: List of necessary Python libraries.

---

## 🩺 Clinical Significance
This tool focuses on identifying **Structural Alerts**. By detecting nitro-polycyclic aromatic hydrocarbons (nitro-PAHs) and other reactive intermediates, the system provides a digital alternative to preliminary **Ames Testing** for laboratory screening.



---

**Disclaimer:** *This project is for educational and research purposes only. It is intended to demonstrate the potential of AI in drug discovery and should not be used for clinical diagnosis or regulatory safety decisions.*
