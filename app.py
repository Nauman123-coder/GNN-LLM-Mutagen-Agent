# import streamlit as st
# import torch
# import torch.nn as nn
# from torch_geometric.nn import global_mean_pool
# from torch_geometric.data import Data
# from rdkit import Chem
# import math

# # --- 1. ARCHITECTURE ---
# class GCNConv(torch.nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super(GCNConv, self).__init__()
#         self.theta = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
#         stdv = 1. / math.sqrt(out_channels)
#         self.theta.data.uniform_(-stdv, stdv)
    
#     def forward(self, x, edge_index):
#         num_nodes = x.size(0)
#         adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float)
#         adj[edge_index[0], edge_index[1]] = 1.0
#         adj_hat = adj + torch.eye(num_nodes)
#         degree = adj_hat.sum(dim=1)
#         D_hat_inv_sqrt = torch.diag(torch.pow(degree, -0.5))
#         ret = torch.mm(D_hat_inv_sqrt, adj_hat)
#         ret = torch.mm(ret, D_hat_inv_sqrt)
#         ret = torch.mm(ret, x)
#         ret = torch.mm(ret, self.theta)
#         return ret

# class GCN(torch.nn.Module):
#     def __init__(self):
#         super(GCN, self).__init__()
#         self.conv1 = GCNConv(7, 64)
#         self.relu1 = nn.ReLU()
#         self.conv2 = GCNConv(64, 64)
#         self.relu2 = nn.ReLU()
#         self.conv3 = GCNConv(64, 64)
#         self.dropout = nn.Dropout(0.5)
#         self.linear = nn.Linear(64, 2)

#     def forward(self, x, edge_index, batch):
#         x = self.conv1(x, edge_index)
#         x = self.relu1(x)
#         x = self.conv2(x, edge_index)
#         x = self.relu2(x)
#         x = self.conv3(x, edge_index)
#         x = global_mean_pool(x, batch)
#         x = self.dropout(x)
#         return self.linear(x)

# # --- 2. DATA UTILS ---
# def smiles_to_graph(smiles):
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None: return None
#     nodes = []
#     for atom in mol.GetAtoms():
#         feat = [0] * 7
#         atomic_num = atom.GetAtomicNum()
#         feat[atomic_num % 7] = 1 
#         nodes.append(feat)
#     x = torch.tensor(nodes, dtype=torch.float)
#     edges = []
#     for bond in mol.GetBonds():
#         i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
#         edges.extend([(i, j), (j, i)])
#     edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
#     return Data(x=x, edge_index=edge_index)

# # --- 3. STREAMLIT APP ---
# st.title("🛡️ Medical AI: Mutagenicity Predictor")
# st.write("Predicting DNA-damage potential of molecules via GNN.")

# @st.cache_resource
# def load_model():
#     m = GCN()
#     m.load_state_dict(torch.load("gcn_model.pt", map_location='cpu'))
#     m.eval()
#     return m

# smiles = st.text_input("Enter SMILES:", "CC(=O)OC1=CC=CC=C1C(=O)O")

# if st.button("Analyze"):
#     data = smiles_to_graph(smiles)
#     if data:
#         model = load_model()
#         batch = torch.zeros(data.x.shape[0], dtype=torch.long)
#         out = model(data.x, data.edge_index, batch)
#         prob = torch.softmax(out, dim=1)[0]
#         label = "MUTAGENIC" if torch.argmax(prob) == 1 else "SAFE"
        
#         if label == "MUTAGENIC":
#             st.error(f"Prediction: {label} ({prob[1]:.2%})")
#         else:
#             st.success(f"Prediction: {label} ({prob[0]:.2%})")
#     else:
#         st.warning("Invalid SMILES format.")



import streamlit as st
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data
from rdkit import Chem
from groq import Groq
import math

# --- 1. MODEL ARCHITECTURE (Same as your training) ---
class GCNConv(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCNConv, self).__init__()
        self.theta = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        stdv = 1. / math.sqrt(out_channels)
        self.theta.data.uniform_(-stdv, stdv)
    
    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float)
        adj[edge_index[0], edge_index[1]] = 1.0
        adj_hat = adj + torch.eye(num_nodes)
        degree = adj_hat.sum(dim=1)
        D_hat_inv_sqrt = torch.diag(torch.pow(degree, -0.5))
        ret = torch.mm(D_hat_inv_sqrt, adj_hat)
        ret = torch.mm(ret, D_hat_inv_sqrt)
        ret = torch.mm(ret, x)
        ret = torch.mm(ret, self.theta)
        return ret

class GCN(torch.nn.Module):
    def __init__(self):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(7, 64)
        self.relu1 = nn.ReLU()
        self.conv2 = GCNConv(64, 64)
        self.relu2 = nn.ReLU()
        self.conv3 = GCNConv(64, 64)
        self.dropout = nn.Dropout(0.5)
        self.linear = nn.Linear(64, 2)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = self.relu1(x)
        x = self.conv2(x, edge_index)
        x = self.relu2(x)
        x = self.conv3(x, edge_index)
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        return self.linear(x)

# --- 2. UTILS ---
def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return None
    nodes = [[1 if (atom.GetAtomicNum() % 7) == i else 0 for i in range(7)] for atom in mol.GetAtoms()]
    x = torch.tensor(nodes, dtype=torch.float)
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(i, j), (j, i)])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)

# --- 3. GROQ AGENT FUNCTION ---
def get_medical_insight(api_key, smiles, prediction, confidence):
    client = Groq(api_key='your-api-key-here')
    prompt = f"""
    Mulecule SMILES: {smiles}
    GNN Mutagenicity Prediction: {prediction} (Confidence: {confidence:.2f}%)
    
    Act as a clinical toxicologist. Provide a brief medical analysis:
    1. Identify the molecule's common name.
    2. Explain the structural alerts (like Nitro or Amino groups) present.
    3. Discuss clinical relevance regarding DNA damage.
    """
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    return completion.choices[0].message.content

# --- 4. STREAMLIT UI ---
st.set_page_config(page_title="Med-AI Predictor", page_icon="🧪")
st.title("🛡️ Medical AI: GNN Mutagenicity Agent")

with st.sidebar:
    st.header("Configuration")
    groq_key = st.text_input("Enter Groq API Key:", type="password")
    st.info("Your GNN model will predict mutagenicity, then Llama-3.3 will explain the clinical context.")

smiles_input = st.text_input("Enter SMILES String:", "O=[N+]([O-])C1=CC2=C(C=C1)C3=CC=CC=C3C2")

if st.button("Run Full Analysis"):
    if not groq_key:
        st.warning("Please enter your Groq API key in the sidebar.")
    else:
        # Step 1: GNN Prediction
        data = smiles_to_graph(smiles_input)
        if data:
            model = GCN()
            model.load_state_dict(torch.load("gcn_model.pt", map_location='cpu'))
            model.eval()
            
            batch = torch.zeros(data.x.shape[0], dtype=torch.long)
            out = model(data.x, data.edge_index, batch)
            prob = torch.softmax(out, dim=1)[0]
            label = "MUTAGENIC" if torch.argmax(prob) == 1 else "SAFE"
            conf = float(prob[torch.argmax(prob)] * 100)
            
            # Display results
            st.divider()
            col1, col2 = st.columns(2)
            col1.metric("GNN Prediction", label)
            col2.metric("Confidence", f"{conf:.2f}%")
            
            # Step 2: Groq Medical Agent
            st.subheader("👨‍⚕️ Medical AI Consultation")
            with st.spinner("Llama-3.3 is analyzing chemical structure..."):
                try:
                    insights = get_medical_insight(groq_key, smiles_input, label, conf)
                    st.markdown(insights)
                except Exception as e:
                    st.error(f"Groq API Error: {e}")
        else:
            st.error("Invalid SMILES string.")