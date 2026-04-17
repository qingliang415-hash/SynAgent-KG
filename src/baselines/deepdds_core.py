from __future__ import annotations

from typing import Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, global_max_pool

# DeepDDS paper: graph attention network for drug molecular graphs + gene expression MLP
# This implementation keeps that core design while remaining compatible with this project.

ALLOWED_ATOMS: List[str] = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca",
    "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn",
    "Ag", "Pd", "Co", "Se", "Ti", "Zn", "Li", "Ge", "Cu", "Au", "Ni",
    "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown",
]


def one_of_k_encoding(value, allowable_set: Iterable):
    allowable = list(allowable_set)
    if value not in allowable:
        value = allowable[-1]
    return [value == x for x in allowable]


def smiles_to_pyg_graph(smiles: str) -> Data:
    """Convert a SMILES string into a PyG Data graph.

    This matches the usual DeepDDS setup: atom-centric graph with graph attention over
    molecular topology. Edge attributes are retained for compatibility, though the model
    core below uses GAT on edge_index only to stay close to the original paper design.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles("C")

    atom_features = []
    for atom in mol.GetAtoms():
        feat = []
        feat += one_of_k_encoding(atom.GetSymbol(), ALLOWED_ATOMS)
        feat += one_of_k_encoding(atom.GetDegree(), list(range(11)))
        feat += one_of_k_encoding(atom.GetImplicitValence(), list(range(7)))
        feat += one_of_k_encoding(
            str(atom.GetHybridization()),
            ["SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER"],
        )
        feat += [1 if atom.GetIsAromatic() else 0]
        atom_features.append(feat)

    x = torch.tensor(atom_features, dtype=torch.float32)

    edges = []
    edge_attrs = []
    bond_types = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        feat = []
        feat += one_of_k_encoding(str(bond.GetBondType()), bond_types)
        feat += [1 if bond.GetIsConjugated() else 0]
        feat += [1 if bond.IsInRing() else 0]
        stereo = str(bond.GetStereo())
        feat += [1 if "Z" in stereo else 0]
        feat += [1 if "E" in stereo else 0]

        edges.append([i, j])
        edge_attrs.append(feat)
        edges.append([j, i])
        edge_attrs.append(feat)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 8), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def batch_graphs(graphs: List[Data]) -> Batch:
    return Batch.from_data_list(graphs)


class DeepDDS_PyG(nn.Module):
    """DeepDDS-style model.

    Original paper summary: graph neural network with attention mechanism for drug
    structures, gene expression features for the cell line, then fusion through an MLP.
    We therefore use stacked GATConv layers for drugs and an MLP for cell features.
    """

    def __init__(
        self,
        atom_feature_dim: int,
        cell_line_dim: int,
        gnn_hidden_dim: int = 256,
        gnn_num_layers: int = 3,
        cell_mlp_dim: int = 256,
        fc_hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        heads: int = 4,
    ):
        super().__init__()
        if fc_hidden_dims is None:
            fc_hidden_dims = [1024, 512, 128]

        self.dropout_rate = float(dropout)
        self.heads = int(heads)

        self.gnn_layers = nn.ModuleList()
        in_dim = atom_feature_dim
        for _ in range(max(1, gnn_num_layers)):
            self.gnn_layers.append(
                GATConv(
                    in_channels=in_dim,
                    out_channels=gnn_hidden_dim,
                    heads=self.heads,
                    concat=False,
                    dropout=self.dropout_rate,
                )
            )
            in_dim = gnn_hidden_dim

        self.cell_mlp = nn.Sequential(
            nn.Linear(cell_line_dim, cell_mlp_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
        )

        fusion_input_dim = gnn_hidden_dim * 2 + cell_mlp_dim
        layers: list[nn.Module] = []
        current = fusion_input_dim
        for h in fc_hidden_dims:
            layers += [nn.Linear(current, h), nn.ReLU(), nn.Dropout(self.dropout_rate)]
            current = h
        layers.append(nn.Linear(current, 1))
        self.head = nn.Sequential(*layers)

    def forward_one_drug(self, x, edge_index, batch):
        for conv in self.gnn_layers:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
        return global_max_pool(x, batch)

    def forward(
        self,
        mol1_x,
        mol1_edge_index,
        mol1_edge_attr,
        mol1_batch,
        mol2_x,
        mol2_edge_index,
        mol2_edge_attr,
        mol2_batch,
        cell_feat,
    ):
        del mol1_edge_attr, mol2_edge_attr  # kept in signature for compatibility

        drug1_emb = self.forward_one_drug(mol1_x, mol1_edge_index, mol1_batch)
        drug2_emb = self.forward_one_drug(mol2_x, mol2_edge_index, mol2_batch)
        cell_emb = self.cell_mlp(cell_feat)

        features = torch.cat([drug1_emb, drug2_emb, cell_emb], dim=1)
        return self.head(features)
