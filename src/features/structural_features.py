import logging
from typing import Optional, List

import torch
from rdkit import Chem
from torch_geometric.data import Data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


ATOM_LIST = [
    "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si",
    "Pt", "Au", "Se", "Fe", "Zn", "Mg", "Ca",
    "Unknown",
]


CHIRAL_TAGS = ["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW"]


HYBRIDIZATION_TYPES = ["SP", "SP2", "SP3"]


BOND_TYPES = ["SINGLE", "DOUBLE", "TRIPLE", "AROMATIC"]


def one_hot(val: str, choices: List[str], unknown_token: Optional[str] = None) -> List[int]:
    vec = [0] * len(choices)

    if val not in choices and unknown_token is not None and unknown_token in choices:
        val = unknown_token

    if val in choices:
        vec[choices.index(val)] = 1

    return vec


def smiles_to_graph(smiles: str) -> Optional[Data]:
    if not isinstance(smiles, str) or not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None


        xs = []
        for atom in mol.GetAtoms():
            feat = []


            atom_symbol = atom.GetSymbol()
            feat += one_hot(atom_symbol, ATOM_LIST, unknown_token="Unknown")


            chiral_tag = str(atom.GetChiralTag())
            feat += one_hot(chiral_tag, CHIRAL_TAGS)


            feat.append(1 if atom.GetIsAromatic() else 0)


            hybridization = str(atom.GetHybridization())
            feat += one_hot(hybridization, HYBRIDIZATION_TYPES)


            feat.append(atom.GetFormalCharge())


            feat.append(atom.GetDegree())

            xs.append(feat)

        if len(xs) == 0:
            return None

        x = torch.tensor(xs, dtype=torch.float32)


        edge_idx = []
        edge_attr = []

        for bond in mol.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()


            edge_idx.extend([[u, v], [v, u]])

            bond_type = str(bond.GetBondType())
            ef = one_hot(bond_type, BOND_TYPES)


            ef.append(1 if bond.GetIsConjugated() else 0)


            ef.append(1 if bond.IsInRing() else 0)


            stereo = str(bond.GetStereo())
            ef.append(1 if "Z" in stereo else 0)
            ef.append(1 if "E" in stereo else 0)

            edge_attr.extend([ef, ef])

        if len(edge_idx) == 0:

            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, len(BOND_TYPES) + 4), dtype=torch.float32)
        else:
            edge_index = torch.tensor(edge_idx, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    except Exception as e:
        logger.debug(f"SMILES转换失败 {smiles}: {e}")
        return None


def batch_graphs(graphs: list) -> Data:
    from torch_geometric.data import Batch

    valid_graphs = [g for g in graphs if g is not None]
    if len(valid_graphs) == 0:
        raise ValueError("没有有效的图数据")

    return Batch.from_data_list(valid_graphs)


def get_node_dim() -> int:
    return (
        len(ATOM_LIST) +
        len(CHIRAL_TAGS) +
        1 +
        len(HYBRIDIZATION_TYPES) +
        1 +
        1
    )


def get_edge_dim() -> int:
    return len(BOND_TYPES) + 4
