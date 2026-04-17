import logging
from typing import List, Optional

from rdkit import Chem
from rdkit.Chem import BRICS

logger = logging.getLogger(__name__)


class MotifExtractor:

    def __init__(self, min_fragment_size: int = 1):
        self.min_fragment_size = min_fragment_size

    def get_motifs(self, smiles: str) -> List[str]:
        if not smiles or not isinstance(smiles, str):
            return []

        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return []


            broken_mol = BRICS.BreakBRICSBonds(mol)
            fragments = Chem.GetMolFrags(broken_mol, asMols=True)

            motif_smiles_list = []
            for frag in fragments:


                clean_frag = self._remove_dummy_atoms(frag)
                if clean_frag and clean_frag.GetNumAtoms() >= self.min_fragment_size:

                    s = Chem.MolToSmiles(clean_frag, isomericSmiles=False)
                    if s:
                        motif_smiles_list.append(s)


            if not motif_smiles_list:
                s = Chem.MolToSmiles(mol, isomericSmiles=False)
                motif_smiles_list.append(s)

            return sorted(list(set(motif_smiles_list)))

        except Exception as e:
            logger.debug(f"Motif extraction failed for {smiles}: {e}")
            return []

    def _remove_dummy_atoms(self, mol: Chem.Mol) -> Optional[Chem.Mol]:
        try:

            dummy_indices = [
                a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0
            ]

            if not dummy_indices:
                return mol


            ed = Chem.EditableMol(mol)

            for idx in sorted(dummy_indices, reverse=True):
                ed.RemoveAtom(idx)

            new_mol = ed.GetMol()

            Chem.SanitizeMol(new_mol)
            return new_mol
        except Exception:
            return None
