import pickle
import logging
from pathlib import Path
from collections import Counter
from tqdm import tqdm
import sys


sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.features.motif_extraction import MotifExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_vocabulary(
    smiles_map_path: Path,
    output_dir: Path,
    min_frequency: int = 5,
    top_k: int = 1000
):
    if not smiles_map_path.exists():
        raise FileNotFoundError(f"{smiles_map_path}")

    logger.info("加载药物 SMILES...")
    with open(smiles_map_path, 'rb') as f:
        smiles_map = pickle.load(f)

    extractor = MotifExtractor()
    motif_counter = Counter()
    drug_motifs_raw = {}

    logger.info("提取 Motifs...")
    for drug_id, smiles in tqdm(smiles_map.items()):
        motifs = extractor.get_motifs(smiles)
        drug_motifs_raw[drug_id] = motifs
        motif_counter.update(motifs)

    logger.info(f"提取到 {len(motif_counter)} 个唯一 Motif")


    most_common = motif_counter.most_common(top_k)
    vocab = {motif: idx + 1 for idx, (motif, count) in enumerate(most_common) if count >= min_frequency}

    logger.info(f"构建词表完成: {len(vocab)} 个高频 Motif (Top {top_k}, Min Freq {min_frequency})")


    drug_motif_ids = {}
    total_coverage = 0
    for drug_id, motifs in drug_motifs_raw.items():
        ids = [vocab[m] for m in motifs if m in vocab]
        drug_motif_ids[drug_id] = ids
        if ids:
            total_coverage += 1

    logger.info(f"Motif 覆盖率: {total_coverage}/{len(smiles_map)} ({total_coverage/len(smiles_map):.2%})")


    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = output_dir / "motif_vocab.pkl"
    with open(vocab_path, 'wb') as f:
        pickle.dump(vocab, f)

    data_path = output_dir / "drug_motif_ids.pkl"
    with open(data_path, 'wb') as f:
        pickle.dump(drug_motif_ids, f)


    report_path = output_dir / "motif_stats.txt"
    with open(report_path, 'w') as f:
        f.write(f"Total Unique Motifs: {len(motif_counter)}\n")
        f.write(f"Vocab Size: {len(vocab)}\n")
        f.write(f"Min Frequency: {min_frequency}\n")
        f.write(f"Coverage: {total_coverage}/{len(smiles_map)}\n")
        f.write("Top 20 Motifs:\n")
        for m, c in most_common[:20]:
            f.write(f"{m}: {c}\n")

    logger.info(f"结果已保存至: {output_dir}")


if __name__ == "__main__":
    build_vocabulary(
        Path("data/processed/drug_smiles_map.pkl"),
        Path("data/processed")
    )
