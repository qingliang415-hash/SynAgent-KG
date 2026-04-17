import requests
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# DrugComb v1.5 Zenodo DOI
ZENODO_URL = "https://zenodo.org/record/4789936/files/summary_v_1_5.csv?download=1"
DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"


def download_file(url: str, output_path: Path, chunk_size: int = 8192) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, stream=True)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(output_path, 'wb') as f, tqdm(
        desc=output_path.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))


def main():
    logger.info("开始下载DrugComb v1.5数据集...")
    output_path = DATA_DIR / "summary_v_1_5.csv"

    if output_path.exists():
        logger.info(f"文件已存在: {output_path}")
        return

    try:
        download_file(ZENODO_URL, output_path)
        logger.info(f"下载完成: {output_path}")
    except Exception as e:
        logger.error(f"下载失败: {e}")
        raise


if __name__ == "__main__":
    main()
