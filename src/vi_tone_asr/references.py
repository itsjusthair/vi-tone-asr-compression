"""Download the reference text of a split, without the audio."""

from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from vi_tone_asr.records import Reference

COLUMNS = ["filename", "speakerID", "region", "province_name", "text"]


def download(dataset: dict, split: str) -> list[Reference]:
    files = HfFileSystem()
    root = f"datasets/{dataset['id']}@{dataset['revision']}"

    def rows(name: str) -> list[dict]:
        with files.open(name, block_size=2**20) as f:
            return pq.ParquetFile(f).read(columns=COLUMNS).to_pylist()

    names = sorted(files.glob(f"{root}/{dataset['data_files'][split]}"))
    with ThreadPoolExecutor(6) as pool:
        return [
            Reference(
                utt_id=row["filename"].removesuffix(".wav"),
                speaker_id=row["speakerID"],
                region=row["region"],
                province=row["province_name"],
                text=row["text"],
            )
            for part in pool.map(rows, names)
            for row in part
        ]
