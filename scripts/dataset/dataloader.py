import torch
import pathlib
import random
from tqdm import tqdm
from torch.utils.data import Dataset

from .model import Model
from ..geometry.neighbors import get_edge_features, get_points_neiborhood


def get_cache_dir(root_dir: pathlib.Path, split: str, file: pathlib.Path):
    relative_path = file.relative_to(root_dir)
    parts = relative_path.parts

    split_idx = parts.index(split)
    category = parts[:split_idx]

    cache_dir = root_dir / "_cache" / split

    if category:
        cache_dir = cache_dir.joinpath(*category)

    return cache_dir


def preload_data(
    root_dir:str,
    split:str,
    points_cnt:int,
    variants:int,
    pattern:str
):
    root_dir = pathlib.Path(root_dir)

    files = sorted(
        file
        for file in root_dir.glob(pattern)
        if file.is_file() and file.suffix.lower() in ('.obj', '.off')
    )

    for file in tqdm(files):

        cache_dir = get_cache_dir(
            root_dir,
            split,
            file
        )

        cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for variant in range(variants):
            cache_file = cache_dir / f"{file.stem}_{variant}.pt"

            model = Model(str(file))
            model.get_point_cloud(points_cnt)

            torch.save(
                {
                    "points": model.point_cloud.cpu(),
                    "normals": model.normals.cpu(),
                    "path": str(file),
                },
                cache_file
            )


class ModelData:

    def __init__(
        self,
        root_dir:str,
        split:str,
        points_cnt:int,
        k_neighbors:int,
        variants:int,
        pattern:str
    ):
        self.root_dir = pathlib.Path(root_dir)
        self.split = split
        self.points_cnt = points_cnt
        self.k_neighbors = k_neighbors
        self.files = sorted(
            file
            for file in self.root_dir.glob(pattern)
            if file.is_file() and file.suffix.lower() in ('.obj', '.off')
        )
        self.variants = variants

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        file = self.files[i]

        variant = random.randrange(self.variants)

        cache_dir = get_cache_dir(
            self.root_dir,
            self.split,
            file
        )

        cache_file = cache_dir / f"{file.stem}_{variant}.pt"

        data = torch.load(
            cache_file,
            weights_only=True
        )

        points = data['points']
        normals = data['normals']

        edges = get_points_neiborhood(
            points,
            self.k_neighbors
        )

        edge_features = get_edge_features(
            points,
            edges
        )

        return {
            "points": points,
            "normals": normals,
            "edges": edges,
            "edge_features": edge_features,
            "path": str(file),
        }
        
if __name__ == '__main__':
    split = 'test'
    resolution=2048
    #pattern = f"*/{split}/*.off" #ModelNet
    #pattern = f"{split}/*.off" #SHREC
    pattern = f"{split}/{resolution}/*" #ABC
    preload_data(
        root_dir="../data-storage/data/ABC/10k",
        split=split,
        points_cnt=2000,
        variants=3,
        pattern=pattern
    )