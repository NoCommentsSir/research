import kagglehub, os, io
import requests
import zipfile
from pathlib import Path

def load_kaggle_dataset_from_src(dataset:str, dir:str):
    if os.path.exists(dir) and os.listdir(dir):
        print("Dataset currently exists!")
    else :
        path = kagglehub.dataset_download(dataset, output_dir=dir)
        print("Path to dataset files:", path)

def load_http_dataset(url: str, dir: str):
    if os.path.exists(dir) and os.listdir(dir):
        print("Dataset currently exists!")
        return

    data_dir = os.path.join(dir, "dataset.zip")

    with requests.get(url, stream=True) as response:
        response.raise_for_status()

        with open(data_dir, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                file.write(chunk)

    with zipfile.ZipFile(data_dir, "r") as zip_ref:
        zip_ref.extractall(dir)

    os.remove(data_dir)

    print("Path to dataset files:", dir)
    
if __name__ == "__main__":
    dr = Path("../data-storage/data/ABC") / Path('10k/test/2048')
    print(len(os.listdir(dr)))
