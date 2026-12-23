import os
import random
import shutil

def read_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            yield line.strip()

def generate_train_test_samples(dir:str):
    train_dir = os.path.join(dir, "train")
    test_dir = os.path.join(dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    files = [
        file for file in os.listdir(dir)
        if os.path.isfile(os.path.join(dir, file))
    ]

    random.seed(42)
    random.shuffle(files)

    train_size = int(len(files) * 0.8)

    train_files = files[:train_size]
    test_files = files[train_size:]

    for file in train_files:
        shutil.move(
            os.path.join(dir, file),
            os.path.join(train_dir, file)
        )

    for file in test_files:
        shutil.move(
            os.path.join(dir, file),
            os.path.join(test_dir, file)
        )

    print(f"Train: {len(train_files)}")
    print(f"Test: {len(test_files)}")

if __name__ == '__main__':
    generate_train_test_samples('../data-storage/data/SHREC/Watertight_dataset')
    