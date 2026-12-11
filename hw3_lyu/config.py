import torch_directml
from pathlib import Path

DEVICE = torch_directml.device()
SEED = 42
TRAIN_PATH = Path("data/train/train")
TEST_PATH = Path("data/test/testset")
BATCH_SIZE = 64