from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import DEVICE, TRAIN_PATH, TEST_PATH
from experiment_utils import TestDataset, make_cnn


def make_submission(
    checkpoint_path,
    image_size=None,
    *,
    output_path=None,
    transform=None,
    train_dir=TRAIN_PATH,
    test_dir=TEST_PATH,
    sample_path="data/sample_submission.csv",
    device=DEVICE,
    batch_size=64,
    weights_only=True,
):
    """Создаёт CSV Kaggle из чекпоинта и возвращает путь к нему.

    Нужно передать размер, использованный при обучении, если его нет в cfg['image_size'].
    Для обработки с полями передать готовый transform из валидации.
    weights_only=False подходит только для собственных доверенных чекпоинтов.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=weights_only)
    cfg = checkpoint["cfg"]

    if transform is None:
        saved_size = cfg.get("image_size")
        if image_size is None:
            image_size = saved_size
        elif saved_size is not None and image_size != saved_size:
            raise ValueError(f"В чекпоинте указан размер {saved_size}, передан {image_size}")
        if image_size is None:
            raise ValueError("Укажи image_size, который использовался при обучении.")
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    sample = pd.read_csv(sample_path, dtype={"Id": str})
    if list(sample.columns) != ["Id", "Expected"]:
        raise ValueError("В sample_submission.csv ожидаются колонки Id и Expected.")
    if sample["Id"].isna().any() or sample["Id"].duplicated().any():
        raise ValueError("В sample_submission.csv есть пустые или повторяющиеся Id.")

    test_data = TestDataset(test_dir, transform=transform)
    expected_ids = set(sample["Id"])
    actual_ids = set(test_data.image_files)
    if expected_ids != actual_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise ValueError(f"Имена файлов расходятся с шаблоном. Пропущены: {missing}. Лишние: {extra}.")

    class_names = checkpoint.get("class_names")
    if class_names is None:
        class_names = datasets.ImageFolder(train_dir).classes

    model = make_cnn(
        n_classes=len(class_names),
        base_ch=cfg.get("base_ch", 32),
        n_blocks=cfg.get("n_blocks", 3),
        block_layers=cfg.get("block_layers"),
        head_layers=cfg.get("head_layers"),
        dropout_block=cfg.get("dropout_block", 0.0),
        dropout_head=cfg.get("dropout_head", 0.0),
        max_ch=cfg.get("max_ch", 128),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    predictions = {}
    with torch.no_grad():
        for images, filenames in loader:
            indices = model(images.to(device)).argmax(dim=1).cpu().tolist()
            predictions.update(zip(filenames, (class_names[i] for i in indices)))

    submission = sample[["Id"]].copy()
    submission["Expected"] = [predictions[image_id] for image_id in sample["Id"]]

    if output_path is None:
        output_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_submission.csv")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return output_path
