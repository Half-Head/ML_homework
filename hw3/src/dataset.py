import csv
import json
from pathlib import Path
import random

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


def read_ids(filename):
    return [int(value) for value in (filename).read_text().split()]


class SIMPSONDataset(Dataset):
    def __init__(self, image_dir, image_ids, label_by_id, transform):
        self.image_dir = image_dir
        self.image_ids = image_ids
        self.transform = transform
        self.labels = torch.tensor([label_by_id[image_id] for image_id in image_ids], dtype=torch.long)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        with Image.open(self.image_dir / f"{image_id}.jpg") as file:
            image = file.convert("RGB")

        return self.transform(image), self.labels[index]


def channel_statistics(loader):
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_sum_sq = torch.zeros_like(channel_sum)
    pixel_count = 0

    for images, _ in loader:
        images = images.to(torch.float64)
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_sum_sq += images.square().sum(dim=(0, 2, 3))

        batch, _, height, width = images.shape
        pixel_count += batch * height * width

    mean = channel_sum / pixel_count
    variance = channel_sum_sq / pixel_count - mean.square()
    std = variance.clamp_min(1e-12).sqrt()
    return mean.tolist(), std.tolist()


def show_samples(dataset, class_names, mean, std, count=12, seed=42):
    indices = random.Random(seed).sample(
        range(len(dataset)), k=min(count, len(dataset))
    )

    columns = min(4, len(indices))
    rows = (len(indices) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(3 * columns, 3 * rows), squeeze=False
    )

    mean_rgb = torch.tensor(mean).view(3, 1, 1)
    std_rgb = torch.tensor(std).view(3, 1, 1)

    for ax in axes.flat:
        ax.axis("off")

    for ax, index in zip(axes.flat, indices):
        image, label = dataset[index]
        image = (image * std_rgb + mean_rgb).clamp(0, 1)
        ax.imshow(image.permute(1, 2, 0).numpy())

        character = class_names[int(label)].replace("_", " ")
        ax.set_title(f"{character}\nID {dataset.image_ids[index]}")

    fig.tight_layout()
    plt.show()


def make_dataloaders(project_dir=None):
    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[1]
    project_dir = Path(project_dir)
    data_dir = project_dir / "data"
    image_dir = data_dir / "train_pic"

    with (project_dir / "configs" / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)

    with (data_dir / "train_labels.csv").open(encoding="utf-8", newline="") as file:
        class_by_id = {
            int(row["image_id"]): row["class_name"]
            for row in csv.DictReader(file)
        }
    class_names = sorted(set(class_by_id.values()))
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    label_by_id = {
        image_id: class_to_idx[name] for image_id, name in class_by_id.items()
    }

    train_ids = read_ids(data_dir / "train_idx.txt")
    val_ids = read_ids(data_dir / "val_idx.txt")
    batch_size = config["BATCH_SIZE"]

    base_transform = v2.Compose([
        v2.ToImage(),
        v2.Resize(config["IMAGE_SIZE"], antialias=True),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_for_stats = SIMPSONDataset(image_dir, train_ids, label_by_id, base_transform)
    stats_loader = DataLoader(train_for_stats, batch_size=batch_size, shuffle=False)
    mean, std = channel_statistics(stats_loader)

    transform = v2.Compose([base_transform, v2.Normalize(mean=mean, std=std)])
    train_dataset = SIMPSONDataset(image_dir, train_ids, label_by_id, transform)
    val_dataset = SIMPSONDataset(image_dir, val_ids, label_by_id, transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config["SEED"]),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    train_full = SIMPSONDataset(
        image_dir=image_dir,
        image_ids=sorted(label_by_id),
        label_by_id=label_by_id,
        transform=transform,
    )

    return train_loader, val_loader, class_names, mean, std, train_full


@torch.inference_mode()
def make_submission(
    model, test_dir, template_csv, output_csv, class_names, transform, batch_size=64):
    test_dir = Path(test_dir)
    output_csv = Path(output_csv)

    with Path(template_csv).open(encoding="utf-8-sig", newline="") as file:
        image_ids = [row["Id"] for row in csv.DictReader(file)]

    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("В шаблоне должны быть уникальные Id")
    if batch_size < 1:
        raise ValueError("batch_size должен быть больше нуля")

    device = next(model.parameters()).device
    model.eval()
    rows = []

    for start in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[start : start + batch_size]
        images = []

        for image_id in batch_ids:
            with Image.open(test_dir / image_id) as image:
                images.append(transform(image.convert("RGB")))

        logits = model(torch.stack(images).to(device))
        predictions = logits.argmax(dim=1).cpu().tolist()

        for image_id, class_index in zip(batch_ids, predictions):
            rows.append((image_id, class_names[class_index]))

    with output_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Id", "Expected"])
        writer.writerows(rows)

    return output_csv