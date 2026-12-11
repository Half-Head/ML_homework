import csv
import json
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


def read_ids(filename):
    return [int(value) for value in (filename).read_text().split()]


class SIMPSONDataset(Dataset):
    def __init__(self, image_dir, image_ids, label_by_id, transform):
        self.image_dir = Path(image_dir)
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


class AugmentedSimpsonDataset(SIMPSONDataset):
    """Keep the original and a fixed set of sampled recipes per input image."""

    def __init__(self, dataset, image_size, *, seed=42, augmentations_per_image=5):
        base_transform, self.normalize = dataset.transform.transforms
        variants = self._make_variants(image_size, self.normalize.mean)
        self.variant_names = tuple(variants)
        self.variants = tuple(variants.values())
        if not 0 <= augmentations_per_image < len(self.variants):
            raise ValueError("Число аугментаций должно быть от 0 до числа доступных рецептов.")
        self.variants_per_image = 1 + augmentations_per_image

        augmentation_indices = range(1, len(self.variants))
        self.variant_indices = []
        image_ids = []
        for image_id in dataset.image_ids:
            rng = random.Random(f"{seed}:{image_id}")
            selected = rng.sample(augmentation_indices, k=self.variants_per_image - 1)
            self.variant_indices.extend((0, *selected))
            image_ids.extend([image_id] * self.variants_per_image)

        label_by_id = dict(zip(dataset.image_ids, dataset.labels.tolist(), strict=True))
        super().__init__(dataset.image_dir, image_ids, label_by_id, base_transform)

    @staticmethod
    def _make_variants(image_size, fill):
        interpolation = v2.InterpolationMode.BILINEAR
        brightness_contrast = v2.ColorJitter(brightness=0.20, contrast=0.20)
        saturation_hue = v2.ColorJitter(saturation=0.20, hue=0.04)
        blur = v2.GaussianBlur(kernel_size=3, sigma=(0.2, 1.0))
        noise = v2.GaussianNoise(sigma=0.03)
        shift = v2.RandomAffine(
            degrees=0, translate=(0.08, 0.08), interpolation=interpolation, fill=fill
        )
        shift_scale = v2.RandomAffine(
            degrees=0, translate=(0.08, 0.08), scale=(0.90, 1.10),
            interpolation=interpolation, fill=fill,
        )
        flip_rotate = v2.Compose([
            v2.RandomHorizontalFlip(p=1.0),
            v2.RandomRotation(degrees=10, interpolation=interpolation, fill=fill),
        ])
        erase = v2.RandomErasing(
            p=1.0, scale=(0.02, 0.08), ratio=(0.5, 2.0), value=fill
        )
        crop = v2.RandomResizedCrop(
            image_size, scale=(0.80, 1.0), ratio=(0.90, 1.10), antialias=True
        )

        return {
            "original": v2.Identity(),
            "brightness_contrast": brightness_contrast,
            "saturation_hue": saturation_hue,
            "blur": blur,
            "noise": noise,
            "brightness_contrast+saturation_hue": v2.Compose([brightness_contrast, saturation_hue]),
            "brightness_contrast+blur": v2.Compose([brightness_contrast, blur]),
            "brightness_contrast+noise": v2.Compose([brightness_contrast, noise]),
            "brightness_contrast+saturation_hue+blur": v2.Compose([brightness_contrast, saturation_hue, blur]),
            "brightness_contrast+saturation_hue+noise": v2.Compose([brightness_contrast, saturation_hue, noise]),
            "shift": shift,
            "shift+scale": shift_scale,
            "flip+rotate": flip_rotate,
            "erase": erase,
            "crop": crop,
            "brightness_contrast+shift+scale": v2.Compose([shift_scale, brightness_contrast]),
            "saturation_hue+crop+blur": v2.Compose([crop, saturation_hue, blur]),
            "saturation_hue+crop+noise": v2.Compose([crop, saturation_hue, noise]),
        }

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        variant = self.variants[self.variant_indices[index]]
        return self.normalize(variant(image)), label


class BIGSimpsonsBLACKDataset(SIMPSONDataset):
    def __init__(self, image_dir, image_ids, label_by_id, canvas_size):
        self.canvas_size = canvas_size
        transform = v2.Compose([
            self.pad_image,
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])
        super().__init__(image_dir, image_ids, label_by_id, transform)

    def pad_image(self, image):
        width, height = image.size
        canvas_width, canvas_height = self.canvas_size
        if width > canvas_width or height > canvas_height:
            raise ValueError(f"Изображение {image.size} больше холста {self.canvas_size}")

        left = (canvas_width - width) // 2
        top = (canvas_height - height) // 2
        canvas = Image.new("RGB", self.canvas_size, color=(0, 0, 0))
        canvas.paste(image, (left, top))
        return canvas


def max_image_size(image_dir, image_ids):
    image_dir = Path(image_dir)
    max_width = max_height = 0
    for image_id in image_ids:
        with Image.open(image_dir / f"{image_id}.jpg") as image:
            width, height = image.size
        max_width = max(max_width, width)
        max_height = max(max_height, height)
    return max_width, max_height


class SimpsonsDatasetAdaptivePad(SIMPSONDataset):
    border_width = 32

    def __init__(self, image_dir, image_ids, label_by_id, mean, std):
        self.resize = v2.Compose([
            v2.ToImage(),
            v2.Resize((96, 96), antialias=True),
            v2.ToPILImage(),
        ])
        transform = v2.Compose([
            self.pad_image,
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ])
        super().__init__(image_dir, image_ids, label_by_id, transform)

    @staticmethod
    def select_frame_color(center):
        pixels = np.asarray(center).reshape(-1, 3)
        hsv = np.asarray(center.convert("HSV"), dtype=np.float32).reshape(-1, 3)
        hue, saturation, value = hsv.T
        hue *= 360 / 255
        saturation /= 255
        value /= 255

        yellow = (hue >= 40) & (hue <= 75) & (saturation >= 0.30) & (value >= 0.35)
        red = ((hue <= 15) | (hue >= 345)) & (saturation >= 0.35) & (value >= 0.35)
        brown = (
            (hue >= 10) & (hue <= 45) & (saturation >= 0.25)
            & (value >= 0.15) & (value < 0.75)
        )

        for mask in (yellow, red, brown):
            if np.count_nonzero(mask) > 10:
                selected_pixels = pixels[mask]
                break
        else:
            _, groups, counts = np.unique(
                pixels // 16, axis=0, return_inverse=True, return_counts=True
            )
            ranked_groups = np.argsort(-counts, kind="stable")
            group = ranked_groups[1] if ranked_groups.size > 1 else ranked_groups[0]
            selected_pixels = pixels[groups == group]

        return tuple(int(channel) for channel in np.rint(selected_pixels.mean(axis=0)))

    def pad_image(self, image):
        resized = self.resize(image)
        center = resized.crop((36, 36, 60, 60))
        color = self.select_frame_color(center)

        return ImageOps.expand(resized, border=self.border_width, fill=color)


class SimpsonsDatasetAdaptivePad16(SimpsonsDatasetAdaptivePad):
    border_width = 16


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


def load_config(project_dir=None):
    project_dir = Path(__file__).resolve().parents[1] if project_dir is None else Path(project_dir)
    with (project_dir / "configs" / "config.json").open(encoding="utf-8") as file:
        return json.load(file)


def make_base_transform(image_size):
    return v2.Compose([
        v2.ToImage(),
        v2.Resize(image_size, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
    ])


def make_image_transform(image_size, mean, std):
    return v2.Compose([
        make_base_transform(image_size),
        v2.Normalize(mean=mean, std=std),
    ])


def make_dataloaders(project_dir=None):
    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[1]
    project_dir = Path(project_dir)
    data_dir = project_dir / "data"
    image_dir = data_dir / "train_pic"

    config = load_config(project_dir)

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

    base_transform = make_base_transform(config["IMAGE_SIZE"])
    train_for_stats = SIMPSONDataset(image_dir, train_ids, label_by_id, base_transform)
    stats_loader = DataLoader(train_for_stats, batch_size=batch_size, shuffle=False)
    mean, std = channel_statistics(stats_loader)

    transform = make_image_transform(config["IMAGE_SIZE"], mean, std)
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



def make_augmented_full_loader(project_dir=None):
    config = load_config(project_dir)
    _, _, class_names, mean, std, train_full = make_dataloaders(project_dir)
    train_full_augmented = AugmentedSimpsonDataset(
        train_full,
        image_size=config["IMAGE_SIZE"],
        seed=config["SEED"],
        augmentations_per_image=config["AUGMENTATIONS_PER_IMAGE"],
    )
    loader = DataLoader(
        train_full_augmented,
        batch_size=config["BATCH_SIZE"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["SEED"]),
    )
    return loader, class_names, mean, std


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
