from pathlib import Path

import torch
from torch import nn

if __package__:
    from .dataset import load_config, make_augmented_full_loader, make_image_transform, make_submission
else:
    from dataset import load_config, make_augmented_full_loader, make_image_transform, make_submission


BEST_CHECKPOINT = "final_cnn_augmented_30e.pt"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_model(num_classes):
    return nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 32, kernel_size=7, padding=3),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(16 * 4 * 4, num_classes),
        nn.ReLU(),
        nn.Linear(num_classes, num_classes),
    )


def create_optimizer(model, config):
    return torch.optim.AdamW(
        model.parameters(), lr=config["LEARNING_RATE"], weight_decay=config["WEIGHT_DECAY"]
    )


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_images = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_images += batch_size

    return total_loss / total_images


@torch.inference_mode()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)

        batch_size = labels.size(0)
        total_loss += criterion(logits, labels).item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_images += batch_size

    return total_loss / total_images, total_correct / total_images


def train_best_model(project_dir=None, *, device=None):
    """Train the final configuration from scratch and return its checkpoint."""
    config = load_config(project_dir)
    loader, class_names, mean, std = make_augmented_full_loader(project_dir)
    if len(class_names) != config["NUM_CLASSES"]:
        raise ValueError("Число классов в разметке отличается от конфигурации.")

    device = get_device() if device is None else torch.device(device)
    torch.manual_seed(config["SEED"])
    model = create_model(config["NUM_CLASSES"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, config)
    train_losses = []
    for epoch in range(1, config["EPOCHS"] + 1):
        loss = train_epoch(model, loader, criterion, optimizer, device)
        train_losses.append(loss)
        print(f"Эпоха {epoch}/{config['EPOCHS']} · Train loss: {loss:.4f}", flush=True)

    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "epochs": len(train_losses),
        "class_names": class_names,
        "image_size": config["IMAGE_SIZE"],
        "mean": mean,
        "std": std,
        "batch_size": loader.batch_size,
        "train_losses": train_losses,
    }
    return model, checkpoint


def load_best_model(project_dir=None, *, device=None):
    """Restore the saved 30-epoch model and its preprocessing metadata."""
    project_dir = Path(__file__).resolve().parents[1] if project_dir is None else Path(project_dir)
    checkpoint_path = project_dir / "models" / BEST_CHECKPOINT
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    device = get_device() if device is None else torch.device(device)
    model = create_model(len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def make_best_submission(output_csv, project_dir=None, *, device=None):
    """Generate predictions from the best saved checkpoint."""
    project_dir = Path(__file__).resolve().parents[1] if project_dir is None else Path(project_dir)
    model, checkpoint = load_best_model(project_dir, device=device)
    transform = make_image_transform(
        checkpoint["image_size"], checkpoint["mean"], checkpoint["std"]
    )
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    return make_submission(
        model=model,
        test_dir=project_dir / "data" / "testset",
        template_csv=project_dir / "src" / "baseline_naive.csv",
        output_csv=output_csv,
        class_names=checkpoint["class_names"],
        transform=transform,
        batch_size=checkpoint["batch_size"],
    )
