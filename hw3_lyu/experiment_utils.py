import time
import copy
import os

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from lion_pytorch import Lion
from config import DEVICE, SEED
from torch.utils.data import Dataset
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Subset

# ============================================================
# 1. РЕЕСТР СЛОЁВ И ФАБРИКА МОДЕЛЕЙ
# ============================================================

LAYER_NAMES = {
    "Conv2d": nn.Conv2d,
    "BatchNorm2d": nn.BatchNorm2d,
    "ReLU": nn.ReLU,
    "MaxPool2d": nn.MaxPool2d,
    "AvgPool2d": nn.AvgPool2d,
    "Dropout2d": nn.Dropout2d,
    "Dropout": nn.Dropout,
    "AdaptiveAvgPool2d": nn.AdaptiveAvgPool2d,
    "Flatten": nn.Flatten,
    "Linear": nn.Linear,
}


def resolve_layers(layers):
    """Преобразует список строк (имён слоёв) в список классов PyTorch."""
    if layers is None:
        return None
    return [LAYER_NAMES[l] if isinstance(l, str) else l for l in layers]


def _layer(layer, in_ch, ch, dropout=0, n_classes=None):
    """Создаёт один слой PyTorch с нужными аргументами."""
    if layer == nn.Conv2d:
        return layer(in_ch, ch, kernel_size=3, padding=1)
    elif layer == nn.BatchNorm2d:
        return layer(ch)
    elif layer == nn.ReLU:
        return layer(inplace=True)
    elif layer in (nn.MaxPool2d, nn.AvgPool2d):
        return layer(2)
    elif layer == nn.Dropout2d:
        return layer(p=dropout)
    elif layer == nn.AdaptiveAvgPool2d:
        return layer(1)
    elif layer == nn.Flatten:
        return layer()
    elif layer == nn.Dropout:
        return layer(p=dropout)
    elif layer == nn.Linear:
        if n_classes is None:
            raise ValueError("nn.Linear требует n_classes") 
        return layer(in_ch, ch)
    else:
        raise ValueError(f"Слой {layer} не поддерживается в _layer")


def make_cnn(n_classes, base_ch=32, n_blocks=3,
             block_layers=None, head_layers=None, dropout_block=0.0, dropout_head=0.3, max_ch=128):
    """
    Собирает CNN из n_blocks повторяющихся блоков.
    
    block_layers: список классов слоев, которые нужно применить в блоке.
    Если None, используется набор [nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d]

    head_layers: список классов слоев, которые нужно применить в голове.
    Если None, используется набор [nn.AdaptiveAvgPool2d, nn.Flatten, nn.Dropout, nn.Linear]

    """
    block_layers = resolve_layers(block_layers)
    head_layers = resolve_layers(head_layers)
    
    if block_layers is None:
        block_layers = [nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d]
    if head_layers is None:
        head_layers = [nn.AdaptiveAvgPool2d, nn.Flatten, nn.Dropout, nn.Linear]
        
    layers = []
    in_ch = 3
    ch = base_ch

    for _ in range(n_blocks):
        for layer in block_layers:
            out_ch = ch if layer == nn.Conv2d else in_ch
            layers.append(_layer(layer, in_ch, out_ch, dropout_block))
            in_ch = out_ch
            ch = min(ch * 2, max_ch) if layer == nn.Conv2d else ch

    linear_layers_left = head_layers.count(nn.Linear)
    for layer in head_layers:
        output_size = n_classes
        if layer == nn.Linear:
            linear_layers_left -= 1
            if linear_layers_left:
                output_size = in_ch
        layers.append(_layer(layer, in_ch, output_size, dropout_head, n_classes))
    
    return nn.Sequential(*layers)


# ============================================================
# 2. ОПТИМИЗАТОР
# ============================================================


def build_optimizer(model, cfg):
    """
    Создаёт оптимизатор по конфигу.
    model: nn.Module.
    cfg:   словарь с ключами:
           - 'opt' (str): 'adamw' | 'sgd' | 'rmsprop' | 'lion' | 'adagrad'.
           - 'lr'  (float): learning rate.
           - 'wd'  (float): weight decay.
    """
    
    opt_name = cfg.get('opt', 'AdamW').lower()
    lr = cfg.get('lr', 1e-3)
    wd = cfg.get('wd', 0.0)

    if opt_name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                               nesterov=True, weight_decay=wd)
    elif opt_name == 'rmsprop':
        return torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'lion':
        return Lion(model.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == 'adagrad':
        return torch.optim.Adagrad(model.parameters(), lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Неизвестный оптимизатор: {opt_name}")


# ============================================================
# 3. ОБУЧЕНИЕ И ВАЛИДАЦИЯ
# ============================================================


def train_epoch(model, loader, optimizer, criterion, device=DEVICE):
    """Один проход по train. Возвращает средний loss."""
    model.train()
    loss_sum = 0.0
    count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(labels)
        count += len(labels)

    mean_loss = loss_sum / count
    return mean_loss


@torch.no_grad()
def validate(model, loader, criterion, device=DEVICE):
    """
    Оценка на val.
    
    Returns:
        (val_loss, val_acc, val_micro_f1)
    """
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        loss_sum += criterion(logits, labels).item() * len(labels)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        count += len(labels)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    mean_loss = loss_sum / count
    accuracy = correct / count
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    micro_f1 = f1_score(y_true, y_pred, average='micro')
    return mean_loss, accuracy, micro_f1


def fit_model(model, train_loader, val_loader, optimizer, epochs=5, device=DEVICE):
    """
    Обучает модель, отслеживает лучшую эпоху по val micro-F1.
    
    Returns:
        history: список dict с метриками по эпохам.
        seconds: время обучения.
        best_f1: лучший val micro-F1.
    """
    criterion = nn.CrossEntropyLoss()
    history = []
    best_f1 = -1.0
    best_state = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1})

        if val_f1 > best_f1: # лучшая по micro f1
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
        print(f"{epoch:2}: train={train_loss:.3f}, val={val_loss:.3f}, "
              f"acc={val_acc:.3f}, f1={val_f1:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    seconds = time.perf_counter() - started
    return history, seconds, best_f1


# ============================================================
# 4. ОБЁРТКА ЭКСПЕРИМЕНТА
# ============================================================


def run_experiment(cfg, n_classes, train_loader, val_loader, 
                   epochs=5, device=DEVICE, save_path=None):
    """Запускает один эксперимент: собирает модель, обучает, возвращает метрики."""
    torch.manual_seed(SEED)
    model = make_cnn(
        n_classes=n_classes,
        base_ch=cfg.get('base_ch', 32),
        n_blocks=cfg.get('n_blocks', 3),
        block_layers=cfg.get('block_layers', None),
        head_layers=cfg.get('head_layers', None),
        dropout_block=cfg.get('dropout_block', 0.0),
        dropout_head=cfg.get('dropout_head', 0.0),
        max_ch=cfg.get("max_ch", 128),
    ).to(device)
    
    opt = build_optimizer(model, cfg)
    hist, sec, best_f1 = fit_model(model, train_loader, val_loader, opt, epochs=epochs, device=device)
    
    if save_path:
        torch.save({'model_state_dict': model.state_dict(), 'cfg': cfg, 'val_f1': best_f1}, save_path)
        
    return {
        **cfg,
        'val_f1': best_f1,
        'seconds': sec,
        'params': sum(p.numel() for p in model.parameters()),
    }, hist


# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ
# ============================================================


def plot_histories(histories, title, keys=("lr", "n_blocks", "base_ch")):
    """
    Рисует train_loss и val_f1 по эпохам для каждой истории.
    
    histories : список пар (cfg, hist)
    title     : заголовок всего графика
    keys      : список ключей из cfg, которые пойдут в легенду
                (порядок сохраняется, отсутствующие ключи пропускаются)
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cfg, hist in histories:
        ep = [h['epoch'] for h in hist]
        
        parts = [f"{k}={cfg[k]}" for k in keys if k in cfg]
        label = ", ".join(parts) if parts else "run"
        
        axes[0].plot(ep, [h['train_loss'] for h in hist], label=label, marker='o')
        axes[0].set_title('train loss'); axes[0].set_xlabel('epoch')
        axes[1].plot(ep, [h['val_f1'] for h in hist], label=label, marker='o')
        axes[1].set_title('val micro-F1'); axes[1].set_xlabel('epoch')
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(title)
    plt.show()


# ============================================================
# 6. ДАТАСЕТ ДЛЯ ТЕСТА
# ============================================================


class TestDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.transform = transform
        self.image_files = sorted(
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        fname = self.image_files[idx]
        img = Image.open(os.path.join(self.folder_path, fname)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, fname


# ============================================================
# 7. РАЗДЕЛЕНИЕ НА ТРЕЙН И ВАЛИДАЦИЮ
# ============================================================


def split_train_val(dataset, val_ratio=0.2, seed=SEED):
    """
    Разделяет датасет на train и val.
    
    dataset: Dataset с атрибутом targets (список меток).
    val_ratio: доля валидации.
    """
    indices = np.arange(len(dataset))

    if val_ratio == 0.2: # для совместимости с прошлым кодом
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(indices, dataset.targets))
    else:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_ratio,
            random_state=seed,
            stratify=dataset.targets,
        )

    return Subset(dataset, train_idx), Subset(dataset, val_idx)