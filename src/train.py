import os
import torch
import torch.nn as nn
import torch.optim as optim

from src.preprocess import build_dataset
from src.dataset import MuralDataset
from src.model import build_model
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from collections import Counter
from torch.utils.data import WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR

def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # ===== Accuracy =====
    correct = sum([p == l for p, l in zip(all_preds, all_labels)])
    acc = correct / len(all_labels)

    # ===== F1-score =====
    f1 = f1_score(all_labels, all_preds, average='macro')

    print(f"Val Acc: {acc:.4f}, F1(macro): {f1:.4f}")

    print("分类报告：")
    print(classification_report(all_labels, all_preds, digits=4, zero_division=0))

    model.train()
    return acc, f1


def train():
    # ===== 数据 =====
    dataset_list = build_dataset()

    labels = [label for _, label in dataset_list]
    print("标签集合:", set(labels))

    # ===== 计算类别权重 =====
    class_counts = Counter(labels)
    print("类别数量:", class_counts)

    num_classes = len(set(labels))

    # 防止某类不存在报错
    counts = [class_counts.get(i, 1) for i in range(num_classes)]

    # 权重
    weights = [min(1.0 / c, 0.2) for c in counts]
    weights = torch.tensor(weights, dtype=torch.float)

    # 归一化
    weights = weights / weights.sum()

    print("类别权重:", weights)

    # ===== 切分 =====
    train_list, val_list = train_test_split(
        dataset_list,
        test_size=0.2,
        random_state=42,
        stratify=[label for _, label in dataset_list]
    )

    train_dataset = MuralDataset(train_list)
    val_dataset = MuralDataset(val_list)

    # ===== 构建 WeightedRandomSampler =====
    train_labels = [label for _, label in train_list]

    class_counts = Counter(train_labels)

    # 每个样本的权重
    sample_weights = [1.0 / class_counts[label] for label in train_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=8, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # ===== 模型 =====
    model = build_model(num_classes=13)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # ===== 加权损失 =====
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=50,
        eta_min=1e-6
    )

    # ===== 训练 =====
    epochs = 30
    best_f1 = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for i, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if i % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {i}, Loss: {loss.item():.4f}")

        print(f"\n===== Epoch {epoch+1} =====")
        print(f"Train Loss: {total_loss:.4f}")

        # ===== 验证 =====
        val_acc, val_f1 = evaluate(model, val_loader, device)
        scheduler.step()

        # ===== 保存最优模型（按F1）=====
        if val_f1 > best_f1:
            best_f1 = val_f1

            os.makedirs("outputs/models", exist_ok=True)
            torch.save(model.state_dict(), "outputs/models/best_model.pth")

            print(f"保存最佳模型！（F1: {best_f1:.4f})\n")


if __name__ == "__main__":
    train()