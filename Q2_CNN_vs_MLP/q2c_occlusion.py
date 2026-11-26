import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
EPOCHS = 5
BATCH_SIZE = 128
RESULTS_DIR = "Q2_CNN_vs_MLP/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=False, transform=transform
)
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=False, transform=transform
)

# Balanced training subset: 1000 images per class
targets = np.array(train_dataset.targets)
selected = []

for class_id in range(10):
    indices = np.where(targets == class_id)[0][:1000]
    selected.extend(indices)

train_subset = Subset(train_dataset, selected)
train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.network(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.network(x)


def apply_occlusion(images, size):
    images = images.clone()
    start = (32 - size) // 2
    images[:, :, start:start + size, start:start + size] = 0
    return images


def evaluate(model, loader, occlusion_size=0):
    model.eval()
    correct = 0
    total = 0
    confidence_sum = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if occlusion_size > 0:
                images = apply_occlusion(images, occlusion_size)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            confidence_sum += probabilities.max(dim=1)[0].sum().item()

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    confidence = 100 * confidence_sum / total
    return accuracy, confidence


def train_model(model, name):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining {name} on CLEAN images")

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"{name} | Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {running_loss / len(train_loader):.4f}"
        )

    return model


models = {
    "MLP": MLP(),
    "CNN": CNN()
}

results = []

for name, model in models.items():
    model = train_model(model, name)

    for condition, size in [
        ("Clean", 0),
        ("Occlusion_8x8", 8),
        ("Occlusion_16x16", 16)
    ]:
        accuracy, confidence = evaluate(
            model, test_loader, size
        )

        results.append({
            "Model": name,
            "Condition": condition,
            "Test_Accuracy": accuracy,
            "Confidence": confidence
        })

        print(
            f"{name} | {condition} | "
            f"Accuracy: {accuracy:.2f}% | "
            f"Confidence: {confidence:.2f}%"
        )

# Save results
df = pd.DataFrame(results)
csv_path = os.path.join(
    RESULTS_DIR, "q2c_occlusion_robustness.csv"
)
df.to_csv(csv_path, index=False)

# Plot accuracy comparison
pivot = df.pivot(
    index="Condition",
    columns="Model",
    values="Test_Accuracy"
)

ax = pivot.plot(kind="bar", figsize=(9, 5))
ax.set_ylabel("Test Accuracy (%)")
ax.set_xlabel("Test Condition")
ax.set_title("CNN vs MLP: Occlusion Robustness")
ax.set_ylim(0, 100)
plt.xticks(rotation=0)
plt.tight_layout()

plot_path = os.path.join(
    RESULTS_DIR, "q2c_occlusion_robustness.png"
)
plt.savefig(plot_path, dpi=300)
plt.close()

print("\nQ2(c) OCCLUSION ROBUSTNESS EXPERIMENT COMPLETED!")
print(df)
print(f"\nSaved: {csv_path}")
print(f"Saved: {plot_path}")