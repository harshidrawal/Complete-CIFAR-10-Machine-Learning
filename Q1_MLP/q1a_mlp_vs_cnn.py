
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import pandas as pd

from torch.utils.data import DataLoader, random_split

# ---------------------------------------
# 1. Basic settings
# ---------------------------------------

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS = "Q1_MLP/results"
os.makedirs(RESULTS, exist_ok=True)

print("Device:", DEVICE)

# ---------------------------------------
# 2. Load CIFAR-10 dataset
# ---------------------------------------

transform = transforms.ToTensor()

full_train = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_dataset, val_dataset = random_split(
    full_train,
    [45000, 5000],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

# ---------------------------------------
# 3. Define MLP model
# ---------------------------------------

class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------
# 4. Define CNN model
# ---------------------------------------

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 768),
            nn.ReLU(),
            nn.Linear(768, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ---------------------------------------
# 5. Count parameters
# ---------------------------------------

def count_parameters(model):

    return sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )


mlp = MLP().to(DEVICE)
cnn = CNN().to(DEVICE)

print("\nMODEL PARAMETER COUNTS")

print("MLP:", count_parameters(mlp))
print("CNN:", count_parameters(cnn))


# ---------------------------------------
# 6. Training and evaluation functions
# ---------------------------------------

def evaluate(model, loader):

    model.eval()

    correct = 0
    total = 0
    loss_sum = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss_sum += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    avg_loss = loss_sum / total

    return avg_loss, accuracy


def train_model(model, name):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(EPOCHS):

        model.train()

        correct = 0
        total = 0
        loss_sum = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            loss_sum += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = loss_sum / total
        train_acc = 100 * correct / total

        val_loss, val_acc = evaluate(model, val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"{name} | Epoch {epoch+1}/{EPOCHS} "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Train Acc: {train_acc:.2f}% "
            f"| Val Acc: {val_acc:.2f}%"
        )

    return history


# ---------------------------------------
# 7. Train both models
# ---------------------------------------

print("\nTraining MLP...")

mlp_history = train_model(mlp, "MLP")

print("\nTraining CNN...")

cnn_history = train_model(cnn, "CNN")


# ---------------------------------------
# 8. Final test accuracy
# ---------------------------------------

mlp_test_loss, mlp_test_acc = evaluate(mlp, test_loader)

cnn_test_loss, cnn_test_acc = evaluate(cnn, test_loader)

print("\nFINAL TEST RESULTS")

print("MLP Test Accuracy:", mlp_test_acc)

print("CNN Test Accuracy:", cnn_test_acc)


# ---------------------------------------
# 9. Save results
# ---------------------------------------

results = pd.DataFrame({

    "Model": ["MLP", "CNN"],

    "Parameters": [
        count_parameters(mlp),
        count_parameters(cnn)
    ],

    "Test Accuracy": [
        mlp_test_acc,
        cnn_test_acc
    ]

})

results.to_csv(
    RESULTS + "/q1a_results.csv",
    index=False
)

print("\n", results)


# ---------------------------------------
# 10. Plot training and validation curves
# ---------------------------------------

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(mlp_history["train_loss"], label="MLP Train")
plt.plot(mlp_history["val_loss"], label="MLP Validation")

plt.plot(cnn_history["train_loss"], label="CNN Train")
plt.plot(cnn_history["val_loss"], label="CNN Validation")

plt.title("Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)

plt.plot(mlp_history["val_acc"], label="MLP Validation")
plt.plot(cnn_history["val_acc"], label="CNN Validation")

plt.title("Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(RESULTS + "/q1a_training_curves.png", dpi=300)

plt.show()

print("\nQ1(a) COMPLETED!")
