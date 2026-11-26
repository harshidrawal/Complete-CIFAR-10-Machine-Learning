
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from torch.utils.data import DataLoader, Subset

# -----------------------------------------
# 1. SETTINGS
# -----------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

RESULTS = "Q2_CNN_vs_MLP/results"
os.makedirs(RESULTS, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("Device:", DEVICE)

# -----------------------------------------
# 2. LOAD CIFAR-10
# -----------------------------------------

transform = transforms.ToTensor()

train_data = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_data = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Use 10,000 balanced training images
selected = []

for c in range(10):
    indices = [
        i for i, label in enumerate(train_data.targets)
        if label == c
    ]
    selected.extend(indices[:1000])

train_subset = Subset(train_data, selected)

# Fixed validation subset
val_indices = list(range(45000, 50000))
val_subset = Subset(train_data, val_indices)

# -----------------------------------------
# 3. FIXED SPATIAL PERMUTATION
# -----------------------------------------

permutation = torch.randperm(32 * 32, generator=torch.Generator().manual_seed(42))

def spatial_shuffle(images):
    b, c, h, w = images.shape

    flat = images.reshape(b, c, h * w)

    flat = flat[:, :, permutation]

    return flat.reshape(b, c, h, w)


# -----------------------------------------
# 4. OCCLUSION TRANSFORMATION
# -----------------------------------------

def occlude(images):
    images = images.clone()

    # Hide central 8 x 8 pixel region
    images[:, :, 12:20, 12:20] = 0

    return images


# -----------------------------------------
# 5. DEFINE MLP
# -----------------------------------------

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


# -----------------------------------------
# 6. DEFINE CNN
# -----------------------------------------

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
        return self.classifier(self.features(x))


# -----------------------------------------
# 7. PARAMETER COUNT
# -----------------------------------------

def count_parameters(model):

    return sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )


# -----------------------------------------
# 8. EVALUATION
# -----------------------------------------

def evaluate(model, loader, condition):

    model.eval()

    correct = 0
    total = 0
    loss_sum = 0
    confidence_sum = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            if condition == "shuffled":
                images = spatial_shuffle(images)

            elif condition == "occluded":
                images = occlude(images)

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)

            confidence = probabilities.max(dim=1).values

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            confidence_sum += confidence.sum().item()

            total += labels.size(0)

            loss_sum += loss.item() * labels.size(0)

    return {
        "accuracy": 100 * correct / total,
        "loss": loss_sum / total,
        "confidence": 100 * confidence_sum / total
    }


# -----------------------------------------
# 9. TRAINING FUNCTION
# -----------------------------------------

def train_model(model, train_loader, condition, model_name):

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    for epoch in range(EPOCHS):

        model.train()

        correct = 0
        total = 0
        loss_sum = 0

        for images, labels in train_loader:

            if condition == "shuffled":
                images = spatial_shuffle(images)

            elif condition == "occluded":
                images = occlude(images)

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

            loss_sum += loss.item() * labels.size(0)

        train_acc = 100 * correct / total
        train_loss = loss_sum / total

        val_result = evaluate(
            model,
            val_loader,
            condition
        )

        history.append({
            "epoch": epoch + 1,
            "train_accuracy": train_acc,
            "train_loss": train_loss,
            "val_accuracy": val_result["accuracy"],
            "val_loss": val_result["loss"]
        })

        print(
            f"{model_name} | {condition} | "
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_result['accuracy']:.2f}%"
        )

    return history


# -----------------------------------------
# 10. CREATE DATA LOADERS
# -----------------------------------------

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -----------------------------------------
# 11. RUN THREE EXPERIMENTS
# -----------------------------------------

conditions = ["clean", "shuffled", "occluded"]

all_results = []
all_histories = []

for condition in conditions:

    print("\n================================")
    print("EXPERIMENT:", condition.upper())
    print("================================")

    for model_name, ModelClass in [
        ("MLP", MLP),
        ("CNN", CNN)
    ]:

        print("\nTraining:", model_name)

        model = ModelClass().to(DEVICE)

        params = count_parameters(model)

        history = train_model(
            model,
            train_loader,
            condition,
            model_name
        )

        test_result = evaluate(
            model,
            test_loader,
            condition
        )

        all_results.append({
            "Condition": condition,
            "Model": model_name,
            "Parameters": params,
            "Test Accuracy": test_result["accuracy"],
            "Test Loss": test_result["loss"],
            "Mean Confidence": test_result["confidence"]
        })

        for item in history:
            all_histories.append({
                "Condition": condition,
                "Model": model_name,
                **item
            })

        print(
            f"{model_name} {condition} Test Accuracy: "
            f"{test_result['accuracy']:.2f}%"
        )

        print(
            f"Mean Test Confidence: "
            f"{test_result['confidence']:.2f}%"
        )

# -----------------------------------------
# 12. SAVE RESULTS
# -----------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULTS + "/q2_test_results.csv",
    index=False
)

history_df = pd.DataFrame(all_histories)

history_df.to_csv(
    RESULTS + "/q2_training_history.csv",
    index=False
)

print("\nFINAL COMPARISON")

print(results_df.to_string(index=False))

# -----------------------------------------
# 13. PLOT TEST ACCURACY
# -----------------------------------------

pivot = results_df.pivot(
    index="Condition",
    columns="Model",
    values="Test Accuracy"
)

pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylabel("Test Accuracy (%)")
plt.title("CNN vs MLP Under Different Conditions")
plt.xticks(rotation=0)
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    RESULTS + "/q2_accuracy_comparison.png",
    dpi=300
)

plt.show()

# -----------------------------------------
# 14. PLOT TRAINING CURVES
# -----------------------------------------

for condition in conditions:

    subset = history_df[
        history_df["Condition"] == condition
    ]

    plt.figure(figsize=(8, 5))

    for model_name in ["MLP", "CNN"]:

        model_data = subset[
            subset["Model"] == model_name
        ]

        plt.plot(
            model_data["epoch"],
            model_data["val_accuracy"],
            marker="o",
            label=model_name
        )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy (%)")

    plt.title(
        "Validation Accuracy - " + condition
    )

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        RESULTS + "/q2_" + condition + "_curves.png",
        dpi=300
    )

    plt.close()

print("\nQ2 EXPERIMENTS COMPLETED!")
