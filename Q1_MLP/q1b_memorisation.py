import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import pandas as pd

from torch.utils.data import DataLoader, Subset, random_split

# --------------------------------
# 1. Settings
# --------------------------------

BATCH_SIZE = 50
EPOCHS = 100
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULTS = "Q1_MLP/results"
os.makedirs(RESULTS, exist_ok=True)

torch.manual_seed(42)
random.seed(42)

print("Device:", DEVICE)

# --------------------------------
# 2. Load CIFAR-10
# --------------------------------

transform = transforms.ToTensor()

full_train = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Recreate the same validation split as Q1(a)
train_part, val_dataset = random_split(
    full_train,
    [45000, 5000],
    generator=torch.Generator().manual_seed(42)
)

# --------------------------------
# 3. Select 250 balanced examples
# --------------------------------

train_indices = train_part.indices

selected_indices = []

for class_id in range(10):

    class_pool = [
        idx for idx in train_indices
        if full_train.targets[idx] == class_id
    ]

    selected_indices.extend(
        random.sample(class_pool, 25)
    )

small_train_dataset = Subset(
    full_train,
    selected_indices
)

train_loader = DataLoader(
    small_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=128,
    shuffle=False
)

print("Training examples:", len(small_train_dataset))
print("Validation examples:", len(val_dataset))

# --------------------------------
# 4. Oversized MLP
# --------------------------------

class LargeMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(3072, 1024),
            nn.ReLU(),

            nn.Linear(1024, 512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.network(x)


model = LargeMLP().to(DEVICE)

parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("MLP parameters:", parameters)

# --------------------------------
# 5. Loss and optimizer
# --------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------
# 6. Evaluation function
# --------------------------------

def evaluate(loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predicted = outputs.argmax(dim=1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    accuracy = 100 * correct / total
    avg_loss = total_loss / total

    return avg_loss, accuracy


# --------------------------------
# 7. Training trajectory
# --------------------------------

history = []

for epoch in range(EPOCHS):

    model.train()

    correct = 0
    total = 0
    total_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predicted = outputs.argmax(dim=1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    train_loss = total_loss / total
    train_acc = 100 * correct / total

    val_loss, val_acc = evaluate(val_loader)

    history.append({

        "epoch": epoch + 1,

        "train_loss": train_loss,
        "val_loss": val_loss,

        "train_accuracy": train_acc,
        "val_accuracy": val_acc

    })

    print(
        f"Epoch {epoch+1:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}% | "
        f"Val Acc: {val_acc:.2f}%"
    )

# --------------------------------
# 8. Save trajectory
# --------------------------------

df = pd.DataFrame(history)

df.to_csv(
    RESULTS + "/q1b_memorisation_trajectory.csv",
    index=False
)

# --------------------------------
# 9. Find best validation epoch
# --------------------------------

best_index = df["val_accuracy"].idxmax()

best_epoch = int(df.loc[best_index, "epoch"])

print("\nMEMORISATION EXPERIMENT SUMMARY")

print("Best validation epoch:", best_epoch)

print(
    "Best validation accuracy:",
    round(df.loc[best_index, "val_accuracy"], 2),
    "%"
)

print(
    "Training accuracy at best epoch:",
    round(df.loc[best_index, "train_accuracy"], 2),
    "%"
)

print(
    "Final training accuracy:",
    round(df.iloc[-1]["train_accuracy"], 2),
    "%"
)

print(
    "Final validation accuracy:",
    round(df.iloc[-1]["val_accuracy"], 2),
    "%"
)

print(
    "Final generalisation gap:",
    round(
        df.iloc[-1]["train_accuracy"] -
        df.iloc[-1]["val_accuracy"], 2
    ),
    "percentage points"
)

# --------------------------------
# 10. Plot training trajectory
# --------------------------------

plt.figure(figsize=(13, 5))

plt.subplot(1, 2, 1)

plt.plot(
    df["epoch"],
    df["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    df["epoch"],
    df["val_accuracy"],
    label="Validation Accuracy"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label="Best Validation Epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Memorisation: Accuracy Trajectory")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)

plt.plot(
    df["epoch"],
    df["train_loss"],
    label="Training Loss"
)

plt.plot(
    df["epoch"],
    df["val_loss"],
    label="Validation Loss"
)

plt.axvline(
    best_epoch,
    linestyle="--",
    label="Best Validation Epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Memorisation: Loss Trajectory")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    RESULTS + "/q1b_memorisation_curves.png",
    dpi=300
)

plt.show()

print("\nQ1(b) COMPLETED!")
