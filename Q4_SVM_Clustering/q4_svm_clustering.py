
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import joblib

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# -----------------------------------
# 1. Setup
# -----------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
BATCH_SIZE = 128

RESULTS_DIR = "Q4_SVM_Clustering/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True,
    download=False, transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False,
    download=False, transform=transform
)

# -----------------------------------
# 2. Stratified train-validation split
# -----------------------------------
all_indices = np.arange(len(train_dataset))
all_labels = np.array(train_dataset.targets)

train_indices, val_indices = train_test_split(
    all_indices,
    test_size=5000,
    random_state=SEED,
    stratify=all_labels
)

# Fixed stratified training subset:
# 500 images per class = 5000 images
rng = np.random.default_rng(SEED)
selected_train = []

for class_id in range(10):
    class_indices = train_indices[
        all_labels[train_indices] == class_id
    ]
    chosen = rng.choice(
        class_indices, size=500, replace=False
    )
    selected_train.extend(chosen.tolist())

train_subset = Subset(train_dataset, selected_train)
val_subset = Subset(train_dataset, val_indices)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=False
)

val_loader = DataLoader(
    val_subset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

print("Training images:", len(train_subset))
print("Validation images:", len(val_subset))
print("Test images:", len(test_dataset))


# -----------------------------------
# 3. Load frozen Q3(a) encoder
# -----------------------------------
class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck_size=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, bottleneck_size)
        )

        self.decoder_input = nn.Linear(
            bottleneck_size, 64 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 32, 4, stride=2, padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 3, 4, stride=2, padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder_input(encoded)
        decoded = decoded.view(-1, 64, 8, 8)
        return self.decoder(decoded)


autoencoder = ConvAutoencoder(256).to(DEVICE)

autoencoder.load_state_dict(
    torch.load(
        "Q3_Autoencoders/results/autoencoder_256.pth",
        map_location=DEVICE
    )
)

autoencoder.eval()

for parameter in autoencoder.encoder.parameters():
    parameter.requires_grad = False

print("\nQ3(a) frozen encoder loaded.")


# -----------------------------------
# 4. Extract fixed representations
# -----------------------------------
def extract_features(loader):
    features = []
    labels = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(DEVICE)
            encoded = autoencoder.encoder(images)

            features.append(encoded.cpu().numpy())
            labels.append(targets.numpy())

    return np.concatenate(features), np.concatenate(labels)


print("\nExtracting training features...")
X_train, y_train = extract_features(train_loader)

print("Extracting validation features...")
X_val, y_val = extract_features(val_loader)

print("Extracting test features...")
X_test, y_test = extract_features(test_loader)

print("Feature shape:", X_train.shape)


# -----------------------------------
# 5. Standardize features
# Fit scaler on training data only
# -----------------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# -----------------------------------
# 6. SVM kernel and C sweep
# -----------------------------------
C_values = [0.01, 1, 100]
kernels = ["linear", "rbf", "poly"]

results = []
models = {}

print("\nStarting SVM experiments...")

for kernel in kernels:
    for C in C_values:

        print(f"\nTraining kernel={kernel}, C={C}")

        model = SVC(
            kernel=kernel,
            C=C,
            degree=3,
            gamma="scale",
            decision_function_shape="ovo",
            random_state=SEED
        )

        model.fit(X_train, y_train)

        train_accuracy = model.score(X_train, y_train)
        val_accuracy = model.score(X_val, y_val)

        support_vector_count = len(model.support_)
        support_vector_fraction = (
            support_vector_count / len(X_train)
        )

        results.append({
            "Kernel": kernel,
            "C": C,
            "Training_Accuracy": train_accuracy * 100,
            "Validation_Accuracy": val_accuracy * 100,
            "Support_Vector_Count": support_vector_count,
            "Support_Vector_Fraction":
                support_vector_fraction
        })

        models[(kernel, C)] = model

        print(
            f"Train accuracy: {train_accuracy * 100:.2f}%"
        )
        print(
            f"Validation accuracy: {val_accuracy * 100:.2f}%"
        )
        print(
            f"Support vector fraction: "
            f"{support_vector_fraction:.4f}"
        )


# -----------------------------------
# 7. Save sweep results
# -----------------------------------
results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{RESULTS_DIR}/q4a_svm_sweep.csv",
    index=False
)

print("\nCOMPLETE SVM SWEEP")
print(results_df.to_string(index=False))


# -----------------------------------
# 8. Select best model using validation
# -----------------------------------
best_row = results_df.loc[
    results_df["Validation_Accuracy"].idxmax()
]

best_kernel = best_row["Kernel"]
best_C = best_row["C"]

best_model = models[(best_kernel, best_C)]

print("\nBEST SVM SELECTED")
print("Kernel:", best_kernel)
print("C:", best_C)
print(
    "Validation accuracy:",
    f"{best_row['Validation_Accuracy']:.2f}%"
)


# -----------------------------------
# 9. Final test evaluation ONCE
# -----------------------------------
test_accuracy = best_model.score(X_test, y_test)

print("\nFINAL TEST EVALUATION")
print("Selected kernel:", best_kernel)
print("Selected C:", best_C)
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

final_result = pd.DataFrame([{
    "Selected_Kernel": best_kernel,
    "Selected_C": best_C,
    "Validation_Accuracy":
        best_row["Validation_Accuracy"],
    "Test_Accuracy": test_accuracy * 100
}])

final_result.to_csv(
    f"{RESULTS_DIR}/q4a_selected_svm_test.csv",
    index=False
)


# -----------------------------------
# 10. Save selected model and scaler
# -----------------------------------
joblib.dump(
    best_model,
    f"{RESULTS_DIR}/q4a_best_svm.pkl"
)

joblib.dump(
    scaler,
    f"{RESULTS_DIR}/q4a_scaler.pkl"
)


# -----------------------------------
# 11. Plot validation accuracy
# -----------------------------------
pivot = results_df.pivot(
    index="C",
    columns="Kernel",
    values="Validation_Accuracy"
)

ax = pivot.plot(
    kind="bar",
    figsize=(9, 5),
    marker="o"
)

ax.set_xlabel("C Value")
ax.set_ylabel("Validation Accuracy (%)")
ax.set_title("Q4(a): SVM Kernel and C Comparison")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q4a_validation_accuracy.png",
    dpi=300
)

plt.close()


# -----------------------------------
# 12. Plot support vector fraction
# -----------------------------------
plt.figure(figsize=(9, 5))

for kernel in kernels:
    subset = results_df[
        results_df["Kernel"] == kernel
    ]

    plt.plot(
        subset["C"],
        subset["Support_Vector_Fraction"],
        marker="o",
        label=kernel
    )

plt.xscale("log")
plt.xlabel("C Value")
plt.ylabel("Support Vector Fraction")
plt.title("Q4(a): Support Vector Fraction vs C")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q4a_support_vector_fraction.png",
    dpi=300
)

plt.close()

print("\nQ4(a) COMPLETED!")
print("All results saved in:", RESULTS_DIR)
