
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib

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

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True,
    download=False, transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False,
    download=False, transform=transform
)

# Recreate exactly the Q4(a) split
all_indices = np.arange(len(train_dataset))
all_labels = np.array(train_dataset.targets)

train_indices, val_indices = train_test_split(
    all_indices,
    test_size=5000,
    random_state=SEED,
    stratify=all_labels
)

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
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=False
)
val_loader = DataLoader(
    val_subset, batch_size=BATCH_SIZE, shuffle=False
)

# -----------------------------------
# 2. Load frozen autoencoder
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

# -----------------------------------
# 3. Extract representations
# -----------------------------------
def extract_features(loader):
    features = []
    labels = []

    with torch.no_grad():
        for images, targets in loader:
            encoded = autoencoder.encoder(
                images.to(DEVICE)
            )
            features.append(encoded.cpu().numpy())
            labels.append(targets.numpy())

    return np.concatenate(features), np.concatenate(labels)


print("Extracting features...")

X_train, y_train = extract_features(train_loader)
X_val, y_val = extract_features(val_loader)
X_test, y_test = extract_features(test_loader)

# Load the exact scaler and selected SVM from Q4(a)
scaler = joblib.load(
    f"{RESULTS_DIR}/q4a_scaler.pkl"
)

model = joblib.load(
    f"{RESULTS_DIR}/q4a_best_svm.pkl"
)

X_train_scaled = scaler.transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------
# 4. Find difficult class pairs
# -----------------------------------
val_predictions = model.predict(X_val_scaled)

cm = confusion_matrix(
    y_val, val_predictions, labels=np.arange(10)
)

confusion_pairs = []

for i in range(10):
    for j in range(i + 1, 10):
        count = cm[i, j] + cm[j, i]

        confusion_pairs.append({
            "Class_1": i,
            "Class_2": j,
            "Pair": f"{class_names[i]} vs {class_names[j]}",
            "Confusion_Count": int(count)
        })

pairs_df = pd.DataFrame(confusion_pairs)
pairs_df = pairs_df.sort_values(
    "Confusion_Count", ascending=False
)

top_pairs = pairs_df.head(3).copy()

print("\nTOP THREE DIFFICULT CLASS PAIRS")
print(top_pairs.to_string(index=False))

pairs_df.to_csv(
    f"{RESULTS_DIR}/q4b_all_class_pairs.csv",
    index=False
)

top_pairs.to_csv(
    f"{RESULTS_DIR}/q4b_top_three_pairs.csv",
    index=False
)

# -----------------------------------
# 5. Pair-specific SVM analysis
# -----------------------------------
pair_results = []
support_image_groups = []
boundary_image_groups = []

for _, row in top_pairs.iterrows():

    class_1 = int(row["Class_1"])
    class_2 = int(row["Class_2"])

    print(
        f"\nAnalysing {class_names[class_1]} "
        f"vs {class_names[class_2]}"
    )

    # Training samples belonging to this pair
    train_mask = np.isin(
        y_train, [class_1, class_2]
    )

    X_pair_train = X_train_scaled[train_mask]
    y_pair_train = y_train[train_mask]

    # Fit a binary pair-specific RBF SVM
    pair_model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )

    pair_model.fit(X_pair_train, y_pair_train)

    # Identify support vectors
    support_indices = pair_model.support_

    pair_original_indices = np.where(train_mask)[0]
    original_support_indices = pair_original_indices[
        support_indices
    ]

    support_images = []

    for idx in original_support_indices[:8]:
        dataset_index = selected_train[idx]
        image, _ = train_dataset[dataset_index]
        support_images.append(image)

    # Test images belonging to this pair
    test_mask = np.isin(
        y_test, [class_1, class_2]
    )

    X_pair_test = X_test_scaled[test_mask]
    y_pair_test = y_test[test_mask]

    pair_test_indices = np.where(test_mask)[0]

    # Absolute distance from binary decision boundary
    decision_scores = pair_model.decision_function(
        X_pair_test
    )

    distances = np.abs(decision_scores)

    nearest_order = np.argsort(distances)[:8]

    boundary_images = []

    for idx in nearest_order:
        image, _ = test_dataset[
            int(pair_test_indices[idx])
        ]
        boundary_images.append(image)

    predictions = pair_model.predict(X_pair_test)

    pair_accuracy = np.mean(
        predictions == y_pair_test
    ) * 100

    support_count = len(support_indices)

    pair_results.append({
        "Pair": row["Pair"],
        "Confusion_Count": int(row["Confusion_Count"]),
        "Pair_SVM_Accuracy": pair_accuracy,
        "Support_Vector_Count": support_count,
        "Mean_Nearest_Boundary_Distance":
            float(np.mean(distances[nearest_order]))
    })

    support_image_groups.append(support_images)
    boundary_image_groups.append(boundary_images)

    print("Pair accuracy:", f"{pair_accuracy:.2f}%")
    print("Support vectors:", support_count)
    print(
        "Mean nearest boundary distance:",
        f"{np.mean(distances[nearest_order]):.4f}"
    )

# -----------------------------------
# 6. Save pair analysis table
# -----------------------------------
pair_results_df = pd.DataFrame(pair_results)

pair_results_df.to_csv(
    f"{RESULTS_DIR}/q4b_pair_analysis.csv",
    index=False
)

print("\nPAIR ANALYSIS RESULTS")
print(pair_results_df.to_string(index=False))

# -----------------------------------
# 7. Plot confusion matrix
# -----------------------------------
plt.figure(figsize=(10, 8))

plt.imshow(cm, interpolation="nearest")
plt.title("Q4(b): Validation Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(10), class_names,
    rotation=45, ha="right"
)
plt.yticks(np.arange(10), class_names)

plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q4b_confusion_matrix.png",
    dpi=300
)
plt.close()

# -----------------------------------
# 8. Visualise support vectors
# -----------------------------------
for pair_number, images in enumerate(support_image_groups):

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for ax, image in zip(axes.flat, images):
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.axis("off")

    pair_name = top_pairs.iloc[pair_number]["Pair"]
    fig.suptitle(f"Support Vectors: {pair_name}")
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/q4b_support_vectors_{pair_number + 1}.png",
        dpi=300
    )
    plt.close()

# -----------------------------------
# 9. Visualise nearest boundary images
# -----------------------------------
for pair_number, images in enumerate(boundary_image_groups):

    fig, axes = plt.subplots(2, 4, figsize=(10, 5))

    for ax, image in zip(axes.flat, images):
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.axis("off")

    pair_name = top_pairs.iloc[pair_number]["Pair"]
    fig.suptitle(f"Nearest Boundary Images: {pair_name}")
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/q4b_boundary_images_{pair_number + 1}.png",
        dpi=300
    )
    plt.close()

print("\nQ4(b) COMPLETED!")
print("Results saved in:", RESULTS_DIR)
