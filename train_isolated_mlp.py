import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the extracted Bengali HOG features
X = np.load("X_isolated_hog.npy")
y = np.load("y_isolated_labels.npy")
print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} HOG features, {len(np.unique(y))} classes.\n")

# 2. Stratified 80/20 split (keeps every Bengali character balanced in train & test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Standardize features (fit ONLY on train to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Configure and train the MLP with Backpropagation
mlp = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    solver="adam",
    alpha=0.001,               # L2 regularization
    batch_size=128,
    learning_rate_init=0.001,
    max_iter=150,
    early_stopping=True,       # Automatically halts before overfitting
    validation_fraction=0.1,
    n_iter_no_change=10,
    random_state=42,
    verbose=True
)

print("Starting Backpropagation training...")
mlp.fit(X_train_scaled, y_train)

# 5. Evaluate on both Train and Unseen Test sets
train_acc = accuracy_score(y_train, mlp.predict(X_train_scaled)) * 100
y_pred = mlp.predict(X_test_scaled)
test_acc = accuracy_score(y_test, y_pred) * 100

print(f"\nTraining Accuracy : {train_acc:.2f}%")
print(f"Test Accuracy     : {test_acc:.2f}%\n")
print("Classification Report (Summary):")
print(classification_report(y_test, y_pred, zero_division=0))

# 6. Save the trained model and scaler for IndicSTR12 integration
joblib.dump(mlp, "bengali_mlp_model.pkl")
joblib.dump(scaler, "hog_scaler.pkl")
print("Saved trained model to 'bengali_mlp_model.pkl' and 'hog_scaler.pkl'.")

# 7. Plot and save the Backpropagation Loss Curve
plt.figure(figsize=(8, 5))
plt.plot(mlp.loss_curve_, linewidth=2, color="navy")
plt.title("MLP Backpropagation Training Loss Curve")
plt.xlabel("Iteration (Epoch)")
plt.ylabel("Cross-Entropy Loss")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("training_loss_curve.png", dpi=150)
plt.close()

# 8. Plot and save the Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
plt.title(f"Bengali Character Confusion Matrix (Test Accuracy: {test_acc:.2f}%)")
plt.xlabel("Predicted Class ID")
plt.ylabel("True Class ID")
plt.tight_layout()
plt.savefig("isolated_confusion_matrix.png", dpi=150)
plt.close()

print("Saved 'training_loss_curve.png' and 'isolated_confusion_matrix.png'.")