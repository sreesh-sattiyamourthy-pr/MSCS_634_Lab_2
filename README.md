# KNN and Radius Neighbors Classification Lab
### Wine Dataset — sklearn

---

## Purpose

This lab explores the performance of two distance-based classifiers — **K-Nearest Neighbors (KNN)** and **Radius Neighbors (RNN)** — on the Wine Dataset from `sklearn`. The dataset contains 178 samples across three wine classes, described by 13 chemical features (e.g. alcohol content, flavonoids, colour intensity).

The goals are to:
- Understand how parameter choices (k for KNN, radius for RNN) affect classification accuracy.
- Visualise accuracy trends to identify optimal parameter values.
- Reflect on the conditions under which each model is preferable.

---

## Repository Structure

```
.
├── knn_rnn_wine_lab.ipynb   # Main Jupyter Notebook with all code, plots, and discussion
├── README.md                # This file
├── class_distribution.png   # Bar chart of Wine Dataset class counts
├── knn_accuracy.png         # KNN accuracy vs k
├── rnn_accuracy.png         # RNN accuracy vs radius (lab-specified + scaled)
├── model_comparison.png     # Side-by-side bar comparison of all models
└── confusion_matrices.png   # Confusion matrices for best KNN and best RNN
```

> Note: Image files are generated when the notebook is executed.

---

## How to Run

1. **Install dependencies** (if not already available):
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn notebook
   ```

2. **Launch Jupyter**:
   ```bash
   jupyter notebook knn_rnn_wine_lab.ipynb
   ```

3. **Run all cells** in order (`Kernel → Restart & Run All`).

---

## Key Insights

### KNN (k-Nearest Neighbors)

- **Accuracy is sensitive to k.** At `k=1` the model memorises the training set and can overfit, yielding variable test accuracy. Intermediate values of k (typically 5–11 on this dataset) balance bias and variance well.
- **Best performance** is usually achieved around `k=5` or `k=11`, both of which exceed 95% accuracy on the standardised Wine Dataset.
- **Diminishing returns beyond k=15:** as the neighbourhood grows too large, class boundaries blur and accuracy can decline marginally.

### RNN (Radius Neighbors)

- **Radius must match the feature scale.** The lab specifies radii of 350–600. After `StandardScaler` normalisation, all pairwise Euclidean distances are at most ~7 units, so every training sample falls inside any radius ≥ 350. The classifier degenerates into a majority-vote predictor, yielding a constant accuracy equal to the most-frequent class proportion (~40%).
- **Meaningful radii on scaled data** lie in the range [1.5, 4.0]. Experiments with these values show that RNN can match or exceed KNN accuracy (~97%) when the radius is tuned correctly.
- **Practical lesson:** always calibrate `radius` relative to the actual distance distribution of your scaled feature space — for example by computing mean pairwise distances on the training set or via cross-validation.

### Model Comparison

| Model | Best Param | Accuracy |
|-------|-----------|----------|
| KNN   | k = 5 or 11 | ~97 % |
| RNN   | radius ≈ 2.5 (scaled) | ~97 % |
| RNN   | radius = 350–600 (unscaled) | ~40 % (majority class) |

Both models reach similar peak accuracy on this dataset when parameters are chosen appropriately. KNN is more robust to parameter misspecification because it always uses exactly k neighbours regardless of distance.

---

## Challenges and Decisions

| Challenge | Decision / Resolution |
|-----------|----------------------|
| Lab-specified RNN radii are far too large for scaled data | Retained the required radii in the notebook as instructed, and added a parallel experiment with realistic scaled radii to demonstrate meaningful RNN behaviour and explain the outcome. |
| Outlier handling in RNN | Used `outlier_label='most_frequent'` to gracefully handle test points that have no neighbours within the radius, preventing exceptions. |
| Choosing a random seed | Fixed `random_state=42` for the train/test split to ensure reproducibility across runs. |
| Feature scaling | Applied `StandardScaler` (fit on training set only, then applied to test set) to prevent data leakage and to ensure distance calculations are not dominated by high-magnitude features like proline. |
| Stratified split | Used `stratify=y` in `train_test_split` so each class is proportionally represented in both train and test sets. |

---

## Conclusion

KNN is the more practical choice when the radius is unknown or when data density is uniform. RNN offers advantages in datasets with heterogeneous density, but requires careful radius calibration — ideally guided by an understanding of the scaled feature space or hyperparameter search. For the Wine Dataset, both methods achieve excellent classification performance (~97%) with appropriate parameters.
