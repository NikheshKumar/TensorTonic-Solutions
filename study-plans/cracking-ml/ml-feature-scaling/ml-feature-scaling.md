# Feature Scaling & Normalization

Feature scaling is one of the most important preprocessing steps in machine learning. Raw features often have wildly different ranges - for instance, age (0-100) vs. income (0-1,000,000). Without scaling, features with large magnitudes dominate distance calculations and gradient updates, leading to poor model performance. Understanding when and how to apply each scaling method is a fundamental skill for any ML practitioner.

---

## Why Feature Scaling Matters

Many ML algorithms are sensitive to the scale of input features:

- **Gradient-based methods** (linear regression, neural networks, logistic regression): features with larger scales produce larger gradients, causing the optimizer to oscillate along those dimensions. Scaling ensures balanced gradient magnitudes across all features, leading to faster and more stable convergence.
- **Distance-based methods** (k-NN, k-means, SVM with RBF kernel): the Euclidean distance is dominated by features with the widest range. A feature ranging from 0 to 1000 contributes far more to the distance than one ranging from 0 to 1.
- **Regularization** (L1, L2): penalizes large weights. If features are on different scales, the regularization penalty is uneven - features with small magnitudes need large weights to contribute, and those weights get penalized more heavily.
- **Algorithms unaffected by scaling**: decision trees, random forests, and gradient boosted trees split on individual features independently, so they are invariant to monotonic transformations of features.

---

## Min-Max Scaling

Min-Max scaling linearly maps each feature to the interval $[0, 1]$ using the formula:

$$
x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}
$$

The minimum value maps to 0 and the maximum to 1, with all other values distributed proportionally between them.

**Strengths**: preserves the original distribution shape; bounded output is useful for algorithms that expect inputs in a fixed range (e.g., neural networks with sigmoid activations).

**Weaknesses**: highly sensitive to outliers. A single extreme value compresses all other values into a narrow band. For example, if most values are in [0, 100] but one outlier is 10,000, the scaled values for the majority cluster near 0.

**Edge case**: when a feature is constant (max equals min), the denominator is zero. The standard approach is to return 0 for all values in that feature column.

---

## Z-Score Standardization

Z-Score standardization (also called standard scaling) centers each feature at zero mean and scales to unit variance:

$$
x' = \frac{x - \mu}{\sigma}
$$

where $\mu$ is the feature mean and $\sigma$ is the population standard deviation (ddof=0).

The result tells you how many standard deviations each observation is from the mean. A value of +2.0 means the observation is two standard deviations above the mean.

**Strengths**: works well when the data is approximately Gaussian. Does not bound the output to a fixed range, which makes it more robust to outliers than min-max scaling.

A very large outlier can still affect the mean and standard deviation.

**Edge case**: when a feature has zero variance (all values identical), the standard deviation is zero. Return 0 for all values to avoid division by zero.

---

## Robust Scaling

The exercise ends with min-max scaling and standardization. Robust scaling and row normalization below illustrate how changing the definition of scale affects the result.

Robust scaling uses statistics that are resistant to outliers - the median and the interquartile range (IQR):

$$
x' = \frac{x - \text{median}}{Q_3 - Q_1}
$$

where $Q_1$ is the 25th percentile and $Q_3$ is the 75th percentile. The IQR measures the spread of the middle 50% of the data.

The median and quartiles are less sensitive to a few extreme observations than the mean and standard deviation.

**Weaknesses**: does not produce data with a specific mean or variance. The output range is unbounded and depends on the distribution shape.

**Zero interquartile range.** For $[0,0,0,0,5]$, the median and both quartiles are zero. Using a denominator of one leaves the final value at 5. Only observations equal to the median become zero.

---

## L2 Normalization

L2 normalization scales each **row** (sample) so that its Euclidean norm equals 1:

$$
\hat{x} = \frac{x}{\|x\|_2} = \frac{x}{\sqrt{\sum_j x_j^2}}
$$

Unlike the previous methods that operate column-wise (per feature), L2 normalization operates row-wise (per sample). After normalization, each sample lies on the unit hypersphere.

**Use cases**: text classification with TF-IDF vectors, cosine similarity computations, and any setting where the direction of the feature vector matters more than its magnitude.

**Edge case**: if a row has zero norm (all zeros), return the zero vector unchanged to avoid division by zero.

---

## Choosing the Right Method

The choice depends on your data characteristics and the downstream algorithm:

- **Min-Max**: use when features need to be in a bounded range (e.g., image pixel values, neural network inputs). Avoid with outlier-heavy data.
- **Z-Score**: the default choice for most ML pipelines. Works well with linear models, SVMs, and neural networks. Assumes roughly Gaussian features.
- **Robust**: use when the data has outliers that you want to keep (not remove). Good for datasets with skewed distributions.
- **L2 Norm**: use when the angle (direction) of the feature vector matters, not its length. Standard for text and information retrieval.

A critical practice: always fit scaling parameters (min, max, mean, std, etc.) on the **training set only**, then apply the same transformation to the test set. Fitting on the entire dataset causes data leakage.

---

## Common Interview Follow-ups

- **Q: When should you NOT scale features?**
  A: Tree-based models (decision trees, random forests, gradient boosted trees) are invariant to monotonic feature transformations because they split on thresholds. Scaling does not affect the split quality. Also, features that are already on a meaningful scale (e.g., binary indicators) should generally not be scaled.

- **Q: What happens if you fit the scaler on the test set?**
  A: This causes data leakage. The model indirectly gets information about the test distribution through the scaling parameters. For example, the test set's min and max influence the scaled training values, making cross-validation scores overly optimistic. Always fit on train, transform both train and test.

- **Q: How does feature scaling affect regularization?**
  A: Without scaling, features with large magnitudes naturally have small weights, while features with small magnitudes need large weights. L2 regularization penalizes large weights uniformly, so it disproportionately shrinks the weights of small-scale features. Scaling ensures equal treatment across all features.

- **Q: What is the difference between normalization and standardization?**
  A: These terms are used inconsistently in practice. Strictly, "normalization" rescales values to a bounded range (like [0,1] via min-max), while "standardization" transforms to zero mean and unit variance (z-score). "L2 normalization" scales vectors to unit norm. In interviews, always clarify which specific transformation is meant.

- **Q: Can you apply different scaling methods to different features?**
  A: Yes, and sometimes you should. For example, you might use robust scaling for features with outliers and z-score for well-behaved Gaussian features. Scikit-learn's ColumnTransformer lets you apply different transformers to different columns in a single pipeline.

---