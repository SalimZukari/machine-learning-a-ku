# Machine Learning A (University of Copenhagen, 2025)

The programming parts of my home assignments in Machine Learning A at the University of Copenhagen
(autumn 2025). Most of each assignment was mathematical proofs and written answers; this repository holds
the code I wrote for the practical questions.

**Tech:** Python, NumPy, pandas, scikit-learn, PyTorch, torchvision, SciPy, Matplotlib

## Contents

| Folder | Topic | Code |
|---|---|---|
| `assignment-2` | Concentration inequalities | `inequalities.py` simulates a million samples of a binomial mean and compares how often it exceeds a threshold with Markov's, Chebyshev's and Hoeffding's bounds |
| `assignment-4` | Classification, differentiable programming | `sleep_classification.py` classifies sleep stages with logistic regression, random forests and k-nearest neighbours tuned with grid search; `differentiable_programming.ipynb` does gradient descent with PyTorch autograd |
| `assignment-5` | Convolutional neural networks | `Sobel_filter.py` applies Sobel edge filters as a PyTorch convolution (results in `sobel-output/`); `torch_2d_convolutions.ipynb` works through 2D convolutions; `Torch_Traffic_Signs_Basic_Template.ipynb` trains a CNN on the German Traffic Sign Recognition Benchmark (43 classes) |
| `assignment-6` | Unsupervised learning | `sleep_pca_kmeans.py` runs PCA on the sleep data (eigenspectrum, components for 90% variance, 2D projection) and clusters it with k-means; `k_means.py` shows how the initial centres change the k-means result |

## Running the code

```bash
pip install numpy pandas scikit-learn torch torchvision scipy matplotlib
python assignment-2/inequalities.py
```

The sleep data (`X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`) was handed out with the
course and is not included, so the sleep scripts need those files next to them. The traffic sign notebook
downloads the GTSRB data itself through `GTSRBTrafficSigns.py`.

## Credits

The notebooks and `GTSRBTrafficSigns.py` are course templates by Christian Igel that I completed and
ran for the assignments.
