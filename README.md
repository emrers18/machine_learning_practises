# 🤖 Makine Öğrenmesi Pratikleri

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Makine öğrenmesinin temel algoritmalarını uygulayarak öğrenmek için hazırladığım çalışmalar. Gözetimli, gözetimsiz ve pekiştirmeli öğrenmeden model değerlendirme ve regularization'a kadar her konu için küçük, bağımsız örnekler ve uçtan uca durum çalışmaları içerir.

## 📚 İçindekiler

- [Gözetimli Öğrenme](#-gözetimli-öğrenme)
- [Gözetimsiz Öğrenme](#-gözetimsiz-öğrenme)
- [Boyut İndirgeme](#-boyut-i̇ndirgeme)
- [Model Seçimi ve Regularization](#-model-seçimi-ve-regularization)
- [Pekiştirmeli Öğrenme](#-pekiştirmeli-öğrenme)
- [Durum Çalışmaları](#-durum-çalışmaları)
- [Kurulum](#-kurulum)

## 🎯 Gözetimli Öğrenme

### Sınıflandırma

| Algoritma | Dosya | Veri Seti |
|---|---|---|
| K-En Yakın Komşu (KNN) | [KNN.py](KNN.py) | Breast Cancer |
| Karar Ağaçları | [decision_trees.py](decision_trees.py) | Iris |
| Karar Ağacı Karar Sınırları (özellik çiftleri) | [decision_trees_feature_selection.py](decision_trees_feature_selection.py) | Iris |
| Random Forest | [random_forest.py](random_forest.py) | Olivetti Faces |
| Lojistik Regresyon | [logistic_regression.py](logistic_regression.py) | UCI Heart Disease |
| Destek Vektör Makineleri (SVM) | [SVM.py](SVM.py) | Digits |
| Naive Bayes | [naive_bayes.py](naive_bayes.py) | Iris |
| Sınıflandırıcı Karşılaştırması | [classification_model_comparision.py](classification_model_comparision.py) | Sentetik |

### Regresyon

| Algoritma | Dosya | Veri Seti |
|---|---|---|
| Lineer Regresyon | [lineer_regression.py](lineer_regression.py) | Sentetik |
| Lineer Regresyon (tek özellik) | [lineer_regression_example.py](lineer_regression_example.py) | Diabetes |
| Çoklu Lineer Regresyon | [multiple_lineer_regression.py](multiple_lineer_regression.py) | Diabetes |
| Polinom Regresyon | [supervised_learning.py](supervised_learning.py) | California Housing |
| KNN Regresyon | [KNN_regression.py](KNN_regression.py) | Sentetik |
| Karar Ağacı Regresyon | [decision_trees_regression.py](decision_trees_regression.py) | Diabetes |
| Karar Ağacı Derinlik Karşılaştırması | [decision_trees_example.py](decision_trees_example.py) | Sentetik |
| Random Forest Regresyon | [random_forest_regression.py](random_forest_regression.py) | California Housing |

## 🔍 Gözetimsiz Öğrenme

| Konu | Dosya |
|---|---|
| K-Means | [k_means_clustering.py](k_means_clustering.py) |
| Hiyerarşik Kümeleme ve Dendrogram | [hierarchical_clustering.py](hierarchical_clustering.py) |
| DBSCAN | [dbscan_clustering.py](dbscan_clustering.py) |
| Kümeleme Algoritmaları Karşılaştırması | [clustering_algorithms.py](clustering_algorithms.py) |
| Müşteri Segmentasyonu | [unsupervised_learning.py](unsupervised_learning.py) |

## 📉 Boyut İndirgeme

| Konu | Dosya | Veri Seti |
|---|---|---|
| PCA | [PCA.py](PCA.py) | Iris |
| LDA | [LDA.py](LDA.py) | MNIST |
| PCA ve LDA Karşılaştırması | [LDA_PCA_example.py](LDA_PCA_example.py) | Iris |
| t-SNE | [TSNE.py](TSNE.py) | MNIST |

## ⚙️ Model Seçimi ve Regularization

| Konu | Dosya |
|---|---|
| Cross Validation | [cross_validation.py](cross_validation.py) |
| K-Fold ve Leave-One-Out | [kfold_leaveoneout_cv.py](kfold_leaveoneout_cv.py) |
| Grid Search ve Random Search | [GridSearch_RandomSearch_HyperparameterTuning.py](GridSearch_RandomSearch_HyperparameterTuning.py) |
| Ridge (L2) ve Lasso (L1) | [L1_L2_Regularization.py](L1_L2_Regularization.py) |
| Elastic Net | [elasticnet_regularization.py](elasticnet_regularization.py) |

## 🎮 Pekiştirmeli Öğrenme

| Konu | Dosya | Ortam |
|---|---|---|
| Q-Learning | [q-learning.py](q-learning.py) | FrozenLake |
| Q-Learning (epsilon-greedy) | [q-learning_example.py](q-learning_example.py) | Taxi |

## 🧪 Durum Çalışmaları

| Çalışma | Notebook | Kapsam |
|---|---|---|
| 🚢 Titanic Hayatta Kalma Tahmini | [Notebook](3_8_GozetimliOgrenmeDurumCalismasi1.ipynb) | EDA, aykırı ve eksik değer analizi, özellik mühendisliği, Grid Search, ensemble |
| 💧 Su Kalitesi Analizi | [Notebook](ModelSecimiveDegerlendirmeDurumCalismasi.ipynb) | EDA, normalizasyon, Decision Tree, Random Forest, Randomized Search |
| ❤️ Kalp Krizi Tahmini | [Notebook](8_3_RegularizationDurumCalismasi.ipynb) | EDA, standardizasyon, Lojistik Regresyon, ROC eğrisi, L1/L2 |

## 🚀 Kurulum

```bash
git clone https://github.com/<kullanici-adi>/<repo-adi>.git
cd <repo-adi>
pip install numpy pandas matplotlib seaborn scipy scikit-learn scikit-image jupyter ipython plotly missingno nbformat "gymnasium[toy-text]" tqdm ucimlrepo
```

Bir örneği çalıştırmak için:

```bash
python KNN.py
```

Durum çalışmaları için:

```bash
jupyter notebook
```

> **Not:** Bazı veri setleri (MNIST, California Housing, Olivetti Faces, UCI Heart Disease) ilk çalıştırmada internetten indirilir.
