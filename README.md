# News Category Classification

This project builds a machine learning pipeline to classify news articles into categories using TF-IDF text features and traditional supervised learning models. The dataset contains news headlines and short descriptions from multiple categories, and the goal is to compare different feature extraction strategies and classifiers.

## Data Source

The dataset used in this project is the Kaggle News Category Dataset by Rishabh Misra:

https://www.kaggle.com/datasets/rmisra/news-category-dataset

The file used locally is `data/raw/News_Category_Dataset_v3.json`. To reproduce the project, place the raw file in that location before running the pipeline.

## Project Overview

The project includes:

- Data loading and preprocessing
- Train/test splitting with stratified sampling
- TF-IDF feature extraction
- Model training with Logistic Regression, Random Forest, Naive Bayes, and LinearSVC
- Model comparison using accuracy
- Error analysis using classification reports and confusion matrices
- Visualizations for dataset distribution, text length, model performance, and class-level errors

## Dataset

The dataset used in this project is the News Category Dataset. Each record includes a news category, headline, and short description. During preprocessing, the headline and short description are combined into a single text field.

The dataset contains a clear class imbalance. For example, `POLITICS` has more than 35,000 samples, while smaller categories such as `EDUCATION` have around 1,000 samples.

![Category Distribution](outputs/figures/category_distribution_top20.png)

This imbalance makes classification more difficult because the model has more training examples for large categories and fewer examples for minority categories.

## Text Length Analysis

Most news texts are relatively short because they are based on headlines and short descriptions.

![Text Length Distribution](outputs/figures/text_length_distribution.png)

This is important because short text contains limited context. As a result, categories with similar vocabulary are harder to separate.

## Methodology

Three TF-IDF feature settings were tested:

- `baseline`: standard TF-IDF
- `stopwords`: TF-IDF with English stopword removal
- `bigram`: TF-IDF with unigram and bigram features

Four models were trained for each TF-IDF setting:

- Logistic Regression
- Random Forest
- Multinomial Naive Bayes
- LinearSVC

## Model Results

The table below shows the final accuracy results.

| TF-IDF | Model | Accuracy |
|---|---:|---:|
| baseline | Logistic | 0.5479 |
| baseline | RandomForest | 0.3766 |
| baseline | NaiveBayes | 0.3681 |
| baseline | LinearSVC | 0.6103 |
| stopwords | Logistic | 0.5459 |
| stopwords | RandomForest | 0.3708 |
| stopwords | NaiveBayes | 0.3975 |
| stopwords | LinearSVC | 0.6044 |
| bigram | Logistic | 0.5554 |
| bigram | RandomForest | 0.3442 |
| bigram | NaiveBayes | 0.4755 |
| bigram | LinearSVC | 0.6065 |

![Model Accuracy Comparison](outputs/figures/model_accuracy_comparison.png)

LinearSVC achieved the highest accuracy overall. This result is expected because support vector machines work well with high-dimensional sparse text representations such as TF-IDF.

Random Forest performed the worst across all feature settings. Random Forest is usually stronger on structured tabular data, but TF-IDF creates sparse text features with many dimensions. This makes tree-based models less suitable for this task.

## Effect of Stopwords and Bigrams

Stopword removal and bigram features did not improve performance over the baseline LinearSVC model.

The best result was:

- `baseline + LinearSVC`: 0.6103

The other LinearSVC results were:

- `stopwords + LinearSVC`: 0.6044
- `bigram + LinearSVC`: 0.6065

This suggests that removing stopwords may have removed useful contextual information. It also suggests that bigram features increased feature complexity without providing enough additional signal to improve accuracy. Since the text is already short and information-dense, the baseline TF-IDF representation was sufficient.

## Day 12 Error Analysis

The confusion matrix shows that most classification errors happen between semantically related categories rather than completely unrelated topics.

![Top 15 Confusion Matrix](outputs/figures/stopwords_LinearSVC_confusion_matrix_top15_categories.png)

### Commonly Confused Categories

`HEALTHY LIVING` and `WELLNESS` are strongly confused. These categories share vocabulary related to health, lifestyle, diet, exercise, mental health, and personal well-being. Even for human readers, the boundary between these two categories can be unclear.

`PARENTING` and `PARENTS` are also frequently confused. Both categories discuss children, family, school, parent-child relationships, and similar domestic topics. The model has difficulty learning a clear separation between these labels because their language is highly overlapping.

`BUSINESS` and `POLITICS` show some confusion as well. Many business articles discuss government policy, taxation, regulation, markets, and the economy. These topics often appear in political news too, so the model sometimes assigns articles to the wrong category.

`BLACK VOICES` and `POLITICS` also overlap. Articles in both categories may discuss social justice, civil rights, elections, inequality, and community issues. The shared political vocabulary makes them harder to distinguish.

### Easier Categories

Some categories are easier to classify because they contain more distinctive vocabulary:

- `SPORTS`: game, team, player, season, score
- `TRAVEL`: hotel, flight, destination, trip, vacation
- `STYLE & BEAUTY`: fashion, makeup, hair, beauty, style
- `HOME & LIVING`: home, decor, kitchen, design, living
- `POLITICS`: election, senate, president, government, policy

These categories have more specific keywords that appear less often in other topics, which helps the model classify them more accurately.

### Error Analysis Conclusion

The main source of error is semantic overlap between categories. The model performs better when a category has unique vocabulary and performs worse when multiple categories describe similar topics. Class imbalance also contributes to this issue because minority classes have fewer examples for the model to learn from.

## Project Structure

```text
new_classifer/
├── data/
│   ├── raw/
│   └── processed/
├── etl/
│   ├── data_pipeline.py
│   └── split_data.py
├── features/
│   └── tfidf.py
├── models/
│   ├── train_logistic.py
│   ├── train_nb.py
│   ├── train_rf.py
│   └── train_svc.py
├── evaluate/
│   ├── metrics.py
│   └── visualize.py
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
└── main.py
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train all models:

```bash
python main.py
```

Generate visualizations and reports:

```bash
python evaluate/visualize.py
```

## Final Conclusion

LinearSVC with baseline TF-IDF produced the best overall performance with an accuracy of 0.6103. The results show that TF-IDF combined with a linear classifier is a strong baseline for text classification. However, the error analysis shows that many mistakes are caused by overlapping category meanings and class imbalance, especially among categories such as `HEALTHY LIVING`, `WELLNESS`, `PARENTING`, and `PARENTS`.
