# Cyberbullying and Hate Speech Detection

Classifying social media posts as **normal**, **offensive** or **hate speech**, comparing five deep learning models: Text-CNN, LSTM, Bi-LSTM, BERT and RoBERTa.

> **Content warning:** the dataset contains abusive and hateful language.

## Dataset

[HateXplain](https://github.com/hate-alert/HateXplain): 20,148 posts from Twitter and Gab, each labelled by three annotators. Labels are combined by majority vote.

| Class | Posts |
|---|---|
| Normal | 8,153 |
| Hate speech | 6,234 |
| Offensive | 5,761 |

## Method

1. Combine the annotators' labels by majority vote
2. Clean the text: lowercase, remove URLs and non-letter characters
3. Split into 80% training and 20% validation, keeping class proportions
4. Train each model on the original classes, and again with random oversampling

## Results

Validation accuracy after the last epoch, on the original class balance:

| Model | Epochs | Accuracy |
|---|---|---|
| RoBERTa | 3 | **67.9%** |
| BERT | 3 | 66.8% |
| Text-CNN | 8 | 59.7% |
| Bi-LSTM | 15 | 56.6% |
| LSTM | 15 | 40.5% |

![Validation accuracy per epoch](figures/accuracy_without_oversampling.png)

The two pretrained transformers did best. The plain LSTM did not learn beyond predicting the largest class.

*Note: the oversampling results in the draft paper and in notebook 02 are preliminary and under revision.*

## Repository

```
notebooks/
  01_without_oversampling.ipynb    Original class balance
  02_with_oversampling.ipynb       Oversampling, first version
  03_oversampling_revised.ipynb    Oversampling, revised version (results to be added)
paper/                             Draft paper (PDF)
figures/                           Result charts
requirements.txt
```

## How to run

Open a notebook in Google Colab with a GPU, or install the packages locally with `pip install -r requirements.txt`. Notebook 03 downloads the dataset itself. Notebooks 01 and 02 expect a `hateXplain.csv` file.

## Authors

- [Mehrin Afroz Lopa](https://github.com/M-A-Lopa)
- [Paromita Paul Katha](https://github.com/Paromita44)

Department of Computer Science and Engineering, BRAC University

## Dataset citation

Mathew et al., "HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection", AAAI 2021.
