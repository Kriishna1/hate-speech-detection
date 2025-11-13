## Hate Speech Detection using Deep Learning

Professional README for the Jupyter notebook: `Hate_Speech_Detection_using_Deep_Learning.ipynb`

---

## Overview

This repository contains an end-to-end notebook for detecting hate speech using deep learning (TensorFlow / Keras). The notebook demonstrates data loading, preprocessing (lowercasing, punctuation removal, stopword removal, lemmatization), tokenization and padding, model building (Embedding + Bidirectional LSTM + dense layers), training with callbacks, and evaluation.

The notebook file is: `Hate_Speech_Detection_using_Deep_Learning.ipynb`

## Project contract (short)
- Input: CSV dataset of tweets (column names expected: `tweet`, `class`).
- Output: Trained multi-class classifier producing probabilities for 3 classes (e.g., hate, offensive, neither) and evaluation metrics/plots.
- Success criteria: Reproducible training run in the notebook producing a trained model and validation accuracy (not fixed here, depends on dataset and hyperparameters).

## Files in this repository
- `Hate_Speech_Detection_using_Deep_Learning.ipynb` — Primary notebook that performs data prep, training and evaluation.

## Dataset

Place your CSV dataset in the environment and update the notebook path. The notebook example loads:

`/content/Dataset---Hate-Speech-Detection-using-Deep-Learning (1).csv`

Make sure the CSV contains at least the following columns:
- `tweet` (text),
- `class` (integer labels, 0/1/2 expected in the notebook).

If you rename or move the file, update the path in the notebook cell that calls `pd.read_csv()`.

## Requirements

Suggested Python packages (a minimal `requirements.txt`):

```
numpy
pandas
matplotlib
seaborn
scikit-learn
nltk
wordcloud
tensorflow
keras
```

PowerShell quick setup (recommended using a virtualenv):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Alternative (conda):

```powershell
conda create -n hate-detect python=3.10 -y; conda activate hate-detect; pip install -r requirements.txt
```

## How to run the notebook

1. Activate your Python environment (see above).  
2. Install the requirements.  
3. Launch Jupyter Lab / Notebook in the project directory:

```powershell
jupyter lab
```

4. Open `Hate_Speech_Detection_using_Deep_Learning.ipynb` and run cells top to bottom.  

Notes and tips:
- The notebook downloads NLTK resources (stopwords, wordnet). Ensure internet access the first time you run it.
- Adjust `max_words`, `max_len`, and padding/truncation lengths in the tokenizer/model cells if you change the dataset.

## Key notebook sections (what to expect)
- Imports and NLTK downloads
- Data loading and initial EDA (pie charts, wordclouds)
- Preprocessing functions: lowercasing, punctuation removal, stopword removal, lemmatization
- Class balancing / sampling to build `balanced_df`
- Train / validation split + one-hot encoding of targets
- Tokenizer creation, sequences, and padding
- Model architecture: Embedding -> BiLSTM -> Dense -> BatchNorm -> Dropout -> Dense(softmax)
- Callbacks: EarlyStopping and ReduceLROnPlateau
- Training and plotting training history
- Evaluation on validation set

## Diagrams (Mermaid)

### Data pipeline

```mermaid
graph LR
  A[Raw CSV dataset] --> B[Preprocessing]
  B --> B1[Lowercase]
  B --> B2[Remove punctuation]
  B --> B3[Remove stopwords + lemmatize]
  B --> C[Tokenization & sequences]
  C --> D[Padding / truncating]
  D --> E[Train / Validation split]
  E --> F[Model training & callbacks]
  F --> G[Evaluation & visualization]
```

### Model architecture

```mermaid
graph LR
  Input[Input: padded sequences (max_len)] --> Embedding[Embedding layer]
  Embedding --> BiLSTM[Bidirectional LSTM (16 units)]
  BiLSTM --> Dense512[Dense (512, relu) + L1 regularization]
  Dense512 --> BatchNorm[BatchNormalization]
  BatchNorm --> Dropout[Dropout (0.3)]
  Dropout --> Output[Dense (3, softmax) - class probabilities]
```

### Training flow and callbacks

```mermaid
sequenceDiagram
  participant U as User / Notebook
  participant M as Model
  participant CB as Callbacks
  U->>M: model.fit(X_train_padded, Y_train, validation_data=(X_val_padded,Y_val))
  M->>CB: monitor val_loss / val_accuracy
  CB-->>M: reduce LR on plateau or early stop (restore best)
  M-->>U: training history + best weights
```

## Modeling notes and hyperparameters
- Example values used in the notebook: `max_words` (5000 or 10000 in different cells), `max_len` (50 or 100 in some cells). Keep these consistent when running.
- Embedding output_dim = 32 (in notebook example). LSTM units = 16. Dense layer with L1 regularization and 512 units.
- Loss: categorical_crossentropy, optimizer: adam.

Edge cases and suggestions
- Empty or missing tweets: the notebook assumes text exists. Filter or fillna before processing.
- Class imbalance: the notebook demonstrates oversampling/concatenation to create `balanced_df`. Consider alternative techniques: SMOTE (for numeric features), class weights, or careful resampling.
- Long tweets: adjust `max_len` and monitor truncated text loss of information.

## Reproducibility and saving
- To save the trained model in the notebook add:

```python
# after training
model.save('hate_speech_model.h5')
```

Then load with `keras.models.load_model('hate_speech_model.h5')` for inference.

