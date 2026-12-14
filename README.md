# Music Genre Preference Prediction

A beginner-friendly supervised machine learning project that predicts a listener's preferred music genre using demographic information and musical preferences. The project explores the complete workflow from data preparation and decision tree training to evaluation, model persistence and visualization.

## Project overview

- **Algorithm:** Decision Tree Classifier (scikit-learn)
- **Dataset:** 1,000 synthetic listener records, 8 input features and 5 balanced genre classes
- **Train/test split:** 80/20 (800 training records, 200 test records)
- **Reproducible test accuracy:** 77% (154 out of 200 correct predictions)
- **Purpose:** Learning multiclass classification and model evaluation

## Dataset

The `music_genre.csv` dataset contains 200 records per genre: Acoustic, Classical, Dance, HipHop and Jazz. It contains no missing values. The data is synthetic, generated with overlapping genre-specific preference patterns, and is not collected from real listeners.

| Column | Description |
| --- | --- |
| `number` | Record identifier; excluded from training |
| `age` | Listener age |
| `gender` | Binary demographic encoding (0 or 1) |
| `preferred_tempo_bpm` | Preferred tempo in beats per minute |
| `preferred_energy` | Preferred music intensity (0–1) |
| `preferred_acousticness` | Preference for acoustic sounds (0–1) |
| `preferred_instrumentalness` | Preference for instrumental music (0–1) |
| `preferred_danceability` | Preference for danceable music (0–1) |
| `preferred_vocal_intensity` | Preference for prominent vocals (0–1) |
| `genre` | Target label |

## Technologies

Python, Pandas, NumPy, scikit-learn, Joblib, Jupyter Notebook and Graphviz (for optional diagram rendering).

## Repository structure

Suggested filenames (rename uploaded copies if necessary):

```text
music-genre-prediction/
├── README.md
├── ML_model_trainig.ipynb
├── music_genre.csv
├── music-recommendation.dot
└── stored-music-set.joblib
```

The DOT file and Joblib model can be regenerated using the instructions below.

## Getting started

Install the Python dependencies in your environment:

```bash
python -m pip install pandas numpy scikit-learn joblib notebook
```

Open the project folder in VS Code or launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `ML_model_trainig.ipynb`. Use the following corrected workflow to train, evaluate and save a fresh model, then run the notebook from top to bottom.

```python
import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv('music_genre.csv')
x = df.drop(columns=['number', 'genre'])
y = df['genre']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(random_state=42)
model.fit(x_train, y_train)

predictions = model.predict(x_test)
print('Test accuracy:', accuracy_score(y_test, predictions))

joblib.dump(model, 'stored-music-set.joblib')

export_graphviz(
    model,
    out_file='music-recommendation.dot',
    feature_names=x.columns.tolist(),
    class_names=model.classes_.tolist(),
    filled=True,
    rounded=True,
    max_depth=2,
    impurity=False,
    precision=3
)
```

## Example prediction

After regenerating the saved model, load it and supply all eight input features in the training order:

```python
import pandas as pd
import joblib

model = joblib.load('stored-music-set.joblib')
listener = pd.DataFrame(
    [[24, 0, 100, 0.94, 1, 1, 0.54, 0.44]],
    columns=model.feature_names_in_
)
print(model.predict(listener)[0])
```

Only load Joblib files from trusted sources.

## Model performance

| Metric | Result |
| --- | ---: |
| Training accuracy | 100% |
| Held-out test accuracy | 77% |
| Balanced-class baseline | 20% |

Results above were obtained by retraining an unrestricted decision tree with the reproducible configuration shown here. The earlier notebook records 79% from a different training configuration. Results may vary with library versions or split settings. The train/test gap suggests overfitting.

## Decision tree visualization

The DOT export uses `max_depth=2` to display the first three levels of the fitted tree. This is a visualization setting only; the underlying model remains unchanged. Hidden branches are represented by placeholders.

View the DOT file with a Graphviz preview extension in VS Code. Alternatively, install Graphviz on your system and run:

```bash
dot -Tpng music-recommendation.dot -o music-recommendation.png
```

## Limitations and future improvements

- The dataset is synthetic; the reported score measures simulated patterns, not real-world music preferences.
- Musical taste is subjective and cannot be reliably inferred from age or gender alone.
- The unrestricted decision tree shows signs of overfitting.
- Future work: add confusion matrix, precision, recall, macro F1-score and cross-validation; tune tree depth using training-only validation; compare with Random Forest; evaluate real listener data; and build a FastAPI or Streamlit interface.

## Learning outcomes

This project demonstrates data exploration, feature selection, supervised multiclass classification, train/test splitting, accuracy evaluation, decision tree interpretation and model serialization.
