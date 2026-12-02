# ======LEVEL 3 – TASK 1: CUSTOMER CHURN======
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
train = pd.read_csv(BASE_DIR /"churn_train.csv")
test = pd.read_csv(BASE_DIR /"churn_test.csv")

print(train.shape, test.shape)
print(train.head())
print(train.dtypes)
print(train.isna().sum().sum())
print(train["Churn"].value_counts())
print(train["Churn"].value_counts(normalize=True).round(3))
print(train["Total day minutes"].corr(train["Total day charge"]))

charge_cols = ["Total day charge", "Total eve charge", "Total night charge", "Total intl charge"]
train = train.drop(columns=charge_cols)
test = test.drop(columns=charge_cols)

for df in (train, test):
    df["International plan"] = (df["International plan"].str.strip() == "Yes").astype(int)
    df["Voice mail plan"] = (df["Voice mail plan"].str.strip() == "Yes").astype(int)
    df["Churn"] = df["Churn"].astype(int)

X_train = train.drop(columns=["Churn"])
y_train = train["Churn"]
X_test = test.drop(columns=["Churn"])
y_test = test["Churn"]

print(X_train.shape, X_test.shape)
print(X_train.dtypes)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

cat_cols = ["State", "Area code"]
bin_cols = ["International plan", "Voice mail plan"]
num_cols = [c for c in X_train.columns if c not in cat_cols + bin_cols]
print(X_train.columns.tolist())
print([c for  c in cat_cols + bin_cols if c not in X_train.columns])
preprocess = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("bin", "passthrough", bin_cols),
])

models ={
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

for name, model in models.items():
    pipe = Pipeline([("Prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(name)
    print(" Accuracy :", round(accuracy_score(y_test, pred), 3))
    print(" Precision:", round(precision_score(y_test, pred), 3))
    print(" Recall   :", round(recall_score(y_test, pred), 3))
    print("F1        :", round(f1_score(y_test,pred), 3))
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

param_grids = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10],
                            "model__class_weight": [None, "balanced"]},
    "Decision Tree": {"model__max_depth": [3, 5, 7, 10, None],
                      "model__min_samples_leaf": [1, 5, 10, 20],
                      "model__class_weight": [None, "balanced"]},
    "Random Forest": {"model__n_estimators": [100, 300],
                      "model__max_depth": [10, 20, None],
                      "model__min_samples_leaf": [1, 2, 5],
                      "model__class_weight": [None, "balanced"]},
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tuned = {}
cv_scores = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    gs = GridSearchCV(pipe, param_grids[name], scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    tuned[name] = gs.best_estimator_
    cv_scores[name] = gs.best_score_
    pred = gs.best_estimator_.predict(X_test)
    print(name, "| best CV F1:", round(gs.best_score_, 3))
    print("  best settings:", {k.replace("model__", ""): v for k, v in gs.best_params_.items()})
    print("  Test: precision", round(precision_score(y_test, pred), 3),
          "recall", round(recall_score(y_test, pred), 3),
          "F1", round(f1_score(y_test, pred), 3))
          
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

best_name = max(cv_scores, key=cv_scores.get)
best = tuned[best_name]
print("Best model (by cross-validation):", best_name)
print(classification_report(y_test, best.predict(X_test), target_names=["Stayed", "Churned"]))

fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=["Stayed", "Churned"], cmap="Blues", ax=ax, colorbar=False)
ax.set_title(best_name + ": confusion matrix")
plt.savefig(BASE_DIR /"confusion_matrix.png")
plt.show()

tn, fp, fn, tp = confusion_matrix(y_test, best.predict(X_test)).ravel()
print("Caught", tp, "of", tp + fn, "leavers; wrongly flagged", fp, "stayers")

names = [n.split("__", 1)[1] for n in best.named_steps["prep"].get_feature_names_out()]
imp = pd.Series(best.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
imp[::-1].plot(kind="barh", color="#264653")
plt.title("Top 10 features")
plt.tight_layout()
plt.savefig(BASE_DIR /"feature_importance.png")
plt.show()
print(imp.round(3))

# ======LEVEL 3 – TASK 2: SENTIMENT ANALYSIS======
import re
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob

posts = pd.read_csv(BASE_DIR /"cleaned_sentiment.csv")
print(posts.shape)
print(posts["Text"].head(5))

tokenizer = RegexpTokenizer(r"[a-z']+")
stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def get_tokens(text):
    words = tokenizer.tokenize(text)
    return [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2]

posts["clean_text"] = posts["Text"].apply(clean_text)
posts["tokens"] = posts["clean_text"].apply(get_tokens)
posts["stems"] = posts["tokens"].apply(lambda words: [stemmer.stem(w) for w in words])

print("Original:", posts["Text"].iloc[0])
print("Cleaned :", posts["clean_text"].iloc[0])
print("Tokens  :", posts["tokens"].iloc[0])
print("Stems   :", posts["stems"].iloc[0])

posts["polarity"] = posts["clean_text"].apply(lambda t: TextBlob(t).sentiment.polarity)
posts["sentiment"] = pd.cut(posts["polarity"], bins=[-1.01, -0.05, 0.05, 1.01],
                            labels=["Negative", "Neutral", "Positive"])
counts = posts["sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"])
print(counts)
print((counts / counts.sum() * 100).round(1))

counts.plot(kind="bar", color=["#2a9d8f", "#adb5bd", "#e76f51"], rot=0, figsize=(6, 4))
plt.title("Sentiment of posts (TextBlob)")
plt.ylabel("Number of posts")
plt.tight_layout()
plt.savefig(BASE_DIR /"sentiment_distribution.png")
plt.show()

try:
    from wordcloud import WordCloud
    have_wc = True
except Exception:
    have_wc = False

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, label in zip(axes, ["Positive", "Neutral", "Negative"]):
    words = [w for toks in posts.loc[posts["sentiment"] == label, "tokens"] for w in toks]
    freq = Counter(words)
    if have_wc and freq:
        wc = WordCloud(width=700, height=450, background_color="white", max_words=80).generate_from_frequencies(freq)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
    else:
        top = freq.most_common(10)
        ax.barh([w for w, _ in top][::-1], [c for _, c in top][::-1])
    ax.set_title(label + " posts")
plt.tight_layout()
plt.savefig(BASE_DIR /"wordclouds.png")
plt.show()

for label in ["Positive", "Neutral", "Negative"]:
    words = [w for toks in posts.loc[posts["sentiment"] == label, "tokens"] for w in toks]
    print(label, [w for w, _ in Counter(words).most_common(8)])

posts.drop(columns=["tokens", "stems"]).to_csv(BASE_DIR /"sentiment_scored.csv", index=False)
print("Saved sentiment_scored.csv")