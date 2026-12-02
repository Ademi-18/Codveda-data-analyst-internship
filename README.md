# Codveda Data Analytics Internship

Data analysis projects completed during the Codveda Technologies Data Analytics internship. Tools: Python, pandas, matplotlib, seaborn, scikit-learn, NLTK, TextBlob.

## Level 1: Data Cleaning and EDA (Level 1/level1.py)

- Cleaned a social media dataset: removed 22 hidden duplicate rows, fixed extra spaces and converted timestamps to proper dates (732 to 710 rows).
- Filled 27 missing stock-price cells across 11 rows using stock-specific previous closing prices and appropriate handling for two stocks without previous-day records.
- Conducted exploratory data analysis on the Boston housing dataset (506 rows, 14 columns).
- Identified the strongest negative correlation between house prices and LSTAT (-0.74), and the strongest positive correlation with RM (+0.70).
- Identified a strong correlation between RAD and TAX (0.91).

## Level 2: Regression and Clustering (Level 2/level2.py)

- Linear regression predicting house prices from room count using an 80/20 train-test split: coefficient 9.35, R² 0.37, MSE 46.14.
- Applied K-Means clustering to standardised Iris data.
- Selected k = 3 using the elbow method.
- Achieved approximately 83% agreement between the resulting clusters and actual flower species.

## Level 3: Classification and NLP (Level 3/level3.py)

- Customer churn prediction using Logistic Regression, Decision Tree and Random Forest, tuned with GridSearchCV and 5-fold cross-validation.
- Random Forest was selected based on cross-validation performance. On the unseen test set: precision 0.78, recall 0.76 and F1-score 0.77. It identified 72 of 95 customers who churned, with 20 false positives.
- Sentiment analysis of 710 social media posts using NLTK and TextBlob.
- Results: 269 positive (37.9%), 317 neutral (44.6%) and 124 negative (17.5%).
- Explored word frequency and sentiment word clouds.

## How to Run

Place the datasets provided by Codveda in the appropriate folders or update the file paths in the scripts, then run python levelN.py from the relevant Level folder.

Datasets are not included in this repository.
Place the datasets provided by Codveda in the appropriate folders or update the file paths in the scripts, then run `python levelN.py` from the relevant Level folder.

Datasets are not included in this repository.
