
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("IMDbMoviesIndia.csv", encoding='latin1')
df['Duration'] = df['Duration'].astype(str).str.extract(r'(\d+)').astype(float)

if 'Actors' not in df.columns:
    for col in ['Actor 1', 'Actor 2', 'Actor 3']:
        if col not in df.columns:
            df[col] = 'Unknown'
    df['Actors'] = df[['Actor 1', 'Actor 2', 'Actor 3']].fillna('Unknown').agg(', '.join, axis=1)

df.dropna(subset=['Genre', 'Director', 'Rating', 'Duration'], inplace=True)
df.fillna({'Genre': 'Unknown', 'Director': 'Unknown', 'Actors': 'Unknown'}, inplace=True)

X = df[['Genre', 'Director', 'Actors', 'Duration']]
y = df['Rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ('genre_tfidf', TfidfVectorizer(max_features=50), 'Genre'),
    ('director_tfidf', TfidfVectorizer(max_features=50), 'Director'),
    ('actors_tfidf', TfidfVectorizer(max_features=100), 'Actors'),
    ('duration_pass', 'passthrough', ['Duration'])
])

pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

print("🚀 Training the model...")
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Evaluation Results:")
print(f"📉 Mean Squared Error: {mse:.2f}")
print(f"📈 R² Score: {r2:.2f}")

plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("🎬 Actual vs Predicted Movie Ratings")
plt.grid(True)
plt.tight_layout()
plt.show()
