
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("IMDbMoviesIndia.csv", encoding='latin1')
df['Votes'] = df['Votes'].str.replace(',', '', regex=False)
df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce')

df['Duration'] = df['Duration'].str.extract(r'(\d+)')
df['Duration'] = pd.to_numeric(df['Duration'], errors='coerce')

df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
 
numeric_df = df[['Rating', 'Votes', 'Duration']].dropna()

df['Duration'] = df['Duration'].astype(str).str.extract(r'(\d+)').astype(float)

if 'Actors' not in df.columns:
    df['Actors'] = df[['Actor 1', 'Actor 2', 'Actor 3']].fillna('Unknown').agg(', '.join, axis=1)

df.dropna(subset=['Rating'], inplace=True)

plt.figure(figsize=(8, 5))
sns.histplot(df['Rating'], bins=20, kde=True)
plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
top_genres = df['Genre'].value_counts().head(10)
top_genres.plot(kind='bar', color='skyblue')
plt.title("Top 10 Genres")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
df['Director'].value_counts().head(10).plot(kind='bar', color='orange')
plt.title("Top 10 Directors")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(x='Duration', y='Rating', data=df)
plt.title("Duration vs Rating")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
sns.heatmap(df[['Rating', 'Votes', 'Duration']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
