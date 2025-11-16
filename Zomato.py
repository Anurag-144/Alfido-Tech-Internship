import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('zomato.csv')
df = df.drop_duplicates()

df['cuisines'] = df['cuisines'].fillna('Unknown')

df['rate'] = df['rate'].astype(str)
df['rate'] = df['rate'].str.replace('NEW', '')
df['rate'] = df['rate'].str.replace('-', '')
df['rate'] = df['rate'].str.extract(r'(\d+\.?\d*)')
df['rate'] = pd.to_numeric(df['rate'], errors='coerce')
df['rate'] = df['rate'].fillna(df['rate'].mean())

df['approx_cost(for two people)'] = df['approx_cost(for two people)'].astype(
    str)
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].str.replace(
    ',', '')
df['approx_cost(for two people)'] = pd.to_numeric(
    df['approx_cost(for two people)'], errors='coerce')
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].fillna(
    df['approx_cost(for two people)'].mean())

top_locations = df['location'].value_counts().head(10)
plt.figure(figsize=(10, 5))
sns.barplot(x=top_locations.index, y=top_locations.values)
plt.title('Top 10 Locations by Number of Restaurants')
plt.xticks(rotation=45)
plt.show()

top_cuisines = df['cuisines'].value_counts().head(15)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_cuisines.values, y=top_cuisines.index)
plt.title('Top 15 Cuisines')
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df['rate'], bins=20, kde=True)
plt.title('Rating Distribution')
plt.show()

top_rated = df.sort_values(by='rate', ascending=False).head(10)
print(top_rated[['name', 'location', 'rate', 'cuisines']])

avg_cost = df.groupby('location')[
    'approx_cost(for two people)'].mean().sort_values(ascending=False)
print(avg_cost)

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='approx_cost(for two people)',
                y='rate', hue='location')
plt.title('Rating vs Cost for Two')
plt.show()

le_location = LabelEncoder()
df['location_encoded'] = le_location.fit_transform(df['location'])

X = df[['approx_cost(for two people)', 'location_encoded']]
y = df['rate']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model Score:", model.score(X_test, y_test))
