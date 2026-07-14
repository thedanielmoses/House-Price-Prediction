import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("house_data.csv")

X = df[["bedrooms", "bathrooms", "sqft_living"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model Accuracy (R² Score):", round(r2_score(y_test, y_pred), 2))

bedrooms = int(input("Enter Bedrooms: "))
bathrooms = float(input("Enter Bathrooms: "))
sqft = int(input("Enter Living Area (sq ft): "))

prediction = model.predict([[bedrooms, bathrooms, sqft]])

print(f"\nPredicted House Price: ${prediction[0]:,.2f}")