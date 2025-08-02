import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv('student-mat.csv', sep=';')

X = df[['G1', 'studytime']]  # Variabel bebas
y = df['G3']                 # Variabel target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Koefisien regresi:", model.coef_)
print("Intercept:", model.intercept_)
print("R^2 score:", r2_score(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))

plt.figure(figsize=(8, 6))
sns.regplot(x=df['G1'], y=df['G3'], scatter_kws={"color": "blue"}, line_kws={"color": "red"})
plt.title("Hubungan antara G1 dan G3")
plt.xlabel("G1 (Nilai Periode 1)")
plt.ylabel("G3 (Nilai Akhir)")
plt.grid(True)
plt.show()