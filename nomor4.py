import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("student-mat.csv", sep=';')

features = ['studytime', 'failures', 'absences']
X = df[features]

df['G3_class'] = df['G3'].apply(lambda x: 'Low' if x <= 10 else 'High')
y = df['G3_class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

sns.countplot(x='G3_class', data=df)
plt.title("Distribusi Kelas G3 (Low vs High)")
plt.show()