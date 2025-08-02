import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('student-mat.csv', sep=';')

print("🔹 Sample data:")
print(df.head())

print(f"\n🔹 Jumlah baris dan kolom: {df.shape}")

print("\n🔹 Info kolom:")
print(df.info())

print("\n🔹 Statistik deskriptif:")
print(df.describe())

print("\n🔹 Missing values per kolom:")
print(df.isnull().sum())

plt.figure(figsize=(8,5))
sns.histplot(df['G3'], kde=True, bins=20)
plt.title('Distribusi Nilai Akhir (G3)')
plt.xlabel('Nilai G3')
plt.ylabel('Jumlah Siswa')
plt.show()

plt.figure(figsize=(12,10))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title('Matriks Korelasi')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='sex', y='G3', data=df)
plt.title('Distribusi G3 berdasarkan Jenis Kelamin')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='schoolsup', y='G3', data=df)
plt.title('G3 vs Dukungan Sekolah (schoolsup)')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='famsup', y='G3', data=df)
plt.title('G3 vs Dukungan Keluarga (famsup)')
plt.show()