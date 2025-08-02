import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns

mat_df = pd.read_csv('student-mat.csv', sep=';')
por_df = pd.read_csv('student-por.csv', sep=';')

merge_keys = ["school", "sex", "age", "address", "famsize", "Pstatus",
              "Medu", "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]

merged_df = pd.merge(mat_df, por_df, on=merge_keys, suffixes=('_mat', '_por'))

cluster_data = merged_df[['absences_mat', 'studytime_mat']].copy()

scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(scaled_data)
cluster_data['Cluster'] = clusters

plt.figure(figsize=(8, 6))
sns.scatterplot(data=cluster_data, x='absences_mat', y='studytime_mat', hue='Cluster', palette='Set1')
plt.title('Clustering Siswa berdasarkan Absensi dan Waktu Belajar')
plt.xlabel('Jumlah Absensi')
plt.ylabel('Waktu Belajar')
plt.grid(True)
plt.show()