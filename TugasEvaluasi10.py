#Persiapan
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

##Library Modelling
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score, mean_absolute_percentage_error
from sklearn.cluster import KMeans

# Load Data
path = "https://raw.githubusercontent.com/pplonski/datasets-for-start/refs/heads/master/red-wine-quality/winequality-red.csv"
df_modelling = pd.read_csv(path)

# Pemeriksaan Data dan preprocessing data
print(df_modelling.head())
print(df_modelling.shape)
df_modelling.describe()
df_modelling.dtypes
df_modelling.isna().sum()

##Mengisi missing value (jika ada) dengan rata-rata kolom
##(pada dataset ini hasil isna().sum() semuanya 0, jadi tidak ada yang berubah)
kolom_fitur = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar",
               "chlorides", "free sulfur dioxide", "total sulfur dioxide",
               "density", "pH", "sulphates", "alcohol"]
for kolom in kolom_fitur:
    df_modelling[kolom] = df_modelling[kolom].fillna(df_modelling[kolom].mean())
df_modelling.isna().sum()

##Membuat kolom kategori dari quality (dataset ini tidak punya kolom kategorik)
##quality <=4 : rendah, 5-6 : sedang, >=7 : tinggi
df_modelling["kategori_quality"] = pd.cut(
    df_modelling["quality"], bins=[0, 4, 6, 10],
    labels=["rendah", "sedang", "tinggi"]
).astype(str)

unique_kategori = df_modelling["kategori_quality"].unique()
##Encoding Nominal
df_modelling["encoding_kategori"] = LabelEncoder().fit_transform(df_modelling["kategori_quality"])
##Encoding Ordinal
df_modelling[["ordinal_encoding"]] = OrdinalEncoder(categories=[["rendah", "sedang", "tinggi"]]).fit_transform(
    df_modelling[["kategori_quality"]]
)
##Pengecekan Encoding
pengecekan_encoding = df_modelling.groupby("kategori_quality")[["encoding_kategori", "ordinal_encoding"]].first()
print(pengecekan_encoding)
##Encoding Dummies
df_encoded = pd.get_dummies(df_modelling, columns=['kategori_quality'], drop_first=True)

#Kasus 1: Regresi, memprediksi kualitas red wine
X = df_modelling[kolom_fitur]
y = df_modelling["quality"]

x_traine, x_test, y_traine, y_test = train_test_split(X, y, test_size =0.2, train_size = 0.8, random_state = 42)

##Standarisasi
scaler = StandardScaler()
norm_x_traine = scaler.fit_transform(x_traine)
norm_x_test = scaler.transform(x_test)
print(scaler.mean_)
print(scaler.scale_)
print(scaler.var_)

##Membuat Model
###Training Model
regresi = LinearRegression()
model_regresi = regresi.fit(norm_x_traine, y_traine)
coef_regresi = model_regresi.coef_
intercept_regresi = model_regresi.intercept_

###Koefisien tiap variabel (untuk interpretasi)
tabel_koef = pd.DataFrame({"variabel": kolom_fitur, "koefisien": coef_regresi}).sort_values(
    "koefisien", key=abs, ascending=False
)
print(tabel_koef)
print("Intercept:", intercept_regresi)

###Mencari Y duga
y_predict_traine = model_regresi.predict(norm_x_traine)
y_predict_test = model_regresi.predict(norm_x_test)

###Menguji Model
r2_traine = r2_score(y_traine, y_predict_traine)
r2_test = r2_score(y_test, y_predict_test)
MSE_metric = mean_squared_error(y_test, y_predict_test)
RMSE_test = np.sqrt(MSE_metric)
MAPE_metric = mean_absolute_percentage_error(y_test, y_predict_test)
print("=== Akurasi Model Regresi ===")
print(f"R2 Traine: {r2_traine:.2f}")
print(f"R2 Test: {r2_test:.2f}")
print(f"Nilai MSE: {MSE_metric:.2f}")
print(f"Nilai RMSE: {RMSE_test:.2f}")
print(f"Nilai MAPE: {MAPE_metric:.2f}")

#Kasus 2: K-Means, segmentasi karakteristik red wine
list_fitur_kmeans = df_modelling[kolom_fitur]

traine_data_kmeans, test_data_kmeans = train_test_split(
    list_fitur_kmeans, test_size = 0.15, train_size=0.85,
    random_state=42
)
len(traine_data_kmeans)
len(test_data_kmeans)

##Standardisasi
scaler_kmeans = StandardScaler()
scale_traine_kmeans = scaler_kmeans.fit_transform(traine_data_kmeans)
scale_test_kmeans = scaler_kmeans.transform(test_data_kmeans)
print(scaler_kmeans.mean_)
print(scaler_kmeans.scale_)
print(scaler_kmeans.var_)

##Mencari Nilai K (Jumlah Cluster) terbaik
k_range = range(2, 11)
inertia_list = []
silhouette_list = []

for k in k_range:
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(scale_traine_kmeans)
    inertia_list.append(model.inertia_)
    silhouette_list.append(silhouette_score(scale_traine_kmeans, model.labels_))

###Plot Elbow dan Silhoette
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, inertia_list, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Jumlah cluster (k)")
axes[0].set_ylabel("Inertia")

axes[1].plot(k_range, silhouette_list, marker="o", color="orange")
axes[1].set_title("Silhouette Score")
axes[1].set_xlabel("Jumlah cluster (k)")
axes[1].set_ylabel("Silhouette")
plt.tight_layout()
plt.show()

##Membuat Model K-Means
###Ganti k_optimal sesuai hasil plot Elbow dan Silhouette di atas
k_optimal = 3
kmeans_model = KMeans(n_clusters=k_optimal, n_init=10, random_state=42)
kmeans_model.fit(scale_traine_kmeans)
label_traine = kmeans_model.labels_
label_test = kmeans_model.predict(scale_test_kmeans)

##Evaluasi Model
sil_traine = silhouette_score(scale_traine_kmeans, label_traine)
sil_test = silhouette_score(scale_test_kmeans, label_test)
print(f"Nilai Silhouette Score Traine: {sil_traine:.2f}")
print(f"Nilai Silhouette Score Test: {sil_test:.2f}")

##Interpretasikan Cluster
hasil_traine_kmeans = traine_data_kmeans.copy()
hasil_traine_kmeans["cluster_kmeans"] = label_traine
hasil_traine_kmeans["quality"] = df_modelling.loc[hasil_traine_kmeans.index, "quality"]

inter_cluster_kmeans = hasil_traine_kmeans.groupby("cluster_kmeans").mean().round(2)
inter_cluster_kmeans["jumlah"] = hasil_traine_kmeans["cluster_kmeans"].value_counts().sort_index()
print(inter_cluster_kmeans)

hasil_traine_kmeans["kategori_quality"] = df_modelling.loc[hasil_traine_kmeans.index, "kategori_quality"]
pivot_inter_cluster_kmeans = pd.crosstab(hasil_traine_kmeans["cluster_kmeans"], hasil_traine_kmeans["kategori_quality"])
print(pivot_inter_cluster_kmeans)
