import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# 1. Load Dataset
try:
    df = pd.read_csv('jabodetabek_house_price.csv')
except FileNotFoundError:
    print("Error: File 'jabodetabek_house_price.csv' tidak ditemukan.")
    exit()

# --- PREPROCESSING ---
fitur = ['land_size_m2', 'building_size_m2', 'bedrooms', 'bathrooms', 'floors']
target = 'price_in_rp'

# Penanganan Missing Values: Mengisi dengan median agar tidak terpengaruh outlier
for col in fitur + [target]:
    df[col] = df[col].fillna(df[col].median())

# Menghapus data yang harganya tidak logis (misalnya harga < 100 juta)
# Ini penting agar regresi tidak bias
df = df[df[target] > 100000000]

X = df[fitur]
y = df[target]

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Melatih Model
model = LinearRegression()
model.fit(X_train, y_train)

# Menampilkan hasil untuk keperluan Bab 4 Skripsi Anda
print("--- HASIL ANALISIS REGRESI ---")
print(f"Intercept (Konstanta): {model.intercept_}")
for feature, coef in zip(fitur, model.coef_):
    print(f"Koefisien {feature}: {coef}")

r2 = model.score(X_test, y_test)
print(f"\nAkurasi Model (R2 Score): {r2*100:.2f}%")

# 4. Simpan Model
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("\nModel berhasil disimpan ke 'model.pkl'.")