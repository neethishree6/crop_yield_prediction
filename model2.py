import pandas as pd
import zipfile

zip_path = "archive (9).zip"
with zipfile.ZipFile(zip_path) as z:
    # List files in zip
    print("List files inside zip:", z.namelist())
    # Read each CSV directly
    crop_data = pd.read_csv(z.open("crop_yield.csv"))
    soil_data = pd.read_csv(z.open("state_soil_data.csv"))
    weather_data = pd.read_csv(z.open("state_weather_data_1997_2020.csv"))
    
print(crop_data.head())

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

merged_df = crop_data.merge(soil_data, on="state", how="inner")
merged_df = merged_df.merge(weather_data, on=["state", "year"], how="inner")
print("Merged dataset shape:", merged_df.shape)
print(merged_df.head())

Label_enc = LabelEncoder()

for col in ["state", "crop", "season"]:
    merged_df[col] = Label_enc.fit_transform(merged_df[col])

X = merged_df.drop(columns=["yield"])
y = merged_df["yield"]

# Scale features (important for KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\nRandom Forest Results:")
print("R2 Score:", r2_score(y_test, y_pred_rf))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))