import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def train_crop_model():
    df_crop = pd.read_csv('data/crop_recommendation.csv')
    X_crop = df_crop[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]  
    y_crop = df_crop['label']  

    X_train_crop, X_test_crop, y_train_crop, y_test_crop = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42)

    crop_model = RandomForestClassifier()
    crop_model.fit(X_train_crop, y_train_crop)

    joblib.dump(crop_model, 'models/crop_model.pkl')
    print("Crop model trained and saved successfully!")

def train_fertilizer_model():
    df_fertilizer = pd.read_csv('data/fertilizer.csv')

    df_fertilizer.columns = df_fertilizer.columns.str.strip()

    print("Fertilizer Data Columns:", df_fertilizer.columns)

    print("First few rows of fertilizer data:")
    print(df_fertilizer.head())

    y_fertilizer = df_fertilizer['Crop']  

    X_fertilizer = df_fertilizer[['N', 'P', 'K']]  

    X_train_fertilizer, X_test_fertilizer, y_train_fertilizer, y_test_fertilizer = train_test_split(X_fertilizer, y_fertilizer, test_size=0.2, random_state=42)

    fertilizer_model = RandomForestClassifier()
    fertilizer_model.fit(X_train_fertilizer, y_train_fertilizer)

    joblib.dump(fertilizer_model, 'models/fertilizer_model.pkl')
    print("Fertilizer model trained and saved successfully!")
if __name__ == '__main__':
    train_crop_model()
    train_fertilizer_model()
