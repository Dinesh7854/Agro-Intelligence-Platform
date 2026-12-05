from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import requests
import joblib
import pandas as pd
import config
from utils.fertilizer import fertilizer_dic  # Ensure this import is correct


app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  

model = joblib.load('models/crop_model.pkl')
label_encoder = joblib.load('models/label_encoder.pkl')

def weather_fetch(city_name):
    api_key = config.weather_api_key
    base_url = "http://api.openweathermap.org/data/2.5/weather?"
    complete_url = f"{base_url}appid={api_key}&q={city_name}"
    
    try:
        response = requests.get(complete_url)
        x = response.json()
        if x["cod"] != "404":
            y = x["main"]
            temperature = round((y["temp"] - 273.15), 2)  
            humidity = y["humidity"]
            return temperature, humidity
        else:
            return None
    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
        return None

# Home page
@app.route('/')
def home():
    return render_template('home.html', title="Agro-Intelligence Platform")

# About page
@app.route('/about')
def about():
    return render_template('about.html', title="About Us")

# Services page
@app.route('/services')
def services():
    return render_template('services.html', title="Services")

# Contact page
@app.route('/contact')
def contact():
    return render_template('contact.html', title="Contact Us")

# Crop Recommendation Page
@app.route('/crop')
def crop_recommend():
    return render_template('crop.html', title="Crop Recommendation")

# Fertilizer Recommendation Page
@app.route('/fertilizer')
def fertilizer_recommendation():
    return render_template('fertilizer.html', title="Fertilizer Recommendation")

# Plant Disease Prediction Page
@app.route('/disease')
def disease_prediction():
    return render_template('disease.html', title="Plant Disease Prediction")

# Crop Prediction API
@app.route('/crop_prediction', methods=['POST'])
def crop_prediction():
    N = float(request.form['N'])
    P = float(request.form['P'])
    K = float(request.form['K'])
    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    ph = float(request.form['ph'])
    rainfall = float(request.form['rainfall'])

    model = joblib.load('models/crop_model.pkl')

    input_data = [[N, P, K, temperature, humidity, ph, rainfall]]
    prediction = model.predict(input_data)[0]

    return render_template('crop-result.html', prediction=prediction)

# Fertilizer Prediction API

@app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'AgroIntelligence - Fertilizer Suggestion'
    
    crop_name = str(request.form['cropname'])
    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])
    
    try:
        df = pd.read_csv('Data/fertilizer.csv')  
    except Exception as e:
        return render_template('fertilizer-result.html', recommendation="Error reading the fertilizer data: " + str(e), title=title)
    
    try:
        nr = df[df['Crop'] == crop_name]['N'].iloc[0]
        pr = df[df['Crop'] == crop_name]['P'].iloc[0]
        kr = df[df['Crop'] == crop_name]['K'].iloc[0]
    except IndexError:
        return render_template('fertilizer-result.html', recommendation="Crop not found in the dataset", title=title)

    n = nr - N
    p = pr - P
    k = kr - K

    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]

    if max_value == "N":
        key = 'NHigh' if n < 0 else "Nlow"
    elif max_value == "P":
        key = 'PHigh' if p < 0 else "Plow"
    else:
        key = 'KHigh' if k < 0 else "Klow"

    response = fertilizer_dic[key]

    return render_template('fertilizer-result.html', recommendation=response, title=title)

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)
