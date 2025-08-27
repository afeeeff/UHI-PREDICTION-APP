from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import requests
import pandas as pd
import os # <-- Add this line


app = Flask(__name__)
CORS(app)  # This allows your React frontend to communicate with this backend

# Load the trained model
model = joblib.load('uhi_model.pkl')

from datetime import datetime, date # <-- Add 'date' to imports

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    date_str = data['date'] # e.g., '2025-08-28'
    
    API_KEY = os.getenv('WEATHER_API_KEY')
    
    # --- NEW: Logic to choose between History and Forecast API ---
    requested_date = datetime.strptime(date_str, '%Y-%m-%d').date()
    today = date.today()
    
    if requested_date > today:
        # Date is in the future, use the forecast API
        # Note: Free tier allows up to 14 days of forecast
        url = f"http://api.weatherapi.com/v1/forecast.json?key={API_KEY}&q=Bengaluru&dt={date_str}"
    else:
        # Date is today or in the past, use the history API
        url = f"http://api.weatherapi.com/v1/history.json?key={API_KEY}&q=Bengaluru&dt={date_str}"
    
    response = requests.get(url)
    response_data = response.json()
    
    print("Weather API Response:", response_data)
    
    weather_day_data = None
    if 'forecast' in response_data and 'forecastday' in response_data['forecast'] and len(response_data['forecast']['forecastday']) > 0:
        weather_day_data = response_data['forecast']['forecastday'][0]['day']
    # The 'current' key is not needed anymore for this logic
    else:
        return jsonify({'error': 'Could not parse weather data from API response'}), 400

    date_obj = pd.to_datetime(date_str)
    
    # Create a dictionary with only the features the model was trained on.
    features_for_prediction = {
        'air_temp_c': weather_day_data.get('avgtemp_c'),
        'wind_speed': weather_day_data.get('maxwind_kph'),
        'month': date_obj.month,
        'day_of_year': date_obj.dayofyear,
        'day_of_week': date_obj.dayofweek
    }
    
    model_columns = ['air_temp_c', 'wind_speed', 'month', 'day_of_year', 'day_of_week']
    
    features_df = pd.DataFrame([features_for_prediction])
    features_df = features_df[model_columns]

    prediction = model.predict(features_df)
    
    return jsonify({'uhi_prediction': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)