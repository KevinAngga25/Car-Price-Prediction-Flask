from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# 1. Load Model yang sudah ditraining
model = pickle.load(open('rf_car_price_model.pkl', 'rb'))

# Asumsi
KURS_LAKH_KE_IDR = 19000000

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # --- AMBIL DATA DARI FORM HTML ---
        # 1. Tahun Beli
        Year = int(request.form['Year'])
        
        # 2. Harga Baru (IDR)
        Present_Price_IDR = float(request.form['Present_Price'])
        
        # Harga Baru (Lakhs)
        Present_Price_Lakhs = Present_Price_IDR / KURS_LAKH_KE_IDR
        
        # 3. Kilometer
        Kms_Driven = int(request.form['Kms_Driven'])
        
        # 4. Pemilik (Owner)
        Owner = int(request.form['Owner'])
        
        # --- MANUAL ENCODING ---
        
        # 5. Fuel Type
        Fuel_Type = request.form['Fuel_Type']
        if Fuel_Type == 'Petrol':
            Fuel_Type_Encoded = 0
        elif Fuel_Type == 'Diesel':
            Fuel_Type_Encoded = 1
        else: # CNG
            Fuel_Type_Encoded = 2
            
        # 6. Seller Type
        Seller_Type = request.form['Seller_Type']
        if Seller_Type == 'Dealer':
            Seller_Type_Encoded = 0
        else:
            Seller_Type_Encoded = 1
            
        # 7. Transmission
        Transmission = request.form['Transmission']
        if Transmission == 'Manual':
            Transmission_Encoded = 0
        else:
            Transmission_Encoded = 1
            
        # --- PREDIKSI ---
        
        features = [np.array([Year, Present_Price_Lakhs, Kms_Driven, Fuel_Type_Encoded, Seller_Type_Encoded, Transmission_Encoded, Owner])]
        prediction = model.predict(features)
        
        # Hasil prediksi model (Lakhs)
        output_lakhs = prediction[0]
        
        # Hasil prediksi model (IDR)
        output_rupiah = output_lakhs * KURS_LAKH_KE_IDR
        
        hasil_format = "Rp {:,.0f}".format(output_rupiah).replace(',', '.')

        if output_rupiah < 0:
            return render_template('index.html', prediction_text="Maaf, prediksi harga negatif (Cek input data Anda)")
        else:
            return render_template('index.html', prediction_text=f'Estimasi Harga Jual: {hasil_format}')

    else:
        return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)