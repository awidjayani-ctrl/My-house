from flask import Flask, render_template, request
import os

app = Flask(__name__)

@app.route('/')
def home():
    # Karena tidak pakai model.pkl, kita set model_ready selalu True
    return render_template('index.html', model_ready=True)
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # 1. Ambil input dari form HTML
            # Pastikan ID di index.html sesuai dengan request.form ini
            land = float(request.form['land_size_m2'])
            build = float(request.form['building_size_m2'])
            beds = float(request.form['bedrooms'])
            baths = float(request.form['bathrooms'])
            floors = float(request.form['floors'])
            
            # 2. Rumus Linear Regression sesuai 'analisis yang bnr.csv' 
            intercept =769993895.5
            price = (769993895.5 + 
            (-744225408 * beds) + 
            (109595003.2 * baths) + 
            (4967481.64 * land) + 
            (27107852.6 * build) + 
            (-262296367.3 * floors))
            
            # 3. Format hasil ke Rupiah
            # Gunakan locale string atau format manual agar muncul Rp
            formatted_price = "Rp {:,.0f}".format(price).replace(",", ".")
            
            return render_template('index.html', 
                                   prediction_text=formatted_price, 
                                   model_ready=True)
        except Exception as e:
            return render_template('index.html', 
                                   prediction_text=f"Error: {str(e)}", 
                                   model_ready=True)
        
        except Exception as e:
            return render_template('index.html', prediction_text=f"Error: {e}")
if __name__ == '__main__':
    app.run(debug=True)