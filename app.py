from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load model and labels
model, label_names = joblib.load('emotion_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    if not text.strip():
        return render_template('index.html', emotion=None, text="Please enter text.")
    prediction = model.predict([text])[0]
    emotion = label_names[prediction]
    return render_template('index.html', text=text, emotion=emotion)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
