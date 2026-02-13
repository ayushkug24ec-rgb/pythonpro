from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('model/spam_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ""
    if request.method == 'POST':
        message = request.form['message']
        result = model.predict([message])[0]
        prediction = "🚨 Spam Message" if result == 1 else "✅ Not Spam"
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
