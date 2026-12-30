import socket
from flask import Flask, jsonify, request
from src.predict import load, predict
app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify(status="ok", host=socket.gethostname())

@app.post("/predict")
def do_predict():
    data = request.get_json(silent=True) or {}
    features = data.get("features")
    if not isinstance(features, list):
         return jsonify(error='Send JSON like {"features": [30 numbers]}'), 400
    try:
        return jsonify(predict([float(x) for x in features]))
    except Exception as e:
        return jsonify(error=str(e)), 400

if __name__ == "__main__":
    load()
    app.run(host="127.0.0.1", port=5000)