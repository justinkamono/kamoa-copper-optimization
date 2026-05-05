from flask import Flask, jsonify, request

app = Flask(__name__)

# route existante predict/1 ...
@app.route("/predict/<int:some_id>", methods=["GET", "POST"])
def predict(some_id):
    # ton code de prédiction ici
    return jsonify({"prediction": "..."})

# route de diagnostic
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ready"}), 200

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)