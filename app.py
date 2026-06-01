from flask import Flask, render_template, request

from train_model import load_model, predict


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    name = ""

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        try:
            model = load_model()
            prediction, _ = predict(model, name)
        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        name=name,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
