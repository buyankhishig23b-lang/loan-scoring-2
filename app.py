import os
import pickle
from flask import Flask, render_template, request

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "loan_scoring_model.pkl")

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    user_desired = None
    error = None
    result_label = None
    result_color = None

    if request.method == "POST":
        try:
            salary = float(request.form.get("salary", 0))
            employed = request.form.get("employed", "0")
            years_worked = float(request.form.get("years_worked", 0))
            user_desired = request.form.get("desired_result", "")

            employment_value = 1 if employed == "1" else 0
            features = [salary, employment_value, years_worked]

            if hasattr(model, "n_features_in_") and model.n_features_in_ == 4:
                features.append(float(user_desired) if user_desired else 0.0)

            prediction = float(model.predict([features])[0])
            prediction = round(prediction, 2)

            if prediction >= 700:
                result_label = "Зөвшөөрөх"
                result_color = "approve"
            elif prediction >= 450:
                result_label = "Гар шалгалт"
                result_color = "review"
            else:
                result_label = "Татгалзах"
                result_color = "decline"
        except Exception as exc:
            error = f"Алдаа гарлаа: {exc}"

    return render_template(
        "index.html",
        prediction=prediction,
        user_desired=user_desired,
        result_label=result_label,
        result_color=result_color,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
