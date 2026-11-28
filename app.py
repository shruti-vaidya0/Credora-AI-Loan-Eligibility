import pickle
import pandas as pd
from flask import Flask, render_template,request
import pickle

app=Flask(__name__)


model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
analysis = pickle.load(open('analysis.pkl', 'rb'))
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/index")
def check():
    return render_template("index.html")

@app.route("/learn")
def learn():
    return render_template("learn.html")

@app.route("/work")
def work():
    return render_template("work.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/predict",methods=["POST"])
def predict():
    data = request.form.to_dict()

    # Convert numeric fields
    # EmploymentType
    # data['EmploymentType'] = float(data['EmploymentType'])
    # data['LoanType'] = float(data['LoanType'])
    data['Age'] = int(data['Age'])
    data['MonthlyIncome'] = float(data['MonthlyIncome'])
    data['LoanAmount'] = float(data['LoanAmount'])
    data['ExistingEMI'] = float(data['ExistingEMI'])
    data['WorkExperience'] = float(data['WorkExperience'])
    data['Credit_History'] = float(data['Credit_History'])
    df = pd.DataFrame([data])

    # One-hot encoding (same as training)
    df = pd.get_dummies(df, drop_first=True)
    # Align with training columns
    model_columns = pickle.load(open('columns.pkl', 'rb'))
    df = df.reindex(columns=model_columns, fill_value=0)
    # df = df.reindex(columns=model_columns, fill_value=0)
    print(df)
    use_scaling = pickle.load(open('use_scaling.pkl', 'rb'))

    if use_scaling:
        df = scaler.transform(df)
    prediction = model.predict(df)
    probability=model.predict_proba(df)
    print(prediction)
    approval_probability = probability[0][list(model.classes_).index('Y')]
    if prediction[0]=="Y":
        return render_template("result.html",probabilities=round(approval_probability * 100, 2))
    else:
        return render_template("rejected.html",probabilities=round(approval_probability * 100, 2))
    # result = "Approved ✅" if prediction[0] == "Y" else "Rejected ❌"

@app.route("/detail")
def detail():
    return render_template("detail.html",analysis=analysis)


if __name__=="__main__":
    app.run(host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        debug=False
    )
