import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
import pickle
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

data=pd.read_csv('train.csv')
data.head()
data.shape
data.isnull().sum()
data.ffill(inplace=True)
data.tail()

x=data.iloc[:,:-1]
y=data.iloc[:, -1]
scalar=StandardScaler()
# Convert categorical columns to numerical using one-hot encoding
x = pd.get_dummies(x, drop_first=True)

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,stratify=y,random_state=0)

x_train_scaled=scalar.fit_transform(x_train)
x_test_scaled=scalar.transform(x_test)

models={
    "Logistic":LogisticRegression(max_iter=1000),
    "DecisionTree":DecisionTreeClassifier(),
    "RandomForest":RandomForestClassifier(),
}
best_model = None
best_acc = 0
analysis = []
for name, model in models.items():
    if name == "Logistic":
        model.fit(x_train_scaled, y_train)
        y_pred = model.predict(x_test_scaled)
    else:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print(classification_report(y_test, y_pred))

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="Y",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="Y",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="Y",
        zero_division=0
    )

    print(name, "Accuracy:", acc)
    analysis.append({
            "model": name,
            "accuracy": round(acc * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2)
        })

    if acc > best_acc:
        best_acc = acc
        best_model = model

        con_mat=metrics.confusion_matrix(y_test,y_pred)
        print(con_mat)

        heatmap_data=pd.crosstab(y_test,y_pred,rownames=['actual'],colnames=['predicted'])
        sns.heatmap(heatmap_data,annot=True)
        plt.show()
use_scaling = True if isinstance(best_model, LogisticRegression) else False

pickle.dump(best_model, open('model.pkl', 'wb'))
pickle.dump(scalar, open('scaler.pkl', 'wb'))
pickle.dump(x.columns, open('columns.pkl', 'wb'))
pickle.dump(use_scaling, open('use_scaling.pkl', 'wb'))
pickle.dump(analysis, open("analysis.pkl", "wb"))