import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

df=pd.read_csv("loan.csv")
df=df.drop("Loan_ID",axis=1)
df=df.fillna(df.mean(numeric_only=True))

target=df.columns[-1]
X=df.drop(target,axis=1)
y=df[target].map({"Y":1,"N":0})

c_v=X.select_dtypes(include=["object"]).columns
n_v=X.select_dtypes(exclude=["object"]).columns

preprocessor=ColumnTransformer(
    transformers=[
        ("cat",OneHotEncoder(handle_unknown="ignore"),c_v),
        ("num","passthrough",n_v)
        ]
)

model=Pipeline([
    ("pre",preprocessor),
    ("model",RandomForestClassifier(random_state=42))
])

X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.2,random_state=42
)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)
ACC=accuracy_score(y_test,y_pred)
print(ACC)
joblib.dump(model,"loan.joblib")
print("model saved succesfully")

y_p=model.predict(X_test)
print(y_p)

for i in y_p:
    if i==1:
        print("approved")
    else:
        print("not approved")

print(df.columns)