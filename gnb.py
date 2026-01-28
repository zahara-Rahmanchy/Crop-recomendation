
import pandas as pd

from sklearn.calibration import LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler 
from sklearn.model_selection import train_test_split
import pickle


# load dataset
df = pd.read_csv("Crop_recommendation.csv")
target = df['label']
df.drop(['label'],axis=1, inplace=True)
print(df)


# Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(df, target, test_size=0.25, random_state=42)



# pipeline with RobustScaler and GaussianNB

final_GNB_pipeline = Pipeline([
    ("scale", RobustScaler()),
    ("gnb_model",GaussianNB(var_smoothing= 1e-07))
])

final_GNB_pipeline.fit(X_train, y_train)


y_pred_final = final_GNB_pipeline.predict(X_test)

print(f"\n\nClassification report\n\n",classification_report(y_test, y_pred_final))

# Save the model to disk

filename = 'Crop_Prediction_GNB_model.pkl'

with open (filename,'wb') as file:
  pickle.dump(final_GNB_pipeline, file)