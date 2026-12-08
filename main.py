import numpy as np 
import pandas as pd 
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

data = {'age':['youth', 'youth', 'middle_aged', 'senior', 'senior', 'youth', 'middle_aged', 'middle_aged', 'senior', 'youth'],
'income':['low', 'medium', 'high', 'low', 'low', 'medium', 'high', 'high', 'medium', 'low'],
'student_type':['yes', 'yes', 'yes', 'no', 'no', 'yes', 'no', 'no', 'no', 'yes'],
'credit_rating':['None', 'None', 'None', 'fair', 'good', 'good', 'fair', 'good', 'fair', 'fair'],
'buy_laptop':['no', 'yes', 'yes', 'no', 'yes', 'no', 'yes', 'no', 'yes', 'no']
}

df = pd.DataFrame(data)
print(df)
print(df.head())

le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])
print(df)

X = df.drop('buy_laptop', axis=1)
y = df['buy_laptop']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
