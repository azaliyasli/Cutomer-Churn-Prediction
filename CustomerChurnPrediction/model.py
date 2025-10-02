import pandas as pd
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

df = pd.read_csv("Churn_Modelling.csv")
X = df.iloc[:, 3:-1].values
y = df.iloc[:,-1].values

#Encoding "Gender" Column
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

#Encoding "Geography" Column
ct = ColumnTransformer(transformers=[('endcoder', OneHotEncoder(), [1])], remainder="passthrough")
X = np.array(ct.fit_transform(X))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

#Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#Initialize ANN
ann = tf.keras.models.Sequential()

#Hidden Layers
ann.add(tf.keras.layers.Dense(6, activation=tf.nn.relu)) #Rectifier Activation Function
ann.add(tf.keras.layers.Dense(6, activation=tf.nn.relu))

#Output Layer
ann.add(tf.keras.layers.Dense(1, activation=tf.nn.sigmoid))

#Compiling ANN
ann.compile(optimizer = tf.keras.optimizers.Adam(), loss = tf.keras.losses.BinaryCrossentropy(), metrics = [tf.keras.metrics.BinaryAccuracy()])

#Training
ann.fit(X_train, y_train, batch_size=32, epochs=100)

#Prediction
y_pred = ann.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)

#Evaluation
cm = confusion_matrix(y_test, y_pred)
print(cm)
acc = accuracy_score(y_test, y_pred)
print(acc)
