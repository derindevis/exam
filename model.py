from sklearn.datasets import load_iris
from sklearn.naive_bayes import GaussianNB
import pickle

data = load_iris()
x = data.data
y = data.target

model = GaussianNB()
model.fit(x, y)

pickle.dump(model, open('model.pkl', 'wb'))

print("Model saved")