#Predicting price of house

import numpy as np
from sklearn.linear_model import LinearRegression

x= np.array([[800],[1000],[1200],[1500],[1800]])
y=np.array([45,58,72,90,115])

model=LinearRegression()
model.fit(x,y)

print("Slope (m):", round(model.coef_[0],4))
print("Intercept (c): ",round (model.intercept_,4))

new_area=np.array([[1300]])
predicted =model.predict(new_area)
print("Predicted price for 1300 sq ft: ",round(predicted[0],2),"lakh")


#checking how good the model is

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

x=np.array([[800],[1000],[1200],[1500],[1800]])
y=np.array([45,58,72,90,115])
model=LinearRegression().fit(x,y)

y_pred = model.predict(x)
print("R2 score: ",round(r2_score(y,y_pred),3))
print("Mean absolute error: ",round(mean_absolute_error(y,y_pred),2),"lakh")

#note R2 score tells you how much of the variation in the target the model explains. A value of 0.9 means about 90% OF THE variation is explained.
