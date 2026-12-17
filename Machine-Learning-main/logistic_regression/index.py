#will a student pass?

import numpy as np
from sklearn.linear_model import LogisticRegression


x=np.array([[1],[2],[3],[4],[5],[6],[7],[8]])
y=np.array([0,0,0,0,1,1,1,1])

clf = LogisticRegression()
clf.fit(x,y)

print("Prediction for 3.5 hours: ", clf.predict([[3.5]])[0])
print("Probability of [Fail, Pass]: ",clf.predict_proba([[3.5]])[0].round(3))
print("Prediction for 7 hours: ",clf.predict([[7]])[0])

output:
Prediction for 3.5 hours:  0
Probability of [Fail, Pass]:  [0.763 0.237]
Prediction for 7 hours:  1
