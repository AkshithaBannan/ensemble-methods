"""
Created on Tue Apr  2 18:33:50 2024
"""
import numpy as np
import pandas as pd
df  = pd.read_csv("Boston.csv")
df

Y = df["medv"]
X = df.iloc[:,1:14]
X.head()

from sklearn.preprocessing import StandardScaler
SS = StandardScaler()
SS_X = SS.fit_transform(X)
SS_X = pd.DataFrame(SS_X)
SS_X.columns = list(X)
SS_X.head()


#---------------------------------------------------------------------------
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=42)

# Fit the model using Decision Tree for training samples
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# Calculate the training and testing accuracies
train_error = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
test_error = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))

# Print the training and testing accuracies
print("Training Error:", train_error)
print("Testing Error:", test_error)
#---------------------------------------------------------------------------

# cross validation
training_err=[]
testing_err = []

for i in range(1,101,1):
  X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=i)
  model = DecisionTreeRegressor()
  model.fit(X_train, y_train)
  training_err.append(np.sqrt(mean_squared_error(y_train, model.predict(X_train))))
  testing_err.append(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
  
import numpy as np
print("DT Regressor-Cross validation training Error",np.mean(training_err).round(2))
print("DT Regressor-Cross validation test Error",np.mean(testing_err).round(2))  
print("Variance b/w train and testing error:", (np.mean(testing_err)-np.mean(training_err).round(2)))

#---------------------------------------------------------------------------
#---------------------------------------------------------------------------

# Bagging - cross validation
training_err=[]
testing_err = []
from sklearn.ensemble import BaggingRegressor

for i in range(1,101,1):
  X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=i)
  model = BaggingRegressor(max_samples=0.6,max_features=0.7)
  model.fit(X_train, y_train)
  training_err.append(np.sqrt(mean_squared_error(y_train, model.predict(X_train))))
  testing_err.append(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
  
import numpy as np
print("Bagging Regressor-Cross validation training Error",np.mean(training_err).round(2))
print("Bagging Regressor-Cross validation test Error",np.mean(testing_err).round(2))  
print("Variance b/w train and testing error:", (np.mean(testing_err)-np.mean(training_err).round(2)))

#---------------------------------------------------------------------------
#---------------------------------------------------------------------------

# Randomforests - cross validation
training_err=[]
testing_err = []
from sklearn.ensemble import RandomForestRegressor

for i in range(1,101,1):
  X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=i)
  model = RandomForestRegressor(max_samples=0.6,max_features=0.7)
  model.fit(X_train, y_train)
  training_err.append(np.sqrt(mean_squared_error(y_train, model.predict(X_train))))
  testing_err.append(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
  
import numpy as np
print("RandomForestRegressor -Cross validation training Error",np.mean(training_err).round(2))
print("RandomForestRegressor -Cross validation test Error",np.mean(testing_err).round(2))  
print("Variance b/w train and testing error:", (np.mean(testing_err)-np.mean(training_err).round(2)))

#---------------------------------------------------------------------------
#---------------------------------------------------------------------------

# Gradient Boosting - cross validation
training_err=[]
testing_err = []
from sklearn.ensemble import GradientBoostingRegressor

for i in range(1,101,1):
  X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=i)
  model = GradientBoostingRegressor(learning_rate=0.1,max_features=0.7,max_depth=3,n_estimators=100)
  model.fit(X_train, y_train)
  training_err.append(np.sqrt(mean_squared_error(y_train, model.predict(X_train))))
  testing_err.append(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
  
import numpy as np
print("GradientBoostingRegressor -Cross validation training Error",np.mean(training_err).round(2))
print("GradientBoostingRegressor -Cross validation test Error",np.mean(testing_err).round(2))  
print("Variance b/w train and testing error:", (np.mean(testing_err)-np.mean(training_err).round(2)))

#==============================================
# prompt: use grid search cv method and apply some different parameters for each inbuilt parameters for the above GradientBoostingClassifier and give the best resutls

from sklearn.model_selection import GridSearchCV

# Create a GradientBoostingClassifier object
GBC_reg = GradientBoostingRegressor()

# Define the parameter grid
param_grid = {
    'n_estimators': [100, 150, 300, 400],
    'learning_rate': [0.01, 0.1, 0.3, 0.5, 0.7,1],
    'max_depth': [1, 3, 5, 7, 9],
    'max_features': [0.6,0.8]
}

# Create a GridSearchCV object
grid_search = GridSearchCV(GBC_reg, param_grid, cv=5)

# Fit the model to the training data
grid_search.fit(X_train, y_train)

# Print the best parameters
print("Best parameters:", grid_search.best_params_)

# Print the best score
print("Best score:", grid_search.best_score_)

# Calculate the training and testing accuracies
train_acc = np.sqrt(mean_squared_error(y_train, grid_search.predict(X_train)))
test_acc = np.sqrt(mean_squared_error(y_test, grid_search.predict(X_test)))

# Print the training and testing accuracies
print("Training accuracy:", train_acc)
print("Testing accuracy:", test_acc)

#==============================================
from sklearn.model_selection import train_test_split

# Ada Boost - cross validation
training_err=[]
testing_err = []
from sklearn.ensemble import AdaBoostRegressor

for i in range(1,101,1):
  X_train, X_test, y_train, y_test = train_test_split(SS_X, Y, test_size=0.2, random_state=i)
  model = AdaBoostRegressor(learning_rate=0.1,n_estimators=100)
  model.fit(X_train, y_train)
  training_err.append(np.sqrt(mean_squared_error(y_train, model.predict(X_train))))
  testing_err.append(np.sqrt(mean_squared_error(y_test, model.predict(X_test))))
  
import numpy as np
print("AdaBoostRegressor -Cross validation training Error",np.mean(training_err).round(2))
print("AdaBoostRegressor -Cross validation test Error",np.mean(testing_err).round(2))  
print("Variance b/w train and testing error:", (np.mean(testing_err)-np.mean(training_err).round(2)))

#==============================================

#!pip install xgboost

from xgboost import XGBRegressor

model = XGBRegressor(gamma=50,
                     reg_lambda=3,
                     n_estimators=400)

training_error = []
test_error = []

for i in range(1,101):
    X_train,X_test,Y_train,Y_test = train_test_split(SS_X,Y, test_size=0.30,random_state=i)
    model.fit(X_train,Y_train)
    Y_pred_train =  model.predict(X_train)
    Y_pred_test  =  model.predict(X_test)
    training_error.append(np.sqrt(mean_squared_error(Y_train,Y_pred_train)))
    test_error.append(np.sqrt(mean_squared_error(Y_test,Y_pred_test)))
    
import numpy as np
print("cross validation training result:",np.mean(training_error).round(2))
print("cross validation test result:",np.mean(test_error).round(2))
print("Variance", (np.mean(test_error)-np.mean(training_error)).round(2))



















