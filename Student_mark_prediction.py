# Student Marks Prediction using Linear Regression

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Create dataset
data = {
    'study_hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'marks': [20, 25, 35, 40, 50, 60, 65, 75, 85, 95]
}

df = pd.DataFrame(data)

# Step 3: Inspect dataset
print("Dataset:")
print(df)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Description:")
print(df.describe())

# Step 4: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 5: Check invalid values
print("\nInvalid Values:")
print(df[(df['study_hours'] < 0) |
         (df['marks'] < 0) |
         (df['marks'] > 100)])

# Step 6: Define X and y
X = df[['study_hours']]
y = df['marks']

# Step 7: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 8: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 9: Predict test data
y_pred = model.predict(X_test)

# Step 10: Evaluate model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Step 11: Predict marks for new input
hours = [[7.5]]
predicted_marks = model.predict(hours)

print("\nPrediction:")
print("Study Hours:", hours[0][0])
print("Predicted Marks:", predicted_marks[0])

# Step 12: Visualize results
plt.scatter(X, y, color='blue', label='Actual Marks')
plt.plot(X, model.predict(X), color='red',
         label='Regression Line')

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()
