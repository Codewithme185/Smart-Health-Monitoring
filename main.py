# Importing necessary libraries and loading the dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Loading the dataset
df = pd.read_csv("health_data.csv")

encode = LabelEncoder()
df["Status_Encoded"] = encode.fit_transform(df["Status"])

X = df[["Age", "Heart_Rate", "Body_Temperature", "Blood_Pressure"]]
y = df["Status_Encoded"]

# Training the Decision Tree Classifier
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X, y)

# Collecting user input for prediction
name = input("Enter Your Name: ")
age = float(input("Enter Your Age: "))

Heart_Rate = float(input('Enter Your Heart Rate(BPM): '))

Body_Temperature = float(input("Enter Body Temperature(°C) : "))

Blood_Pressure = float(input("Enter Blodd Pressure: "))

user_data = [[age, Heart_Rate, Body_Temperature, Blood_Pressure]]

prediction = model.predict(user_data)
predicted_status = encode.inverse_transform(prediction)

# Displaying the prediction result
print(f"Hello {name}, based on the provided health metrics:")
print(f"Health Status: {predicted_status[0]}")


if predicted_status[0] == "Critical":
    print("⚠️ Alert: Immediate medical attention required!")
elif predicted_status[0] == "Warning":
    print("⚠️ Warning: Please monitor health regularly.")
else:
    print("✅ Normal: Health condition is stable.")

