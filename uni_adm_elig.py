'''
University Admission Eligibility Predictor
Objective
Predict student admission eligibility.
Requirements
    Academic marks
    Entrance score
    Reservation category
    Interview marks
    Eligibility prediction
    Merit ranking dashboard
    Admission analytics report
'''

# Student Admission Dataset Creation
import pandas as pd
import numpy as np

np.random.seed(42)

categories = [
    "General",
    "OBC",
    "SC",
    "ST"
]

data = {
    "academic_marks": np.random.randint(50, 100, 100),
    "entrance_score": np.random.randint(40, 100, 100),
    "reservation_category": np.random.choice(categories, 100),
    "interview_marks": np.random.randint(40, 100, 100),
    "eligible": np.random.randint(0, 2, 100)
}

df = pd.DataFrame(data)

df.to_csv("admission_dataset.csv", index=False)

print("Dataset Created Successfully")
print(df.head())

# Academic Marks Analysis
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Graph
# -----------------------------------
plt.figure(figsize=(8, 5))

plt.hist(
    data['academic_marks']
)

plt.xlabel("Academic Marks")
plt.ylabel("Student Count")
plt.title("Academic Marks Analysis")
plt.show()

# Entrance Score Analysis
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Graph
# -----------------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    data['entrance_score'],
    data['interview_marks']
)

plt.xlabel("Entrance Score")
plt.ylabel("Interview Marks")
plt.title("Entrance Score vs Interview Marks")
plt.grid(True)
plt.show()

# Reservation Category Analysis
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Category Count
# -----------------------------------
category_counts = data[
    'reservation_category'
].value_counts()

category_counts.plot(kind='bar')
plt.xlabel("Reservation Category")
plt.ylabel("Student Count")
plt.title("Reservation Category Analysis")
plt.show()

# Eligibility Prediction Model
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Encode Category
# -----------------------------------
encoder = LabelEncoder()

data['reservation_category'] = encoder.fit_transform(
    data['reservation_category']
)

# -----------------------------------
# Features and Target
# -----------------------------------
X = data[[
    'academic_marks',
    'entrance_score',
    'reservation_category',
    'interview_marks'
]]

y = data['eligible']

# -----------------------------------
# Split Dataset
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Train Model
# -----------------------------------
model = RandomForestClassifier(
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------------
# Prediction
# -----------------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy, 2))

# Real-Time Eligibility Prediction
import pandas as pd

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import RandomForestClassifier

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Encode Category
# -----------------------------------
encoder = LabelEncoder()

data['reservation_category'] = encoder.fit_transform(
    data['reservation_category']
)

# -----------------------------------
# Features and Target
# -----------------------------------
X = data[[
    'academic_marks',
    'entrance_score',
    'reservation_category',
    'interview_marks'
]]

y = data['eligible']

# -----------------------------------
# Train Model
# -----------------------------------
model = RandomForestClassifier(
    random_state=42
)

model.fit(X, y)

# -----------------------------------
# User Input
# -----------------------------------
academic_marks = float(
    input("Enter Academic Marks: ")
)

entrance_score = float(
    input("Enter Entrance Score: ")
)

category = input(
    "Enter Category (General/OBC/SC/ST): "
)

interview_marks = float(
    input("Enter Interview Marks: ")
)

# -----------------------------------
# Encode Input
# -----------------------------------
category_encoded = encoder.transform(
    [category]
)[0]

# -----------------------------------
# Prediction
# -----------------------------------
input_data = pd.DataFrame([[
    academic_marks,
    entrance_score,
    category_encoded,
    interview_marks
]], columns=[
    'academic_marks',
    'entrance_score',
    'reservation_category',
    'interview_marks'
])

prediction = model.predict(input_data)[0]

# -----------------------------------
# Result
# -----------------------------------
if prediction == 1:
    print("\nStudent ELIGIBLE for Admission")
else:
    print("\nStudent NOT ELIGIBLE")

# Merit Ranking Dashboard
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Merit Score Calculation
# -----------------------------------
data['merit_score'] = (
    data['academic_marks'] * 0.4 +
    data['entrance_score'] * 0.4 +
    data['interview_marks'] * 0.2
)

# -----------------------------------
# Top Students
# -----------------------------------
top_students = data.sort_values(
    by='merit_score',
    ascending=False
).head(10)

print(top_students)

# -----------------------------------
# Graph
# -----------------------------------
plt.figure(figsize=(10, 5))

plt.bar(
    top_students.index.astype(str),
    top_students['merit_score']
)

plt.xlabel("Student Index")
plt.ylabel("Merit Score")
plt.title("Top 10 Merit Ranking Dashboard")
plt.show()

# Admission Analytics Report
import pandas as pd

# -----------------------------------
# Load Dataset
# -----------------------------------
data = pd.read_csv("admission_dataset.csv")

# -----------------------------------
# Analytics
# -----------------------------------
total_students = len(data)

eligible_students = len(
    data[data['eligible'] == 1]
)

not_eligible = len(
    data[data['eligible'] == 0]
)

print("Admission Analytics Report")

print("----------------------------")

print("Total Students:", total_students)

print("Eligible Students:", eligible_students)

print("Not Eligible:", not_eligible)

print(
    "Eligibility Percentage:",
    round((eligible_students / total_students) * 100, 2),
    "%"
)

