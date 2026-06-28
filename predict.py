import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ----------------------------
# Load Dataset
# ----------------------------
data = pd.read_csv("neet_registration.csv", thousands=",")



# Independent Variable (Year)
X = data[['Year']]

# Dependent Variable (Students)
y = data['Students']

# ----------------------------
# Train Model
# ----------------------------
model = LinearRegression()
model.fit(X, y)

# ----------------------------
# Predict Future Years
# ----------------------------
future_years = np.arange(2026, 2036).reshape(-1, 1)
predictions = model.predict(future_years)

# Convert predictions to integers
predictions = predictions.astype(int)

# Create Prediction DataFrame
future_df = pd.DataFrame({
    "Year": future_years.flatten(),
    "Students": predictions
})

# Save Predictions
future_df.to_csv("predicted_neet.csv", index=False)

# ----------------------------
# Combine Actual + Predicted
# ----------------------------
print("Actual Data:")
print(data)

print("\nPredicted Data:")
print(future_df)
combined = pd.concat([data, future_df], ignore_index=True)

# ----------------------------
# Plot Bar Chart
# ----------------------------
plt.figure(figsize=(14,7))

colors = []

for year in combined["Year"]:
    if year <= 2025:
        colors.append("royalblue")
    else:
        colors.append("orange")

bars = plt.bar(
    combined["Year"].astype(str),
    combined["Students"],
    color=colors
)

plt.title("NEET Registration Prediction (2015-2035)", fontsize=16)
plt.xlabel("Year", fontsize=12)
plt.ylabel("Registered Students", fontsize=12)

plt.xticks(rotation=45)

# Display values on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{int(height):,}",
        ha='center',
        va='bottom',
        fontsize=7,
        rotation=90
    )

plt.tight_layout()
plt.savefig("neet_prediction_chart.png")
plt.show()

# ----------------------------
# Print Predictions
# ----------------------------

print("\nPredicted NEET Registrations\n")
print(future_df)

print("\nPrediction completed successfully!")
print("Prediction file saved as predicted_neet.csv")
print("Chart saved as neet_prediction_chart.png")