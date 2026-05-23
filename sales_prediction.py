import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("sales_data.csv")

# Features and labels
X = data[['Month']]
y = data['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future sales
future_months = pd.DataFrame({
    'Month': [13, 14, 15, 16]
})

predictions = model.predict(future_months)

# Print predictions
print("Future Sales Predictions:")
for month, sale in zip(future_months['Month'], predictions):
    print(f"Month {month}: {sale:.2f}")

# Plot graph
plt.scatter(X, y, color='blue', label='Actual Sales')
plt.plot(future_months, predictions, color='red', marker='o', label='Predicted Sales')

plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction Using Historical Data")
plt.legend()

# Save graph
plt.savefig("output.png")

# Show graph
plt.show()