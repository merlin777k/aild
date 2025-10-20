#Module 2: Introduction to Linear Regression
# AILD Module 2: Building Your First AI Model
# Linear Regression with Scikit-Learn

from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("AILD MODULE 2: BUILDING A LINEAR REGRESSION MODEL")
print("=" * 60)

# Dataset
X = np.array([20, 22, 24, 26, 28, 30]).reshape(-1, 1)  # Temperature
y = np.array([200, 220, 245, 260, 300, 310])  # Sales

print("\nStep 1: Create and Train the Model")
print("-" * 60)

# Create the model
model = LinearRegression()

# Train the model (fit to data)
model.fit(X, y)

print("✓ Model created and trained successfully!")

# Extract parameters
slope = model.coef_[0]
intercept = model.intercept_
r_squared = model.score(X, y)

print(f"\nModel Parameters:")
print(f"  Slope (w₁):      {slope:.4f}")
print(f"  Intercept (b):   {intercept:.4f}")
print(f"  R² Score:        {r_squared:.4f}")

print(f"\nModel Equation: Sales = {slope:.2f} × Temperature + {intercept:.2f}")

print("\n" + "=" * 60)
print("Step 2: Understanding the Parameters")
print("=" * 60)
print(f"\nWhat does a slope of {slope:.2f} mean?")
print(f"  → For every 1°C increase in temperature,")
print(f"  → ice cream sales increase by {slope:.2f} units/day")

print(f"\nWhat does an intercept of {intercept:.2f} mean?")
print(f"  → If temperature were 0°C,")
print(f"  → we'd predict {intercept:.2f} units/day sold")

print("\n" + "=" * 60)
print("Step 3: Making Predictions")
print("=" * 60)

# Test predictions
new_temps = np.array([[25], [27], [32]])
predictions = model.predict(new_temps)

print("\nUsing our model to predict sales at new temperatures:\n")
for temp, pred in zip(new_temps.flatten(), predictions):
    print(f"  At {temp}°C → Predicted sales: {pred:.1f} units/day")

# Visualization
plt.figure(figsize=(12, 7))

# Plot original data
plt.scatter(X, y, s=120, color='steelblue', edgecolors='navy', 
            linewidth=2, label='Actual Data', zorder=3)

# Plot fitted line
X_line = np.linspace(18, 32, 100).reshape(-1, 1)
y_line = model.predict(X_line)
plt.plot(X_line, y_line, 'r-', linewidth=3, label='Fitted Line (Model)')

# Plot predictions
plt.scatter(new_temps, predictions, s=150, color='green', marker='s', 
            edgecolors='darkgreen', linewidth=2, label='Predictions', zorder=3)

# Add vertical lines from actual to predicted (residuals)
for i, (temp, actual) in enumerate(zip(X.flatten(), y)):
    pred = model.predict([[temp]])[0]
    if i == 0:
        plt.plot([temp, temp], [actual, pred], 'gray', linestyle='--', 
                linewidth=1, alpha=0.7, label='Residuals')
    else:
        plt.plot([temp, temp], [actual, pred], 'gray', linestyle='--', 
                linewidth=1, alpha=0.7)

plt.xlabel('Temperature (°C)', fontsize=12)
plt.ylabel('Ice Cream Sales (units/day)', fontsize=12)
plt.title('Linear Regression: Temperature Predicts Ice Cream Sales', 
         fontsize=14, fontweight='bold')
plt.legend(fontsize=11, loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("REFLECTION: How Well Does Our Model Work?")
print("=" * 60)
print(f"\nR² Score = {r_squared:.4f}")
print("This tells us how well our model fits the data.")
print("  → R² = 1.0 means perfect fit")
print("  → R² = 0.0 means no fit at all")

print(f"  → Our R² = {r_squared:.4f} means our model explains {r_squared*100:.1f}% of the variation!")

