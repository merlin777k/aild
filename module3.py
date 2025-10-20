Module 3: Interactive Exploration and Parameter Adjustment
# AILD Module 3: Understanding Slope and Intercept
# Interactive Learning with Parameter Exploration

from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

print("=" * 70)
print("AILD MODULE 3: INTERACTIVE PARAMETER EXPLORATION")
print("=" * 70)

# Original model and data
X = np.array([20, 22, 24, 26, 28, 30]).reshape(-1, 1)
y = np.array([200, 220, 245, 260, 300, 310])

model = LinearRegression()
model.fit(X, y)
slope = model.coef_[0]
intercept = model.intercept_

print("\n" + "=" * 70)
print("ACTIVITY: Exploring Different Lines")
print("=" * 70)

# Create multiple scenarios
scenarios = [
    {"name": "Gentle Slope", "slope": 5, "intercept": 100},
    {"name": "Steep Slope", "slope": 15, "intercept": 100},
    {"name": "Our Model", "slope": slope, "intercept": intercept},
    {"name": "High Baseline", "slope": slope, "intercept": 250},
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, scenario in enumerate(scenarios):
    ax = axes[idx]
    
    s = scenario["slope"]
    b = scenario["intercept"]
    # Generate line
    X_line = np.linspace(18, 32, 100)
    y_line = s * X_line + b
    
    # Plot
    ax.scatter(X, y, s=100, color='steelblue', edgecolors='navy', 
              linewidth=2, label='Actual Data', zorder=3)
    ax.plot(X_line, y_line, 'r-', linewidth=2.5, 
           label=f'Line: Sales = {s:.1f}×Temp + {b:.1f}')
    
    ax.set_xlabel('Temperature (°C)', fontsize=11)
    ax.set_ylabel('Sales (units/day)', fontsize=11)
    ax.set_title(scenario["name"], fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(18, 32)
    ax.set_ylim(100, 350)

plt.tight_layout()
plt.show()

print("\nComparison of Scenarios:\n")
print("Scenario 1 - Gentle Slope (slope=5):")
print("  → Each 1°C increase means only 5 more ice creams sold")
print("  → Less responsive to temperature changes")

print("\nScenario 2 - Steep Slope (slope=15):")
print("  → Each 1°C increase means 15 more ice creams sold")
print("  → Very responsive to temperature changes")

print(f"\nScenario 3 - Our Model (slope={slope:.2f}):")
print(f"  → Our real-world data shows slope ≈ {slope:.2f}")
print(f"  → This is the 'best fit' for our actual sales data")

print("\nScenario 4 - High Baseline (same slope, higher intercept):")
print(f"  → Same sensitivity to temperature ({slope:.2f})")
print(f"  → But we'd predict higher baseline sales")

print("\n" + "=" * 70)
print("STUDENT CHALLENGE:")
print("=" * 70)
print("\n1. If the slope is steeper, what does that tell us about the relationship?")
print("2. If the intercept is higher, what does that change?")

print("3. Why is the slope of our actual model between 'Gentle' and 'Steep'?")
print("4. Can you think of a real scenario where the intercept would be negative?")



