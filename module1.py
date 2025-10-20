#Module 1: Data Exploration and Visualization
# AILD Module 1: Understanding the Ice Cream Data
# This notebook guides students through exploring the "Math is Fun Ice Cream" dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
temperature_celsius = np.array([20, 22, 24, 26, 28, 30])
ice_cream_sales = np.array([200, 220, 245, 260, 300, 310])

# Create a DataFrame for easy exploration
data = pd.DataFrame({
    'Temperature (°C)': temperature_celsius,
    'Ice Cream Sales (units/day)': ice_cream_sales
})

print("=" * 50)
print("AILD MODULE 1: ICE CREAM DATA EXPLORATION")
print("=" * 50)
print("\nDataset Overview:")
print(data)

# Basic statistics
print("\n" + "=" * 50)
print("Statistical Summary:")
print("=" * 50)
print(f"\nTemperature Statistics:")
print(f"  Mean: {temperature_celsius.mean():.1f}°C")
print(f"  Min: {temperature_celsius.min()}°C")
print(f"  Max: {temperature_celsius.max()}°C")

print(f"\nIce Cream Sales Statistics:")
print(f"  Mean: {ice_cream_sales.mean():.1f} units/day")
print(f"  Min: {ice_cream_sales.min()} units/day")
print(f"  Max: {ice_cream_sales.max()} units/day")

# Visual exploration
plt.figure(figsize=(10, 6))
plt.scatter(temperature_celsius, ice_cream_sales, s=100, color='steelblue', edgecolors='navy', linewidth=2)
plt.xlabel('Temperature (°C)', fontsize=12)
plt.ylabel('Ice Cream Sales (units/day)', fontsize=12)
plt.title('Relationship Between Temperature and Ice Cream Sales', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Reflection Questions for Students
print("\n" + "=" * 50)
print("REFLECTION QUESTIONS:")
print("=" * 50)
print("\n1. Looking at the scatter plot, what pattern do you notice?")
print("2. As temperature increases, what happens to ice cream sales?")
print("3. Do you think this relationship would hold at very high temperatures (e.g., 40°C)?")
print("4. Can you think of other situations where two variables are related?")

