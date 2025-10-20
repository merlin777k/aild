#Module 4: Real-World Applications
# AILD Module 4: Applying Linear Regression to Local Problems
# Students work with diverse datasets

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

print("=" * 70)
print("AILD MODULE 4: REAL-WORLD APPLICATIONS")
print("=" * 70)

# Application 1: Agricultural Productivity
print("\n" + "=" * 70)
print("APPLICATION 1: RAINFALL AND RICE CROP YIELD")
print("=" * 70)

rainfall_mm = np.array([300, 350, 400, 450, 500, 550, 600]).reshape(-1, 1)
rice_yield_kg_per_hectare = np.array([2500, 3200, 3800, 4100, 4500, 4800, 5000])

model_ag = LinearRegression()
model_ag.fit(rainfall_mm, rice_yield_kg_per_hectare)

print(f"\nModel Equation: Yield = {model_ag.coef_[0]:.2f} × Rainfall + {model_ag.intercept_:.2f}")
print(f"\nInterpretation:")
print(f"  For every additional 100mm of rainfall,")
print(f"  rice yield increases by {model_ag.coef_[0]*100:.0f} kg/hectare")

# Prediction
new_rainfall = np.array([[475]])
predicted_yield = model_ag.predict(new_rainfall)
print(f"\nPrediction: If rainfall is 475mm, expected yield = {predicted_yield[0]:.0f} kg/hectare")

# Visualization
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.scatter(rainfall_mm, rice_yield_kg_per_hectare, s=100, color='green', edgecolors='darkgreen', linewidth=2)
X_line = np.linspace(290, 610, 100).reshape(-1, 1)
plt.plot(X_line, model_ag.predict(X_line), 'r-', linewidth=2.5)
plt.xlabel('Rainfall (mm)', fontsize=11)
plt.ylabel('Rice Yield (kg/hectare)', fontsize=11)
plt.title('Rainfall → Rice Crop Yield', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)

# Application 2: Study Hours and Exam Performance
print("\n" + "=" * 70)
print("APPLICATION 2: STUDY HOURS AND EXAM SCORES")
print("=" * 70)

study_hours = np.array([2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
exam_scores = np.array([55, 62, 72, 78, 85, 88, 92])

model_study = LinearRegression()
model_study.fit(study_hours, exam_scores)

print(f"\nModel Equation: Score = {model_study.coef_[0]:.2f} × StudyHours + {model_study.intercept_:.2f}")
print(f"\nInterpretation:")
print(f"  For every additional hour of study,")
print(f"  exam score increases by {model_study.coef_[0]:.1f} points")

# Prediction
new_study = np.array([[6.5]])
predicted_score = model_study.predict(new_study)
print(f"\nPrediction: If you study 6.5 hours, expected exam score = {predicted_score[0]:.0f}")

# Visualization
plt.subplot(1, 2, 2)
plt.scatter(study_hours, exam_scores, s=100, color='purple', edgecolors='indigo', linewidth=2)
X_line = np.linspace(1.5, 8.5, 100).reshape(-1, 1)
plt.plot(X_line, model_study.predict(X_line), 'r-', linewidth=2.5)
plt.xlabel('Study Hours', fontsize=11)
plt.ylabel('Exam Score', fontsize=11)
plt.title('Study Hours → Exam Performance', fontsize=12, fontweight='bold')

plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Student Challenge
print("\n" + "=" * 70)
print("YOUR CHALLENGE:")
print("=" * 70)
print("\nThink about a relationship you're curious about:")
print("  • Plant height → Amount of sunlight received")
print("  • Social media posts → Number of likes")
print("  • Community resources → Health outcomes")
print("  • (Your own idea)")
print("\nIdentify 6-8 data points, build a model, and interpret the results!")



