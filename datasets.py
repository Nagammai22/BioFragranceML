import random
import pandas as pd

# Possible scent families
scents = ["Floral", "Citrus", "Woody", "Fresh", "Sweet"]

def decide_scent(hr, temp, sys, dia):
    """
    Logic to assign a scent label based on vitals.
    This is ONLY to create training data.
    ML model will later learn this pattern.
    """
    if hr > 95 or sys > 140:
        return "Woody"      # calming
    elif temp > 37.5:
        return "Citrus"     # cooling
    elif hr < 70 and temp < 36.5:
        return "Sweet"      # energizing
    elif 70 <= hr <= 85:
        return "Floral"     # balanced mood
    else:
        return "Fresh"

data = []

for _ in range(500):  # 500 rows of data
    hr = random.randint(55, 120)          # Heart rate
    temp = round(random.uniform(35.5, 38.5), 1)  # Body temp
    sys = random.randint(100, 160)        # Systolic BP
    dia = random.randint(60, 100)         # Diastolic BP

    scent = decide_scent(hr, temp, sys, dia)

    data.append([hr, temp, sys, dia, scent])

# Create DataFrame
df = pd.DataFrame(data, columns=[
    "HeartRate", "Temperature", "SystolicBP", "DiastolicBP", "Scent"
])

# Save to CSV
df.to_csv("data.csv", index=False)

print("Dataset created as data.csv with 500 rows.")
