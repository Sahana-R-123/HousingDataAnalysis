import pandas as pd
import re
import numpy as np

# ==========================================================
# STEP 1: Load dataset and prepare
# ==========================================================
file_path = "C:/Users/srivi/OneDrive/Desktop/Documents/dm_project/dm_project/Housing Data Analysis Final.csv"

# keep_default_na=False ensures literal "NA" stays as text
df = pd.read_csv(file_path, keep_default_na=False, na_values=[""])
df.columns = df.columns.str.strip()  # clean column names

# ==========================================================
# STEP 2: Clean textual columns
# ==========================================================
col1 = 'What improvements would you like to see in your living area?  (If no change, type NA)'
col2 = 'If not, what is the reason for staying away from your native place? ( If yes , type NA)'

replace_values = {
    "not applicable", "no", "nothing", "no improvement", "ok", "no",
    "no change", "nil", "if no change", "na", "n/a", "-", "none"
}

def clean_value(val):
    if pd.isna(val):
        return val
    val_clean = str(val).strip().lower()
    if val_clean in replace_values:
        return "NA"
    return val

# Apply cleaning to both text columns
df[col1] = df[col1].apply(clean_value)
df[col2] = df[col2].apply(clean_value)

# ==========================================================
# STEP 3: Clean and standardize price column
# ==========================================================
col = "Approximate price of house (monthly rent or Total Amount)  in Rupees"

def clean_price(value):
    if pd.isna(value):
        return None

    value = str(value).lower().strip()

    # Remove symbols, commas, brackets, text
    value = re.sub(r'[₹,()]', '', value)
    value = value.replace('rs', '').replace('rupees', '').replace('inr', '').strip()

    # Handle shorthand like 30l or 25k
    if re.match(r'^\d+(\.\d+)?l$', value):
        return float(re.findall(r'\d+\.?\d*', value)[0]) * 100000
    if re.match(r'^\d+(\.\d+)?k$', value):
        return float(re.findall(r'\d+\.?\d*', value)[0]) * 1000

    # Handle 'lakh', 'lac', 'crore'
    if 'lakh' in value or 'lac' in value:
        num = re.findall(r'\d+\.?\d*', value)
        return float(num[0]) * 100000 if num else None
    if 'crore' in value:
        num = re.findall(r'\d+\.?\d*', value)
        return float(num[0]) * 10000000 if num else None
    if 'k' in value:
        num = re.findall(r'\d+\.?\d*', value)
        return float(num[0]) * 1000 if num else None

    # Extract number safely
    num = re.findall(r'\d+\.?\d*', value)
    if not num:
        return None

    try:
        val = float(num[0])
    except ValueError:
        return None

    # Handle exponential notation (e.g., 4.32e5)
    if 'e' in value:
        try:
            val = float(value)
        except:
            pass

    return val

# Apply the cleaning
df[col] = df[col].apply(clean_price)

# ==========================================================
# STEP 4: Handle outliers and fill missing values
# ==========================================================
# Remove unrealistic prices
df.loc[df[col] > 1e8, col] = np.nan   # > ₹10 crore
df.loc[df[col] < 500, col] = np.nan   # < ₹500

# Grouping columns for mean imputation
group_cols = [
    "Which district do you currently live in?",
    "Do you live in a rented, owned, or leased house?",
    "How many bedrooms does your house have?",
    "Was your house furnished or non-furnished at the time it was bought or rented",
    "Type of housing:"
]

# Fill missing with group means, then overall mean
before_fill = df[col].isna().sum()
group_means = df.groupby(group_cols)[col].transform('mean')
df[col] = df[col].fillna(group_means)
df[col] = df[col].fillna(df[col].mean())
after_fill = df[col].isna().sum()

# ==========================================================
# STEP 5: Save cleaned dataset
# ==========================================================
print(f"✅ Missing before fill: {before_fill}")
print(f"✅ Missing after fill: {after_fill}")
print(f"✅ Final dtype: {df[col].dtype}")
print(f"✅ Value range: {df[col].min()} to {df[col].max()}")

df.to_csv("Final_Cleaned_Housing_Data.csv", index=False)
print("✅ Final cleaned dataset saved as Final_Cleaned_Housing_Data.csv")
