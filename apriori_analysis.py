# ------------------------------------------------------------
# Apriori Algorithm (Streamlit-compatible version)
# ------------------------------------------------------------
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Function to Generate Apriori Analysis Results for Streamlit
# ------------------------------------------------------------
def generate_apriori():
    # 🧾 Load dataset
    file_path = "Final_Cleaned_Housing_Data.csv"  # ✅ Adjust path as per your project
    df = pd.read_csv(file_path)

    # -----------------------
    # STEP 1: column mapping dictionary
    # -----------------------
    column_mapping = {
        'Are you staying in your native place?': 'nativePlace',
        'If not, what is the reason for staying away from your native place? ( If yes , type NA)': 'reasonAway',
        'Do you live in a rented, owned, or leased house?': 'ownershipType',
        'How did you purchase your house  (if rented choose NA)': 'purchaseMethod',
        'How many bedrooms does your house have?': 'bhkType',
        'Type of housing:': 'housingType',
        'Was your house furnished or non-furnished at the time it was bought or rented': 'furnishingStatus',
        'Do you have parking space?': 'parkingSpace',
        'Approximate price of house (monthly rent or Total Amount)  in Rupees': 'housePrice',
        'Which of these are nearby your house?': 'nearbyFacilities',
        'How satisfied are you with your current house?  (1 - very unsatisfied to 5 - very satisfied )': 'houseSatisfaction'
    }

    # -----------------------
    # STEP 2: Create transactions
    # -----------------------
    transactions = []
    for _, row in df.iterrows():
        t = []
        for col in df.columns:
            col_new = column_mapping.get(col, col)
            val = str(row[col]).strip()
            if val != "nan":
                if col_new == "bhkType":
                    val = val + "BHK"
                t.append(f"{col_new}={val}")
        transactions.append(t)

    # -----------------------
    # STEP 3: One-hot Encode
    # -----------------------
    te = TransactionEncoder()
    te_data = te.fit(transactions).transform(transactions)
    data = pd.DataFrame(te_data, columns=te.columns_)

    # -----------------------
    # STEP 4: Apriori
    # -----------------------
    frequent_itemsets = apriori(data, min_support=0.20, use_colnames=True)

    # -----------------------
    # STEP 5: Association rules (Confidence metric)
    # -----------------------
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.50)

    # -----------------------
    # STEP 6: Prepare tables for Streamlit display
    # -----------------------
    top_rules = rules.sort_values(by="lift", ascending=False).head(10)
    top_itemsets = frequent_itemsets.sort_values(by="support", ascending=False).head(10)

    # -----------------------
    # STEP 7: Plot chart — top 10 frequent itemsets
    # -----------------------
    plt.figure(figsize=(10, 6))
    plt.barh(
        top_itemsets["itemsets"].astype(str),
        top_itemsets["support"],
        color="#7FB3D5",
        edgecolor="black"
    )
    plt.title("Top 10 Frequent Itemsets", fontsize=13, weight="bold")
    plt.xlabel("Support")
    plt.ylabel("Itemsets")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    fig = plt.gcf()
    plt.close(fig)

    # Return figure and DataFrames for Streamlit
    return fig, top_itemsets, top_rules
