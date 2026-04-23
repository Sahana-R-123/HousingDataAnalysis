import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

def generate_graphs():
    file_path = r"Final_Cleaned_Housing_Data.csv"
    df = pd.read_csv(file_path)
    figures = []

    # ==========================================================
    # 🌟 Top 3 Amenities Most Likely to Give High Satisfaction Scores
    # ==========================================================
    def clean_amenity_name(name):
        name = str(name).strip().lower()
        name = re.sub(r'\(.*?\)', '', name)
        name = name.replace('.', '').replace(',', '').strip()

        if name in {"etc", "etc)", "etc.,", "etc,)", "etc.)", "etc.,)"}:
            return None
        if any(keyword in name for keyword in ["park", "gym", "playground", "community", "hall", "temple", "garden"]):
            return "Public Amenities"

        cleaned = name.title().strip()
        return cleaned if cleaned else None

    amenities_col = "Which of these are nearby your house?"
    satisfaction_col = "How satisfied are you with your current house?  (1 - very unsatisfied to 5 - very satisfied )"

    amenity_rows = []
    for _, row in df.iterrows():
        amenities = [a.strip() for a in str(row[amenities_col]).split(",") if a.strip()]
        for amenity in amenities:
            cleaned_name = clean_amenity_name(amenity)
            if cleaned_name:
                amenity_rows.append({"Amenity": cleaned_name, "Satisfaction": row[satisfaction_col]})

    amenity_df = pd.DataFrame(amenity_rows).dropna(subset=["Satisfaction"])
    amenity_df["Satisfaction"] = amenity_df["Satisfaction"].astype(float)

    high_sat_stats = (
        amenity_df.groupby("Amenity")["Satisfaction"]
        .apply(lambda x: (x >= 4).mean() * 100)
        .sort_values(ascending=False)
    )

    top3_amenities = high_sat_stats.head(3)

    plt.figure(figsize=(7, 4))
    bars = plt.bar(top3_amenities.index, top3_amenities.values, color="#58D68D", edgecolor="black")
    plt.title("Top 3 Amenities Likely to Give High Satisfaction Scores", fontsize=13, weight="bold")
    plt.xlabel("Amenity")
    plt.ylabel("Percentage of High Ratings (≥ 4)")
    plt.ylim(0, 100)
    plt.xticks(rotation=25, ha='right')
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}%", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    # ==========================================================
    # Average Satisfaction by Ownership Type
    # ==========================================================
    ownership_col = "Do you live in a rented, owned, or leased house?"
    data = df[[ownership_col, satisfaction_col]].dropna()
    data[satisfaction_col] = pd.to_numeric(data[satisfaction_col], errors='coerce')

    avg_satisfaction = data.groupby(ownership_col)[satisfaction_col].mean().reset_index()

    plt.figure(figsize=(7, 4))
    sns.barplot(x=ownership_col, y=satisfaction_col, data=avg_satisfaction, palette="coolwarm")
    plt.title("Average Satisfaction by Ownership Type", fontsize=13, weight='bold')
    plt.xlabel("Ownership Type")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.ylim(0, 5)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    # ==========================================================
    # Average Satisfaction by Furnishing Type
    # ==========================================================
    furnishing_col = "Was your house furnished or non-furnished at the time it was bought or rented"
    data = df[[furnishing_col, satisfaction_col]].dropna()
    data[satisfaction_col] = pd.to_numeric(data[satisfaction_col], errors='coerce')

    avg_satisfaction = data.groupby(furnishing_col)[satisfaction_col].mean().reset_index()

    plt.figure(figsize=(7, 4))
    sns.barplot(x=furnishing_col, y=satisfaction_col, data=avg_satisfaction, palette="viridis")
    plt.title("Average Satisfaction by Furnishing Type", fontsize=13, weight='bold')
    plt.xlabel("Furnishing Type")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.ylim(0, 5)
    plt.xticks(rotation=15)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    
    # ==========================================================
    # Average Satisfaction by Parking Availability
    # ==========================================================
    # Find column that contains "parking"
    parking_col = [col for col in df.columns if "parking" in col.lower()][0]
    satisfaction_col = [col for col in df.columns if "satisfied" in col.lower()][0]

    data = df[[parking_col, satisfaction_col]].dropna()
    data[satisfaction_col] = pd.to_numeric(data[satisfaction_col], errors='coerce')

    avg_satisfaction = data.groupby(parking_col)[satisfaction_col].mean().reset_index()

    plt.figure(figsize=(7, 4))
    sns.barplot(x=parking_col, y=satisfaction_col, data=avg_satisfaction, palette="Set2")
    plt.title("Average Satisfaction by Parking Availability", fontsize=13, weight='bold')
    plt.xlabel("Parking Space Availability")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.ylim(0, 5)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ==========================================================
    # Top Satisfaction of Housing
    # ==========================================================
    type_col = "Type of housing:"
    data = df[[type_col, satisfaction_col]].dropna()
    data[type_col] = data[type_col].str.strip().str.lower()

    def merge_housing_type(value):
        if "independent" in value or "house" in value:
            return "Independent House"
        elif "rented" in value or "rent" in value:
            return "Rented Building"
        elif "apartment" in value or "flat" in value:
            return "Apartment"
        elif "hostel" in value:
            return "Hostel"
        elif "quarter" in value or "govt" in value or "government" in value:
            return "Quarters"
        else:
            return None

    data["Cleaned_Housing_Type"] = data[type_col].apply(merge_housing_type)
    data = data.dropna(subset=["Cleaned_Housing_Type"])
    data[satisfaction_col] = pd.to_numeric(data[satisfaction_col], errors='coerce')

    avg_satisfaction = (
        data.groupby("Cleaned_Housing_Type")[satisfaction_col]
        .mean()
        .reset_index()
        .sort_values(by=satisfaction_col, ascending=False)
    )

    plt.figure(figsize=(7, 4))
    sns.barplot(x="Cleaned_Housing_Type", y=satisfaction_col, data=avg_satisfaction, palette="crest")
    plt.title("Top Satisfaction of Housing", fontsize=13, weight='bold')
    plt.xlabel("Type of Housing")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.ylim(0, 5)
    plt.xticks(rotation=15)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    # ==========================================================
    # Satisfaction by Bedrooms
    # ==========================================================
    df.columns = [col.strip() for col in df.columns]
    bedroom_col = "How many bedrooms does your house have?"

    plt.figure(figsize=(7, 4))
    df.groupby(bedroom_col)[satisfaction_col].mean().plot(
        kind='bar', color='skyblue', edgecolor='black'
    )
    plt.title("Average Satisfaction by Number of Bedrooms", fontsize=13, weight='bold')
    plt.xlabel("Number of Bedrooms")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    # ==========================================================
    # Satisfaction based on Districts
    # ==========================================================
    plt.figure(figsize=(7, 4))
    district_satisfaction = df.groupby('Which district do you currently live in?')[satisfaction_col].mean()
    top3_districts = district_satisfaction.sort_values(ascending=False).head(10)
    top3_districts.plot(kind='bar', color='lightgreen', edgecolor='black')
    plt.title("Top 10 Districts by Average Satisfaction", fontsize=13, weight='bold')
    plt.xlabel("District")
    plt.ylabel("Average Satisfaction (1–5)")
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    return figures
