import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def generate_graphs():

    file_path = r"Final_Cleaned_Housing_Data.csv"
    df = pd.read_csv(file_path)

    figures = []  # ✅ Initialize this FIRST
    #distribution of districts lived in
    groupby_user = df.groupby('Which district do you currently live in?').size()
    groupby_user.plot.bar(title = 'Distribution of districts lived in')
    figures.append(plt.gcf())
    plt.close()


    #distribution of how many in native place
    groupby_user = df.groupby('Are you staying in your native place?').size()
    groupby_user.plot.bar(title = 'How many are in native place')
    figures.append(plt.gcf())
    plt.close()



    #Top 5 reasons for staying away from native

    reason_col = 'If not, what is the reason for staying away from your native place? ( If yes , type NA)'

    reasons = df[reason_col].dropna()
    reasons = reasons[~reasons.str.strip().str.lower().isin(['na', 'n/a', 'none', ''])]

    def categorize_reason(text):
        text_lower = text.lower()
        if any(keyword in text_lower for keyword in ['education', 'studies','studying','coaching', 'college', 'university', 'course']):
            return 'Education'
        elif any(keyword in text_lower for keyword in ['job', 'work', 'employment', 'business', 'career','pursue']):
            return 'Job/Work'
        elif any(keyword in text_lower for keyword in ['family', 'relatives', 'marriage', 'home']):
            return 'Family'
        elif any(keyword in text_lower for keyword in ['health', 'medical', 'hospital']):
            return 'Health'
        elif any(keyword in text_lower for keyword in ['personal', 'friends', 'social','distance','stay away','moved']):
            return 'Personal/Social'
        else:
            return 'Other'

    categorized_reasons = reasons.apply(categorize_reason)

    def refine_other(responses, original_texts):
        refined = responses.copy()
        other_mask = refined == 'Other'
        texts = original_texts[other_mask].str.strip().str.lower()
        
        mapping = {
            'Travel/Relocation': ['travel', 'relocate', 'relocation', 'move', 'tour', 'migration', 'trip', 'shift'],
            'Financial': ['money', 'finance', 'financial', 'salary', 'income', 'economics'],
            'Adventure/Experience': ['adventure', 'experience', 'explore', 'opportunity', 'new place', 'fun'],
            'Climate': ['weather', 'climate', 'environment', 'temperature']
        }
        
        new_labels = []
        for text in texts:
            assigned = False
            for category, keywords in mapping.items():
                if any(k in text for k in keywords):
                    new_labels.append(category)
                    assigned = True
                    break
            if not assigned:
                new_labels.append(None)  # Will remove later
        
        refined.loc[other_mask] = new_labels
        
        refined = refined.dropna()
        return refined

    categorized_reasons = refine_other(categorized_reasons, reasons)

    reason_counts = categorized_reasons.value_counts()
    top5_counts = reason_counts.head(5)

    plt.figure(figsize=(5, 3))
    top5_counts.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Top 5 Reasons for Staying Away from Native Place')
    plt.xlabel('Reason')
    plt.ylabel('Number of People')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #Top Districts People Have Moved To From Their Native Place

    # Column names
    district_col = 'Which district do you currently live in?'
    native_status_col = 'Are you staying in your native place?'

    # Filter rows where people are NOT staying in their native place
    moved_data = df[df[native_status_col].str.strip().str.lower() == 'no']

    # Remove 'Other' or blank district responses
    moved_data = moved_data[~moved_data[district_col].str.strip().str.lower().isin(['other', 'others', 'na', '', 'n/a'])]

    # Count most common districts
    district_counts = moved_data[district_col].value_counts()

    # Display top 5 (or all if fewer)
    print("Most common districts where people have moved to:")
    print(district_counts.head())

    # --- BAR CHART ---
    plt.figure(figsize=(5, 3))
    district_counts.head(10).plot(kind='bar', color='lightcoral', edgecolor='black')
    plt.title('Top Districts People Have Moved To From Their Native Place')
    plt.xlabel('District')
    plt.ylabel('Number of People')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #distribution of how many in rented, owned, or leased house
    groupby_user = df.groupby('Do you live in a rented, owned, or leased house?').size()
    groupby_user.plot.bar(title = 'Distribution of rented, owned, or leased house?')
    figures.append(plt.gcf())
    plt.close()


    # Step 2: Clean column names (remove extra spaces)
    df.columns = df.columns.str.strip()

    # Step 3: Rename columns for convenience
    df.rename(columns={
        "How did you purchase your house  (if rented choose NA)": "PurchaseMethod",
        "Type of housing:": "HousingType",
        "Was your house furnished or non-furnished at the time it was bought or rented": "FurnishedStatus",
        "How many bedrooms does your house have?": "BHK"
    }, inplace=True)

    # Step 4: Clean categorical data
    df["PurchaseMethod"] = df["PurchaseMethod"].str.strip()
    df["HousingType"] = df["HousingType"].str.strip()
    df["FurnishedStatus"] = df["FurnishedStatus"].str.strip().str.capitalize()
    df["BHK"] = df["BHK"].str.strip()

    # ---  How Did You Purchase Your House ---
    plt.figure(figsize=(6,6))
    purchase_data = df[df["PurchaseMethod"].str.lower() != 'na']
    purchase_counts = purchase_data["PurchaseMethod"].value_counts()
    plt.pie(purchase_counts, labels=purchase_counts.index, autopct='%1.1f%%', startangle=90, explode=[0.05]*len(purchase_counts))
    plt.title("How Did You Purchase Your House?")
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ---  BHK Distribution ---
    plt.figure(figsize=(6,6))
    df['BHK'].value_counts().plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title("Distribution of House Types (BHK)")
    plt.xlabel("BHK Type")
    plt.ylabel("Number of Houses")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ---  Types of Housing ---
    plt.figure(figsize=(8,6))

    # Filter only Independent House and Flat
    filtered_df = df[df['HousingType'].isin(['Independent House', 'Flat'])]

    # Count values
    housing_counts = filtered_df['HousingType'].value_counts()

    # Plot the bar chart
    housing_counts.plot(kind='bar', color='coral', edgecolor='black')
    plt.title("Top most 2 types of Housing")
    plt.xlabel("Housing Type")
    plt.ylabel("Number of Houses")
    plt.xticks(rotation=0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()




    # ---  Furnished or Not ---
    plt.figure(figsize=(6,6))
    furnished_counts = df['FurnishedStatus'].value_counts()
    furnished_counts.plot(kind='bar', color='lightgreen', edgecolor='black')
    plt.title("Furnished vs Non-Furnished Houses")
    plt.xlabel("Furnished Status")
    plt.ylabel("Number of Houses")
    plt.xticks(rotation=0)  # keep labels horizontal
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ==========================================================
    #  Parking Space Availability
    # ==========================================================
    plt.figure(figsize=(5, 3))
    parking_counts = df["Do you have parking space?"].value_counts(dropna=False)
    bars = plt.bar(parking_counts.index.astype(str), parking_counts.values,
                color="#5DADE2", edgecolor="black", linewidth=1.2)

    plt.title("Parking Space Availability", fontsize=14, weight="bold")
    plt.xlabel("Parking Type", fontsize=11)
    plt.ylabel("Number of Houses", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha='center', va='bottom', fontsize=9, color='black')

    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()



    # ---  Nearby facilities ---
    nearby_col = df['Which of these are nearby your house?'].dropna()
    nearby_col = nearby_col.str.replace(r'Public Amenities \(parks, gyms, etc.\)', 'PublicAmenities', regex=True)
    split_items = nearby_col.str.split(',')
    all_items = [item.strip() for sublist in split_items for item in sublist]
    all_items = ['Public Amenities (parks, gyms, etc.)' if item == 'PublicAmenities' else item for item in all_items]
    facility_counts = pd.Series(all_items).value_counts()

    plt.figure(figsize=(8,8))
    plt.pie(
        facility_counts,
        labels=facility_counts.index,
        autopct='%1.1f%%',
        startangle=90,
        colors=plt.cm.Set3.colors
    )
    plt.title("Nearby Facilities Around Houses")
    plt.axis('equal')
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    plt.close()

    # ==========================================================
    #  Number of People Wanting Improvement
    # ==========================================================
    improvement_col = "What improvements would you like to see in your living area?  (If no change, type NA)"
    valid_improvement = df[improvement_col].fillna("").astype(str).str.strip()
    need_improvement_count = valid_improvement[
        ~valid_improvement.isin(["", "na", "none", "nil", "no", "nothing", "no improvement", "no change", "yes", "y", "etc"])
    ].count()
    no_improvement_count = len(df) - need_improvement_count

    plt.figure(figsize=(5, 3))
    bars3 = plt.bar(["People Wanting Improvement", "People Satisfied"],
                    [need_improvement_count, no_improvement_count],
                    color=["#F5B041", "#82E0AA"], edgecolor="black", linewidth=1.2)

    plt.title("Number of People Wanting Improvement", fontsize=14, weight="bold")
    plt.ylabel("Count", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    for bar in bars3:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(int(bar.get_height())), ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ==========================================================
    #  Most Common Improvements Requested (Top 4 Vertical Bars)
    # ==========================================================
    def normalize_improvement(item: str):
        if not isinstance(item, str):
            item = str(item)
        text = item.strip().lower()
        skip_tokens = {"", "na", "n/a", "none", "no", "nothing", "nil", "no change", "no improvement", "yes", "y", "etc"}
        if text in skip_tokens:
            return None
        if "road" in text:
            return "Roads"
        if "clean" in text:
            return "Cleanliness"
        if "college" in text or "school" in text or "education" in text:
            return "Education/College"
        if "water" in text:
            return "Water"
        if "electric" in text or "power" in text:
            return "Electricity/Power"
        cleaned = re.sub(r'\s+', ' ', text).strip()
        return cleaned.title() if cleaned else None

    cleaned_list = []
    for raw in df[improvement_col].dropna():
        parts = re.split(r',|;|\n', str(raw))
        for part in parts:
            label = normalize_improvement(part)
            if label:
                cleaned_list.append(label)

    if cleaned_list:
        improvement_counts = pd.Series(cleaned_list).value_counts().head(4)
    else:
        improvement_counts = pd.Series(dtype=int)

    plt.figure(figsize=(5, 3))
    if not improvement_counts.empty:
        bars = plt.bar(improvement_counts.index, improvement_counts.values, color="#E74C3C", edgecolor="black")
        plt.title("Top 4 Common Improvements Requested", fontsize=13, weight="bold")
        plt.xlabel("Improvement Type")
        plt.ylabel("Number of People")
        plt.xticks(rotation=25)
        plt.grid(axis="y", linestyle="--", alpha=0.6)
        
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(int(bar.get_height())), ha='center', va='bottom', fontsize=9)
    else:
        plt.text(0.5, 0.5, "No valid improvement responses found", ha='center', va='center', fontsize=12)
        plt.axis('off')
        plt.title("Top 4 Common Improvements Requested", fontsize=13, weight="bold")

    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #Purchasing method vs housing type
    # --- Clean and normalize Housing Type ---
    df['HousingType'] = df['HousingType'].str.strip().str.lower()
    df['PurchaseMethod'] = df['PurchaseMethod'].str.strip().str.title()   # Clean purchase text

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

    # Apply cleaned housing type
    df["Cleaned_Housing_Type"] = df["HousingType"].apply(merge_housing_type)

    # ✅ Filter only Independent House and Apartment
    filtered_df = df[df["Cleaned_Housing_Type"].isin(["Independent House", "Apartment"])]

    # Remove rows without purchase method
    filtered_df = filtered_df.dropna(subset=["PurchaseMethod"])

    plt.figure(figsize=(10,6))
    sns.countplot(
        data=filtered_df,
        x="Cleaned_Housing_Type",
        hue="PurchaseMethod",
        palette="tab10",
        edgecolor="black"
    )

    plt.title("Independent House vs Apartment — Purchase Method", fontsize=14, weight='bold')
    plt.xlabel("Housing Type")
    plt.ylabel("Number of Respondents")
    plt.xticks(rotation=10)
    plt.legend(title="Purchase Method")
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #Ownership type vs purchased method
    # Clean text
    df['Do you live in a rented, owned, or leased house?'] = df['Do you live in a rented, owned, or leased house?'].str.strip().str.title()
    df['PurchaseMethod'] = df['PurchaseMethod'].str.strip().str.title()

    # ✅ Filter only Rented and Owned
    filtered_df = df[df['Do you live in a rented, owned, or leased house?'].isin(['Rented', 'Owned'])]

    plt.figure(figsize=(9,5))
    sns.countplot(
        data=filtered_df,
        x='Do you live in a rented, owned, or leased house?',
        hue='PurchaseMethod',
        palette='tab10',
        edgecolor='black'
    )

    plt.title("Ownership Type vs Purchase Method (Rented & Owned)", fontsize=14, weight='bold')
    plt.xlabel("Ownership Type")
    plt.ylabel("Number of Respondents")
    plt.xticks(rotation=0)
    plt.legend(title="Purchase Method")
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    ownership = "Do you live in a rented, owned, or leased house?"
    housing_raw = "HousingType"
    furnish = "FurnishedStatus"

    # keep only Owned + Rented
    df = df[df[ownership].str.lower().isin(["owned","rented"])]

    # clean + keep only Apartment & Independent House
    df[housing_raw] = df[housing_raw].astype(str).str.strip().str.lower()

    def merge_housing(val):
        if "apartment" in val or "flat" in val:
            return "Apartment"
        if "independent" in val or "individual" in val or "house" in val:
            return "Independent House"
        return None

    df["CleanHousing"] = df[housing_raw].apply(merge_housing)
    df = df[df["CleanHousing"].isin(["Apartment","Independent House"])]

    #  Ownership vs Housing Type 
    ct1 = pd.crosstab(df[ownership], df["CleanHousing"])
    ax1 = ct1.plot(kind="bar", figsize=(9,5), edgecolor="black", linewidth=1.2)

    plt.title("Ownership vs Housing Type", fontsize=14, weight="bold")
    plt.xlabel("Ownership Type", fontsize=11)
    plt.ylabel("Count", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    ax1.legend(title="Housing Type", bbox_to_anchor=(1.20,1), loc='upper left')
    plt.subplots_adjust(right=0.78)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #  Furnishing Status vs Ownership Type 
    ct2 = pd.crosstab(df[ownership], df[furnish])
    ax2 = ct2.plot(kind="bar", figsize=(9,5), edgecolor="black", linewidth=1.2)

    plt.title("Furnishing Status vs Ownership Type", fontsize=14, weight="bold")
    plt.xlabel("Ownership Type", fontsize=11)
    plt.ylabel("Count", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    ax2.legend(bbox_to_anchor=(1.20,1), loc='upper left')
    plt.subplots_adjust(right=0.78)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    #House price vs BHK

    # ✅ Correct column names after renaming
    rent_col = "Approximate price of house (monthly rent or Total Amount)  in Rupees"
    bhk_col = "BHK"
    owning_col = "Do you live in a rented, owned, or leased house?"

    # Clean text values
    df[owning_col] = df[owning_col].str.strip().str.lower()

    price_df = df[df[owning_col] == "owned"]
    price_df[rent_col] = pd.to_numeric(price_df[rent_col], errors="coerce")
    price_df = price_df.dropna(subset=[rent_col, bhk_col])

    avg_price = price_df.groupby(bhk_col)[rent_col].mean().reset_index()

    plt.figure(figsize=(8,5))
    sns.barplot(data=avg_price, x=bhk_col, y=rent_col, edgecolor="black", palette="Greens")

    plt.title("Average Purchase Price by BHK", fontsize=14, weight='bold')
    plt.xlabel("Number of Bedrooms (BHK)")
    plt.ylabel("Average House Price (₹)")
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()


    # ---  Distribution of housing type by district ---
    ownership_counts = df.groupby(['Which district do you currently live in?', 'Do you live in a rented, owned, or leased house?']).size().unstack(fill_value=0)
    ownership_counts.plot(kind='bar', stacked=True, figsize=(10,6), colormap='tab20c', edgecolor='black')
    plt.title("Distribution of Housing Type by District")
    plt.xlabel("District")
    plt.ylabel("Number of Respondents")
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Housing Type')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    figures.append(plt.gcf())
    plt.close()

    plt.close()



    
    plt.close('all')
    return figures

# Uncomment for standalone testing
# if __name__ == "__main__":
#     for f in generate_graphs():
#         f.show()

