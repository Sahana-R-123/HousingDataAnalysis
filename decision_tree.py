import pandas as pd
import math
from collections import Counter
import matplotlib.pyplot as plt


# ---------- ENTROPY ----------
def info_D(data, tar_attr):
    values = [record[tar_attr] for record in data]
    counter = Counter(values)
    total = len(data)
    ent = 0
    for ct in counter.values():
        prob = ct / total
        ent -= prob * math.log2(prob)
    return ent


# ---------- INFORMATION GAIN ----------
def info_gain(data, attr, tar_attr):
    total_info_D = info_D(data, tar_attr)
    values = set(record[attr] for record in data)
    weighted_info = 0
    for val in values:
        subset = [record for record in data if record[attr] == val]
        weighted_info += (len(subset) / len(data)) * info_D(subset, tar_attr)
    return total_info_D - weighted_info


# ---------- MAJORITY CLASS ----------
def majority_class(data, tar_attr):
    values = [record[tar_attr] for record in data]
    return Counter(values).most_common(1)[0][0]


# ---------- DECISION TREE ----------
def decision_tree(data, attributes, tar_attr):
    tar_values = [record[tar_attr] for record in data]

    if tar_values.count(tar_values[0]) == len(tar_values):
        return tar_values[0]
    if not attributes:
        return majority_class(data, tar_attr)

    gains = [(attr, info_gain(data, attr, tar_attr)) for attr in attributes]
    best_attr = max(gains, key=lambda x: x[1])[0]

    tree = {best_attr: {}}

    for val in set(record[best_attr] for record in data):
        subset = [record for record in data if record[best_attr] == val]
        if not subset:
            tree[best_attr][val] = majority_class(data, tar_attr)
        else:
            new_attrs = [a for a in attributes if a != best_attr]
            tree[best_attr][val] = decision_tree(subset, new_attrs, tar_attr)

    return tree


# ---------- PRETTY PRINT ----------
def visualize_tree(tree, indent=""):
    lines = []
    if not isinstance(tree, dict):
        lines.append(indent + "→ " + str(tree))
        return lines

    for attr, branches in tree.items():
        lines.append(f"{indent}{attr}:")
        for val, subtree in branches.items():
            lines.append(f"{indent} ├── {val}:")
            lines.extend(visualize_tree(subtree, indent + " │   "))
    return lines


# ---------- GENERATE STREAMLIT FIGURE ----------
def generate_tree():
    file_path = "Final_Cleaned_Housing_Data.csv"  # Adjust path
    df = pd.read_csv(file_path)

    df.rename(columns={
        "How many bedrooms does your house have?": "BHK",
        "Type of housing:": "HousingType",
        "Was your house furnished or non-furnished at the time it was bought or rented": "FurnishedStatus",
        "How satisfied are you with your current house?  (1 - very unsatisfied to 5 - very satisfied )": "Satisfaction"
    }, inplace=True)

    df["HousingType"] = df["HousingType"].astype(str).str.lower().str.strip()
    df = df[df["HousingType"].isin(["apartment", "flat", "independent house", "individual house", "house"])]

    df["HousingType"] = df["HousingType"].replace({
        "apartment": "Apartment",
        "flat": "Apartment",
        "independent house": "Independent House",
        "individual house": "Independent House",
        "house": "Independent House"
    })

    attributes = [
        "Do you live in a rented, owned, or leased house?",
        "HousingType",
        "FurnishedStatus",
        "Do you have parking space?",
        "BHK"
    ]
    tar_attr = "Satisfaction"

    df = df[attributes + [tar_attr]].dropna()
    dataset = df.to_dict(orient="records")

    # ✅ Build tree
    tree = decision_tree(dataset, attributes, tar_attr)
    tree_lines = visualize_tree(tree)

    # ✅ Figure setup — prevent compression
    fig_height = max(6, len(tree_lines) * 0.25)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    ax.axis("off")
    ax.text(
        0, 1, "\n".join(tree_lines),
        fontsize=10,
        va="top",
        family="monospace"
    )
    plt.tight_layout()
    return fig
