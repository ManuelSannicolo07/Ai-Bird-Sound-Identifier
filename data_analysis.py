import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import config

# loading data
df =pd.read_csv(config.PATH_TRAIN_CSV)




# =========================================================================================
# Inizial Analysis
# =========================================================================================
print(df.head(5))
print(df.loc[[0,1]])
"""
    primary_label represents thje main species label associated with a recording
    secondary_labels contains additional special labels
"""
print("\n"*3, "="* 100, "\n"*3)




df.info()
"""
    Total records: 28,564
    Total columns: 13
    Memory usage: approximately 2.8 MB
    Missing latitude values: 809
    Missing longitude values: 809
"""

print("\n"*3, "="* 100, "\n"*3)

# =========================================================================================
# Class Distribution Analysis
# =========================================================================================


print("Number of unique species: ", len(pd.unique(df["primary_label"])))

species_counts = df["primary_label"].value_counts()

print("most common species: ", species_counts.head(5))
print("less common species: ", species_counts.tail(5))


top_20 = species_counts.head(20)
plt.figure(figsize=(12, 8))
plt.barh(top_20.index, top_20.values)
plt.title("Top 20 Most Represented Bird Species")
plt.xlabel("Number of recordings")
plt.ylabel("Bird species")

plt.tight_layout()
# plt.show()


bottom_20 = species_counts.tail(20)
plt.figure(figsize=(12, 8))
plt.barh(bottom_20.index, bottom_20.values)
plt.title("Bottom 20 Most Represented Bird Species")
plt.xlabel("Number of recordings")
plt.ylabel("Bird species")

plt.tight_layout()
# plt.show()

"""
    Number of unique species: 206
    Most represented species: grekis
    Least represented species: 81930
"""
print("\n"*3, "="* 100, "\n"*3)


max_species_count = species_counts.values[0]
min_species_count = species_counts.values[-1]
imbalance_ratio = max_species_count / min_species_count 

print(max_species_count, min_species_count, imbalance_ratio)

""" 
    Maximum number of recordings: 990
    Minimum number of recordings:2
    Imbalance Ratio: 495.0
"""

species_percentage = (species_counts / species_counts.sum()) * 100
print(species_percentage.head(5))
print("\n"*3, "="* 100, "\n"*3)



# =========================================================================================
# Taxonomy Analysis
# =========================================================================================
taxonomy_df =pd.read_csv(config.PATH_TAXONOMY_CSV)

print(taxonomy_df.head(10), "\n")

print(taxonomy_df.info(), "\n")

print(taxonomy_df.columns, "\n")

""" 
    number of null records: 0
    number of total classes: 206
"""

# analyise biological classes
biological_classes = taxonomy_df["class_name"].value_counts()
print(biological_classes)
plt.figure(figsize=(12, 8))
plt.barh(biological_classes.index, biological_classes.values)
plt.title("Biological classes")
plt.xlabel("Number of recordings")
plt.ylabel("Class")

plt.tight_layout()
# plt.show()

#relation between primary_label and inat_taxon_id
comparison = taxonomy_df["primary_label"] == taxonomy_df["inat_taxon_id"].astype(str) # inat_taxon_id are int values
print(comparison.all())
print("Matching IDs:", comparison.sum())
print("Different IDs:", (~comparison).sum())
print(taxonomy_df[~comparison])
""" 
    Matched: 60
    Mismatched: 146
"""
print("\n"*3, "="* 100, "\n"*3)


# =========================================================================================
# Merging
# =========================================================================================

merged_df = pd.merge(
    df,
    taxonomy_df,
    on="primary_label",
    how="left",
    suffixes=("_train", "_taxonomy")
)

print(merged_df.head())
print(merged_df.shape)
print(merged_df["class_name"].isnull().sum())

""" 
    number of null records: 0
    number of total classes: 206
"""

# counting records per biological class

audio_classes = merged_df["class_name"].value_counts()
print(audio_classes)

"""
    Aves: 27,648
    Amphibia: 583
    Mammalia: 178
    Insecta: 155
    
    => Approximately 96.8% of the recordings belong to the Aves class
"""




