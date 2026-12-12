#Dataset: Pillbox - Archived Data

import pandas as panda
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plot
from sklearn.base import clone


#load the original CSV, preserving all data
df_pb_original = panda.read_csv("pillbox.csv",dtype=str, low_memory=False)


################################################
#CLEANING PROCESS:
################################################

#Create list of columns to keep during cleaning
retained_columns = [
    "splsize",
    "splshape_text",
    "splcolor_text",
    "splimprint",
    "spl_ingredients",
    "author",
    "rxstring"
]

#create CSV copy of dataset with preserved coloumns
df_pb_cleaned = df_pb_original[retained_columns].copy()

#Remove empty string/invalid entries by replacing empty string with invalid standard
df_pb_cleaned = df_pb_cleaned.replace(r"^\s*$", panda.NA, regex=True)

print("\n")
print("\nBlanks per Column")
print(df_pb_cleaned.isna().sum())
#Expected Output:
# splsize                1
# splshape_text          1
# splcolor_text          5
# splimprint          2053
# spl_ingredients     1184
# author                12
# rxstring           26915
# dtype: int64


#print data shape prior to removal
print("\n")
print(df_pb_cleaned.shape)  #(83925, 7)
print(df_pb_cleaned.head()) #first 5 observations, [5 rows x 7 columns]

#remove invalid entries for everything except columns "author" and "rxstring"
df_pb_cleaned = df_pb_cleaned.dropna(subset=["splsize", "splshape_text", "splcolor_text", "spl_ingredients", "splimprint"]).reset_index(drop=True)

#print shape after removal
print("\n")
print(df_pb_cleaned.shape)  #(80703, 7)

df_pb_cleaned["spl_ingredients"] = (
    df_pb_cleaned["spl_ingredients"]
    .str.split(";")
    .str[0]
    .str.strip()
    .str.upper()
)


#remove entries that contain ingredients that appear less than 100 times

#remove possible invalid or blank entries for spl_ingredient that may have been created after cleaning
df_pb_cleaned = df_pb_cleaned[
    df_pb_cleaned["spl_ingredients"].notna()
    & (df_pb_cleaned["spl_ingredients"] != "")
].reset_index(drop = True)


unique_ingredient_counts = df_pb_cleaned["spl_ingredients"].value_counts()

ingredient_subset = unique_ingredient_counts[unique_ingredient_counts >=100].index

df_pb_cleaned = df_pb_cleaned[
    df_pb_cleaned["spl_ingredients"].isin(ingredient_subset)
].reset_index(drop=True)

print("\nRows remaining after >= 100 filter:", len(df_pb_cleaned))
print(
    "Unique active ingredients remaining:",
    df_pb_cleaned["spl_ingredients"].nunique(),
)
#Expected Output:
# rows remaining after >= 100 filter: 63212
# unique active ingredients remaining: 203

print("\nTop 10 Most Common Ingredients:")
print(df_pb_cleaned["spl_ingredients"].value_counts().head(10))
#Expected Output:
# Top 10 Most Common Ingredients:
# spl_ingredients
# ACETAMINOPHEN[ACETAMINOPHEN]                      956
# AMLODIPINE BESYLATE[AMLODIPINE]                   369
# DIPHENHYDRAMINE HYDROCHLORIDE[DIPHENHYDRAMINE]    264
# HYDROCODONE BITARTRATE[HYDROCODONE]               261
# IBUPROFEN[IBUPROFEN]                              246
# OXYCODONE HYDROCHLORIDE[OXYCODONE]                234
# LEVOTHYROXINE SODIUM[LEVOTHYROXINE]               221
# METHYLPHENIDATE HYDROCHLORIDE[METHYLPHENIDATE]    216
# ASPIRIN[ASPIRIN]                                  205
# LAMOTRIGINE[LAMOTRIGINE]                          185
# Name: count, dtype: int64



################################################
#FORMATTING DATASET FEATURES:
################################################

#function to clean semicolon-separated text (since some pills have front/back imprints and multi-colors broken into semicolons)
def clean_semicolon_text(input):
  if panda.isna(input):
    return ""
  parts = [part.strip().upper() for part in str(input).split(";") if part.strip()]
  return " ".join(sorted(parts))

#create new columns to record cleaned imprint, color, and shape values
df_pb_cleaned["imprint_clean"] = df_pb_cleaned["splimprint"].apply(clean_semicolon_text)

df_pb_cleaned["color_clean"] = df_pb_cleaned["splcolor_text"].apply(clean_semicolon_text)

df_pb_cleaned["shape_clean"] = (df_pb_cleaned["splshape_text"].str.strip().str.upper())

#convert size from text to decimal numbers
df_pb_cleaned["size_clean"] = panda.to_numeric(df_pb_cleaned["splsize"], errors="coerce")

#remove pills with a size greater than 25
df_pb_cleaned = df_pb_cleaned[df_pb_cleaned["size_clean"] <= 25].reset_index(drop=True)

df_pb_cleaned = df_pb_cleaned.dropna(subset=["size_clean"]).reset_index(drop=True)


#print cleaned features
print("\nPreview of Standardized Features:")
print(
    df_pb_cleaned[[
        "imprint_clean",
        "color_clean",
        "shape_clean",
        "size_clean",
        "spl_ingredients",
    ]].head(10)
)
print(f"\nFinal cleaned dataset shape: {df_pb_cleaned.shape}")

#save cleaned dataset as separate csv
df_pb_cleaned.to_csv("pillbox_cleaned.csv", index=False)





################################################
#REMOVING DUPLICATE GENERICS FROM DATASET:
################################################

#pillbox lists same-looking pill multiple times due to various store brands repackaging the same pill
#this can artificially inflate the performance of a "true" prediction, since it would essentially act as a look-up table
#as such, I wanted to create a third csv/dataframe with duplicates removed 
#two pills are "duplicates" if their imprint, color, shape, size AND ingredient are all the same.
feature_columns = ["imprint_clean", "color_clean", "shape_clean", "size_clean"]

print("\nRows WITH duplicates:", len(df_pb_cleaned))

#drop_duplicates keeps the first copy of each pill and deletes the extra copies
df_pb_cleaned_unique = df_pb_cleaned.drop_duplicates(subset = feature_columns + ["spl_ingredients"]).reset_index(drop = True)

print("Rows after removing duplicates:", len(df_pb_cleaned_unique))

#removing duplicates shrinks the ingredient counts, so apply the "at least 100" filter again

unique_counts = df_pb_cleaned_unique["spl_ingredients"].value_counts()
unique_subset = unique_counts[unique_counts >= 100].index

df_pb_cleaned_unique = df_pb_cleaned_unique[
    df_pb_cleaned_unique["spl_ingredients"].isin(unique_subset)
].reset_index(drop = True)

print("Rows remaining after >= 100 filter:", len(df_pb_cleaned_unique))
print("Unique active ingredients remaining:", df_pb_cleaned_unique["spl_ingredients"].nunique())
#expected output:
# Rows WITH duplicates: 63087
# Rows after removing duplicates: 15573
# Rows remaining after >= 100 filter: 6903
# Unique active ingredients remaining: 38


#save the third csv containing only unique pills (the first csv is the original and uncleaned, the second (pillbox_cleaned.csv) is cleaned but still with duplicates)
df_pb_cleaned_unique.to_csv("pillbox_cleaned_no_duplicates.csv", index = False)


################################################
#DESCRIPTIVE STATISTICS: PILL APPEARANCE
################################################

#count the number of different shapes
unique_shapes = df_pb_cleaned_unique["shape_clean"].nunique()

#count the number of different colors
unique_colors = df_pb_cleaned_unique["color_clean"].nunique()

#find the smallest and largest pill sizes
minimum_size = df_pb_cleaned_unique["size_clean"].min()
maximum_size = df_pb_cleaned_unique["size_clean"].max()

print("\n\nPILL APPEARANCE STATISTICS")

print("\nDifferent pill shapes:", unique_shapes)
print("Different pill colors:", unique_colors)

print("\nPill Size Range:")
print("Smallest pill:", minimum_size)
print("Largest pill:", maximum_size)

#show how frequently each shape appears
print("\nMost Common Pill Shapes:")
print(df_pb_cleaned_unique["shape_clean"].value_counts().head(15))

#show how frequently each color appears
print("\nMost Common Pill Colors:")
print(df_pb_cleaned_unique["color_clean"].value_counts().head(15))


################################################################################################


print("\nTop 10 Most Common ActiveIngredients in Unique Dataset:")
print(df_pb_cleaned_unique["spl_ingredients"].value_counts().head(10))

################################################
# TRAIN/TEST SPLIT
################################################
threshold = 100
#keep 100 random pills of every ingredient (equal amounts), then split normally
balanced = df_pb_cleaned_unique.groupby("spl_ingredients", group_keys = False).sample(n = threshold, random_state = 21)
balanced.to_csv("final_balanced_pillbox.csv", index = False)

#X = the features the model looks at (color, size, shape, imprint)
#y = the answer it tries to predict (ingredient)
X = balanced[feature_columns]
y = balanced["spl_ingredients"]

#test_size = the share of pills used for TESTING (0.40 = 40% test, 60% training)
#stratify = y makes sure every ingredient shows up in both the training and test set.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.40, stratify = y, random_state = 21)

#training set = 60%
#testing set = 40%
#every model uses the same split

print("\nTraining pills:", len(X_train))                                      #2280
print("Test pills:", len(X_test))                                             #1520
print("Different active ingredients to pick from:", y_train.nunique())        #38
print("Training pills per ingredient:", y_train.value_counts().min())         #60
print("Test pills per ingredient:", y_test.value_counts().min())              #40
print("Random guessing would get about", f"{1 / y.nunique():.1%}", "top-1")   #2.6%

################################################
# FORMATTING FOR MODELS
################################################
#turn the pill features into numbers:

#as models can only be trained on numbers, TF-IDF was used to turn text into unique 2-3 letter pieces. This way imprints L544 and L541:
#color and shape utilizes one-hot (one 0/1 column for each color and each shape)
#size is scaled so it is on a similar range as the 0/1 columns

#preprocessor with ALL four features
preprocessor_all = ColumnTransformer(
    transformers = [
        ("imprint", TfidfVectorizer(analyzer = "char_wb", ngram_range = (2, 3)), "imprint_clean"),
        ("cat", OneHotEncoder(handle_unknown = "ignore"), ["color_clean", "shape_clean"]),
        ("num", StandardScaler(), ["size_clean"]),
    ]
)

#preprocessor with ONLY imprint
preprocessor_imprint = ColumnTransformer(
    transformers = [
        ("imprint", TfidfVectorizer(analyzer = "char_wb", ngram_range = (2, 3)), "imprint_clean"),
    ]
)



################################################
#HELPER FUNCTION TO TRAIN AND SCORE A MODEL:
################################################

#this does the same steps for every model so I don't repeat the code 4 times
#I opted to place it here rather than at the top of the program for readability purposes
def train_and_score(name, pipeline):
  pipeline.fit(X_train, y_train)

  #predict_proba gives a probability for EVERY ingredient for each test pill
  probs = pipeline.predict_proba(X_test)

  top1 = accuracy_score(y_test, pipeline.predict(X_test))
  top5 = top_k_accuracy_score(y_test, probs, k = 5, labels = pipeline.classes_)

  print(f"\n{name}")
  print(f"  Top-1 Accuracy: {top1:.2%}")
  print(f"  Top-5 Accuracy: {top5:.2%}")
  return top1, top5



################################################
# MODEL 1: LOGISTIC REGRESSION (shape, color, size, imprint):
################################################

logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor_all),
    ("model", LogisticRegression(max_iter = 1000)),
])

logistic_top1, logistic_top5 = train_and_score("Logistic Regression (all 4 features)", logistic_pipeline)



################################################
# MODEL 2: K-NEAREST NEIGHBORS (shape, color, size, imprint):
################################################

#Looks at the 15 most similar training pills and lets them vote (closer pills count more)
knn_pipeline = Pipeline([
    ("preprocessor", preprocessor_all),
    ("model", KNeighborsClassifier(n_neighbors = 15, weights = "distance", metric = "cosine")),
])

knn_top1, knn_top5 = train_and_score("K-Nearest Neighbors (all 4 features)", knn_pipeline)



################################################
# MODEL 3: RANDOM FOREST 
################################################

#random forest with only imprint
forest_imprint_pipeline = Pipeline([
    ("preprocessor", preprocessor_imprint),
    ("model", RandomForestClassifier(n_estimators = 100, random_state = 21)),
])

forest_imprint_top1, forest_imprint_top5 = train_and_score("Random Forest (imprint only)", forest_imprint_pipeline)

#random forest with all 4 features
forest_all_pipeline = Pipeline([
    ("preprocessor", preprocessor_all),
    ("model", RandomForestClassifier(n_estimators = 100, random_state = 21)),
])

forest_all_top1, forest_all_top5 = train_and_score("Random Forest (all 4 features)", forest_all_pipeline)


################################################
#COMPARE MODELS:
################################################

results = panda.DataFrame({
    "Model": [
        "Logistic Regression (all)",
        "K-Nearest Neighbors (all)",
        "Random Forest (imprint only)",
        "Random Forest (all)",
    ],
    "Top-1": [logistic_top1, knn_top1, forest_imprint_top1, forest_all_top1],
    "Top-5": [logistic_top5, knn_top5, forest_imprint_top5, forest_all_top5],
})



################################################
#MODEL COMPARISON ON THE DATASET WITHOUT DUPLICATES (saved to csv):
################################################

#every model in this file was trained and tested on df_pb_cleaned_unique (the dataset WITHOUT duplicates),
#so this just prints the comparison again with the dataset size, and saves it so it can go in the presentation.
print("\n\nModel Comparison Table: Cleaned Dataset: ")
print("Different-looking pills used:", len(balanced))
print("Ingredients (possible answers):", balanced["spl_ingredients"].nunique())
print("Training pills:", len(X_train), " Test pills:", len(X_test))
print()
print(results.round(3).to_string(index = False))

results.round(3).to_csv("model_comparison_no_duplicates.csv", index = False)
# Model Comparison Table: Cleaned Dataset: 
# Different-looking pills used: 3800
# Ingredients (possible answers): 38
# Training pills: 2280  Test pills: 1520

#                        Model  Top-1  Top-5
#    Logistic Regression (all)  0.461  0.758
#    K-Nearest Neighbors (all)  0.354  0.691
# Random Forest (imprint only)  0.518  0.759
#          Random Forest (all)  0.566  0.807


################################################
#FINDING CONFUSION
################################################

test_predictions = forest_all_pipeline.predict(X_test)

#I used this to create a a dataframe containing the actual and predicted ingredients, and compare the two
test_results = panda.DataFrame({
    "actual": y_test.reset_index(drop=True),
    "predicted": test_predictions
})

test_results["correct"] = (
    test_results["actual"] == test_results["predicted"]
)


test_results["actual_name"] = (
    test_results["actual"].str.split("[").str[0].str.strip().str.title()
)

test_results["predicted_name"] = (
    test_results["predicted"].str.split("[").str[0].str.strip().str.title()
)

real_mistakes = test_results[
    test_results["actual_name"] != test_results["predicted_name"]
]



print("\n\nRandom Forest (All Features, Duplicate Pills Removed:")
print("  Test pills:", len(test_results))               #1520
print("  Correct:", int(test_results["correct"].sum())) #860
print("  Wrong:", len(real_mistakes))                   #660


#takign account direction
direction_counts = (
    real_mistakes
    .groupby(["actual_name", "predicted_name"])
    .size()
    .sort_values(ascending=False)
    .head(12)
)

print("\nMost common mistakes (real ingredient compared against model prediction):\n")

for (actual_name, predicted_name), count in direction_counts.items():
    print(f"  {actual_name} -> {predicted_name}: {count} times")


#find which ingredients the model confuses most often
wrong_guess_counts = (
    real_mistakes["predicted_name"]
    .value_counts()
    .head(5)
)

print("\nACTIVE Ingredients the model wrongly guesses most often:\n")

for name, count in wrong_guess_counts.items():
    print(f"  {name}: guessed wrongly {count} times")


################################################
#GRAPH: MOST ENCOUNTERED INACCURATE PREDICTIONS 
################################################

labels = [
    f"{actual} -> {predicted}"
    for actual, predicted in direction_counts.index
]

plot.figure(figsize=(10, 7))

plot.barh(
    labels[::-1],
    direction_counts.values[::-1]
)

plot.title("Most Common Random Forest Mistakes")
plot.xlabel("Number of test pills")
plot.ylabel("Real ingredient -> Model's guess")

plot.tight_layout()
plot.savefig("figure1_common_mistakes.png", dpi=150)
plot.close()

#read each of the pills below as the
#real pills of the first ingredient that the model incorrectly guessed
#were the second ingredient.




################################################
# GRAPH: MODEL ACCURACY COMPARISON (UNIQUE)
################################################

models = results["Model"]
top1 = results["Top-1"]
top5 = results["Top-5"]

x = np.arange(len(models))
width = 0.35

plot.figure(figsize=(10, 6))

plot.bar(x - width/2, top1, width, label="Top-1", color="#1f77b4")
plot.bar(x + width/2, top5, width, label="Top-5", color="#ff7f0e")

plot.title("Model Performance (60/40 split)")
plot.xlabel("Model")
plot.ylabel("Accuracy")

plot.xticks(x, models, rotation=0, ha="right")
plot.ylim(0, 1.0)

plot.legend()
plot.tight_layout()

plot.savefig("figure2_model_accuracy_unique.png", dpi=150)
plot.show()
plot.close()


################################################
# VISUALIZATIONS OF THE FINAL DATASET
################################################

#these all use the balanced dataset (the dataset WITHOUT duplicates that the models were built from)
from sklearn.base import clone

#some colors repeat (suchas BLUE BLUE), this turns them into one (BLUE) so the graphs are cleaner
def simple_color(text):
  return " ".join(sorted(set(text.split())))

colors_for_graph = balanced["color_clean"].apply(simple_color)



################################################
#GRAPH: MOST COMMON PILL COLORS
################################################

color_counts = colors_for_graph.value_counts().head(10)

print("\n\nMost common pill colors:")
print(color_counts)

plot.figure(figsize = (10, 6))
plot.bar(color_counts.index, color_counts.values)

#write the number of pills on top of each bar
for position, count in enumerate(color_counts.values):
    plot.text(position, count + 20, str(count), ha = "center")

plot.title("10 Most Common Pill Colors")
plot.xlabel("Pill color")
plot.ylabel("Number of pills")
plot.xticks(rotation = 45, ha = "right")
plot.tight_layout()
plot.savefig("figure3_graph_a_colors.png", dpi = 150)
plot.show()



################################################
#GRAPH: MOST COMMON PILL SHAPES
################################################

shape_counts = balanced["shape_clean"].value_counts()

print("\n\nPill shapes:")
print(shape_counts)

plot.figure(figsize = (10, 7))
plot.barh(shape_counts.index[::-1], shape_counts.values[::-1])

#write the number of pills at the end of each bar
for position, count in enumerate(shape_counts.values[::-1]):
    plot.text(count + 15, position, str(count), va = "center")

plot.title("Pill Shapes in the Final Dataset")
plot.xlabel("Number of pills")
plot.ylabel("Pill shape")
plot.tight_layout()
plot.savefig("figure4_graph_b_shapes.png", dpi = 150)
plot.show()


################################################
#DATASET SIZE VS NUMBER OF FEATURES
################################################

#the number of pills at each stage of the cleaning
#(the raw and blank-removed numbers were printed earlier in the program, the rest are counted directly)
stage_names = ["Original\nfile", "Blanks\nremoved", "Rare ingredients\nremoved (>=100)", "Size <= 25 mm\n", "Duplicates and\nrare removed", "Training\nset", "Test\nset"]
stage_counts = [len(df_pb_original), 80703, 63212, len(df_pb_cleaned), len(df_pb_cleaned_unique), len(X_train), len(X_test)]

#count the final features the models actually receive.
#clone makes a fresh copy of the preprocessor so the one used by the models is not changed
feature_check = clone(preprocessor_all)
training_matrix = feature_check.fit_transform(X_train)
feature_names = feature_check.get_feature_names_out()

imprint_features = sum(1 for name in feature_names if name.startswith("imprint__"))
color_features = sum(1 for name in feature_names if name.startswith("cat__color_clean"))
shape_features = sum(1 for name in feature_names if name.startswith("cat__shape_clean"))
size_features = sum(1 for name in feature_names if name.startswith("num__size_clean"))
total_features = training_matrix.shape[1]

print("\n\nNUMBER OF PILLS VS NUMBER OF FEATURES")
print("\nNumber of pills at each stage:")
for stage, count in zip(stage_names, stage_counts):
    print(f"  {stage.replace(chr(10), ' ')}: {count}")

print("\nFinal features the models utilizes for training:")
print("  Imprint pieces (2-3 letter groups):", imprint_features)
print("  Color categories:", color_features)
print("  Shape categories:", shape_features)
print("  Size:", size_features)
print("  TOTAL features:", total_features)

print("\nTraining pills:", len(X_train))
print("Total features:", total_features)
print(f"  That is {total_features / len(X_train):.1f} features for every training pill")
print("Active ingredients to predict:", y.nunique())

#GRAPH D: pills at each stage (left) and final features (right)
plot.figure(figsize = (15, 6))

plot.subplot(1, 2, 1)
plot.bar(stage_names, stage_counts)
for position, count in enumerate(stage_counts):
    plot.text(position, count + 1000, f"{count:,}", ha = "center", fontsize = 8)
plot.title("Number of Pills at Each Stage")
plot.xlabel("Stage")
plot.ylabel("Number of pills")
plot.xticks(fontsize = 8)

plot.subplot(1, 2, 2)
feature_labels = ["Imprint\npieces", "Color\ncategories", "Shape\ncategories", "Size"]
feature_values = [imprint_features, color_features, shape_features, size_features]
plot.bar(feature_labels, feature_values, color = "#ff7f0e")
for position, count in enumerate(feature_values):
    plot.text(position, count + 20, f"{count:,}", ha = "center")
plot.title(f"Final Features ({total_features:,} total) vs {len(X_train):,} Training Pills")
plot.xlabel("Type of feature")
plot.ylabel("Number of features")

plot.tight_layout()
plot.savefig("graph_d_pills_vs_features.png", dpi = 150)
plot.close()