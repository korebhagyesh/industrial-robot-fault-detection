import pandas as pd

# Load the robot sensor dataset
df = pd.read_excel("data/raw/dataset_02052023.xlsx")

# Display the first five rows
print(df.head())

# Display the dataset dimensions
print("Dataset shape:", df.shape)

# Display column names
print("Columns:", df.columns.tolist())
# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Display dataset information
print("\nDATASET INFORMATION")
df.info()

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicate rows
print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

# Count protective stop events
print("\nPROTECTIVE STOP DISTRIBUTION")
print(df["Robot_ProtectiveStop"].value_counts(dropna=False))

# Count grip loss events
print("\nGRIP LOSS DISTRIBUTION")
print(df["grip_lost"].value_counts(dropna=False))
# Count rows containing missing measurements
print("\nTOTAL ROWS WITH MISSING VALUES")
print(df.isnull().any(axis=1).sum())

# Investigate missing protective stop measurements
missing_stop = df[df["Robot_ProtectiveStop"].isnull()]

print("\nGRIP LOSS STATUS DURING MISSING MEASUREMENTS")
print(missing_stop["grip_lost"].value_counts(dropna=False))

# Compare protective stops and grip loss
print("\nFAULT RELATIONSHIP")

print(pd.crosstab(
    df["Robot_ProtectiveStop"].fillna(-1),
    df["grip_lost"]
))