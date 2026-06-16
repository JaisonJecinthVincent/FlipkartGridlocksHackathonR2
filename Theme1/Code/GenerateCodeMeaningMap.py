import pandas as pd
import ast
from collections import defaultdict

# ==========================
# CONFIGURATION
# ==========================

INPUT_FILE = "E:\Flipkart Gridlocks Hacakthon 2.0 R2\Theme1\jan to may police violation_anonymized791b166.csv"

DESCRIPTION_COL = "violation_type"
OFFENCE_CODE_COL = "offence_code"

# ==========================
# BUILD CODE -> MEANINGS MAP
# ==========================

df = pd.read_csv(INPUT_FILE)

code_to_meanings = defaultdict(set)

for idx, row in df.iterrows():
    try:
        descriptions = row[DESCRIPTION_COL]
        codes = row[OFFENCE_CODE_COL]

        # Convert string representations of lists to actual lists
        if isinstance(descriptions, str):
            descriptions = ast.literal_eval(descriptions)

        if isinstance(codes, str):
            codes = ast.literal_eval(codes)

        # Skip malformed rows
        if len(descriptions) != len(codes):
            print(
                f"Warning: Row {idx} has mismatched lengths "
                f"({len(descriptions)} descriptions vs {len(codes)} codes)"
            )
            continue

        for desc, code in zip(descriptions, codes):
            code_to_meanings[int(code)].add(desc.strip())

    except Exception as e:
        print(f"Error processing row {idx}: {e}")

# ==========================
# DISPLAY RESULTS
# ==========================

print("\nOFFENCE CODE MAPPINGS")
print("=" * 60)

for code in sorted(code_to_meanings):
    meanings = sorted(code_to_meanings[code])

    print(f"\nCode: {code}")
    for meaning in meanings:
        print(f"  - {meaning}")

# ==========================
# FIND MULTI-MEANING CODES
# ==========================

multi_meaning_codes = {
    code: sorted(list(meanings))
    for code, meanings in code_to_meanings.items()
    if len(meanings) > 1
}

print("\n\nCODES WITH MULTIPLE MEANINGS")
print("=" * 60)

if not multi_meaning_codes:
    print("No offence codes have multiple meanings.")
else:
    for code, meanings in sorted(multi_meaning_codes.items()):
        print(f"\nCode: {code}")
        for meaning in meanings:
            print(f"  - {meaning}")

# ==========================
# SAVE ALL MAPPINGS
# ==========================

mapping_rows = []

for code, meanings in code_to_meanings.items():
    for meaning in meanings:
        mapping_rows.append({
            "offence_code": code,
            "meaning": meaning
        })

mapping_df = pd.DataFrame(mapping_rows)
mapping_df.sort_values(
    by=["offence_code", "meaning"],
    inplace=True
)

mapping_df.to_csv(
    "offence_code_meanings.csv",
    index=False
)

# ==========================
# SAVE MULTI-MEANING CODES
# ==========================

multi_rows = []

for code, meanings in multi_meaning_codes.items():
    for meaning in meanings:
        multi_rows.append({
            "offence_code": code,
            "meaning": meaning
        })

multi_df = pd.DataFrame(multi_rows)

if not multi_df.empty:
    multi_df.sort_values(
        by=["offence_code", "meaning"],
        inplace=True
    )

multi_df.to_csv(
    "multiple_meaning_codes.csv",
    index=False
)

print("\n\nFiles created:")
print("1. offence_code_meanings.csv")
print("2. multiple_meaning_codes.csv")