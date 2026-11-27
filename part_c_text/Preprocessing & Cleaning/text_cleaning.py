import unicodedata
import re
import pandas as pd
from collections import Counter

df = pd.read_csv(r"H:\AI\All_Data\Raw_Data.csv")

def normalize_unicode_nfkc(text):
    
    if not isinstance(text, str):
        return text

    return unicodedata.normalize("NFKC", text)

def is_nfkc_normalized(text):
    return text == normalize_unicode_nfkc(text)

result = df["text"].apply(is_nfkc_normalized)

# print("Normalized rows:", result.sum()) #43678
# print("Not normalized rows:", (~result).sum()) #1822
# print("Total rows:", len(df)) #45500

# Get rows that are not NFKC normalized

not_normalized = df.loc[~result, ["text", "label"]]

print("Unnormalized rows:", len(not_normalized))

# print(
#     not_normalized.head(20).to_string(index=False)
# )


special_chars = Counter()

for value in not_normalized["text"]:

    if isinstance(value, str):

        for char in value:

            if char != unicodedata.normalize("NFKC", char):
                special_chars[char] += 1

print("Characters requiring normalization:")

for char, count in special_chars.most_common(20):

    print(
        repr(char),
        hex(ord(char)),
        unicodedata.name(char, "Unknown"),
        count
    )