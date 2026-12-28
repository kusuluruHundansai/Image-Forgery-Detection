import pandas as pd
import os
import re

project_path = os.path.join(
    os.path.expanduser("~"),
    "Documents",
    "ImageForgeryDetection"
)

df = pd.read_csv(os.path.join(project_path, "dataset.csv"))

authentic = df[df["label"] == 0]
forged = df[df["label"] == 1]

def normalize_authentic(filename):
    stem = os.path.splitext(filename)[0]
    return re.sub(r"_scale$", "", stem, flags=re.IGNORECASE)

def normalize_forged(filename):
    stem = os.path.splitext(filename)[0]
    return re.sub(r"tamp\d+$", "", stem, flags=re.IGNORECASE)

authentic_lookup = {}

for filename in authentic["filename"]:
    key = normalize_authentic(filename).lower()
    authentic_lookup.setdefault(key, []).append(filename)

groups = {}

for filename in forged["filename"]:
    key = normalize_forged(filename)
    groups.setdefault(key, []).append(filename)

audit = []

for group_base, variants in groups.items():

    key = group_base.lower()

    exact_matches = authentic_lookup.get(key, [])

    audit.append({
        "group_base": group_base,
        "forged_variants": len(variants),
        "exact_authentic_matches": ";".join(exact_matches),
        "match_status": (
            "EXACT"
            if len(exact_matches) == 1
            else "AMBIGUOUS"
            if len(exact_matches) > 1
            else "NO_MATCH"
        )
    })

audit_df = pd.DataFrame(audit)

output_path = os.path.join(project_path, "safe_match_audit.csv")

audit_df.to_csv(output_path, index=False)

print("\n========== SAFE MATCH AUDIT ==========")
print("Forged groups:", len(audit_df))
print("Exact matches:", (audit_df["match_status"] == "EXACT").sum())
print("Ambiguous matches:", (audit_df["match_status"] == "AMBIGUOUS").sum())
print("No matches:", (audit_df["match_status"] == "NO_MATCH").sum())

print("\n========== AMBIGUOUS GROUPS ==========")

print(
    audit_df[audit_df["match_status"] == "AMBIGUOUS"]
    [["group_base", "exact_authentic_matches"]]
    .to_string(index=False)
)

print("\n========== GROUPS WITHOUT MATCHES ==========")

print(
    audit_df[audit_df["match_status"] == "NO_MATCH"]
    [["group_base"]]
    .to_string(index=False)
)

print("\nAudit saved:", output_path)