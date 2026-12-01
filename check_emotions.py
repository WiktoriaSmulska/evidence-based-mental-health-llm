import pandas as pd
import os

test_path = os.path.join("data", "processed", "empathetic_dialogues_test.csv")
emp_test = pd.read_csv(test_path)
emp_test["utterance"] = emp_test["utterance"].str.replace("_comma_", ",", regex=False)

print("Kolumny:", emp_test.columns.tolist())
print(f"\nTotal rows: {len(emp_test)}")
print(f"\nAll emotions ({emp_test['context'].nunique()}):")
print(emp_test["context"].value_counts().to_string())

# Check how many speaker_idx==0 with len > 30
speaker0 = emp_test[(emp_test["speaker_idx"] == 0) & (emp_test["utterance"].str.len() > 30)]
print(f"\nSpeaker utterances > 30 chars: {len(speaker0)}")
print("\nEmocje w speaker0:")
print(speaker0["context"].value_counts().head(20).to_string())
