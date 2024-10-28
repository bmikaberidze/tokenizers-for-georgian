import pandas as pd
import nlpka.tools.common as common

common.info(__file__, __name__, __package__)

import nlpka.evaluations.storage as eval_stor
stor_path = common.get_module_location(eval_stor)

# File paths
# file_name_1 = '20240614212007_ner_spu_64k'
# file_name_2 = '20240614212347_ner_spu_8k'

# file_name_1 = '20240614212743_ner_wp_64k'
# file_name_2 = '20240614213114_ner_wp_8k'

file_name_1 = '20240614213458_ner_bpe_64k'
file_name_2 = '20240614213835_ner_bpe_8k'

# Read the CSV files
df1 = pd.read_csv(f'{stor_path}/predictions/{file_name_1}.csv', low_memory=False)
df2 = pd.read_csv(f'{stor_path}/predictions/{file_name_2}.csv', low_memory=False)

# Ensure the files can be directly compared
if len(df1) != len(df2):
    raise ValueError("The files have different numbers of predictions and cannot be directly compared.")

# Store the differing predictions
differing_predictions = []

# Compare predictions and format the data
difference_index = 1
for idx in range(0, len(df1) - 4 + 1, 4):  # Adjust the range to account for four-row samples
    # Check if the predictions differ in the first three rows
    # if not df1.iloc[idx:idx+3].equals(df2.iloc[idx:idx+3]):
    if df1.iloc[idx].equals(df1.iloc[idx+1]) != df2.iloc[idx].equals(df2.iloc[idx+1]):
        # Add the first file's three rows of data
        for j in range(3):
            row1 = pd.Series([difference_index] + list(df1.iloc[idx+j]), index=['Index'] + list(df1.columns))
            differing_predictions.append(row1)
        
        # Add the second file's three rows of data
        for j in range(3):
            row2 = pd.Series([difference_index] + list(df2.iloc[idx+j]), index=['Index'] + list(df2.columns))
            differing_predictions.append(row2)
        
        # Append two empty Pandas Series for visual separation (one for each file's section)
        empty_row = pd.Series([''] * (len(df1.columns) + 1), index=['Index'] + list(df1.columns))
        differing_predictions.append(empty_row)
        differing_predictions.append(empty_row)
        
        # Increment the difference index after each complete set of differences
        difference_index += 1

# Convert the list of differing predictions to a DataFrame
diff_df = pd.DataFrame(differing_predictions)

# Define the output file path for the differing predictions
diff_file_name = f'{file_name_1}_{file_name_2}_differences.csv'
diff_file_path = f'{stor_path}/predictions/diff/{diff_file_name}'

# Save the DataFrame to a CSV file
diff_df.to_csv(diff_file_path, index=False)

print(f"Differing predictions have been saved to {diff_file_path}")
