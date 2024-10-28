import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import pandas as pd
import nlpka.evaluations.storage as eval_stor
stor_path = common.get_module_location(eval_stor)

# File paths
# file_name_1 = '20240614191323_toxd_spu_64k'
# file_name_2 = '20240614191554_toxd_spu_8k'

# file_name_1 = '20240614191823_toxd_wp_64k'
# file_name_2 = '20240614192045_toxd_wp_8k'

file_name_1 = '20240614192316_toxd_bpe_64k'
file_name_2 = '20240614192542_toxd_bpe_8k'

# Read the CSV files
df1 = pd.read_csv(f'{stor_path}/predictions/{file_name_1}.csv')
df2 = pd.read_csv(f'{stor_path}/predictions/{file_name_2}.csv')

# Check the length of both dataframes to ensure they can be compared row-wise
if len(df1) != len(df2):
    raise ValueError("The files have different numbers of predictions and cannot be directly compared.")

# List to store the rows where predictions differ
differing_predictions = []

# Compare predictions
difference_index = 1
for idx, (row1, row2) in enumerate(zip(df1.iterrows(), df2.iterrows())):
    if row1[1]['Predicted'] != row2[1]['Predicted']:
        # Modify rows to include the difference index
        row1_modified = pd.Series([difference_index] + list(row1[1]), index=['Index'] + list(row1[1].index))
        row2_modified = pd.Series([difference_index] + list(row2[1]), index=['Index'] + list(row2[1].index))
        # Add the modified rows with Difference Index prepended
        differing_predictions.append(row1_modified)
        differing_predictions.append(row2_modified)
        # Append an empty Pandas Series for visual separation with index
        empty_row = pd.Series([''] * (len(row1[1]) + 1), index=['Index'] + list(row1[1].index))
        differing_predictions.append(empty_row)
        # Increment the difference index after adding each pair
        difference_index += 1

# Convert the list of differing predictions to a DataFrame
diff_df = pd.DataFrame(differing_predictions)

# Define the output file path for the differing predictions
diff_file_name = f'{file_name_1}_{file_name_2}.csv'
diff_file_path = f'{stor_path}/predictions/diff/{diff_file_name}'

# Save the DataFrame to a CSV file
diff_df.to_csv(diff_file_path, index=False)

print(f"Differing predictions have been saved to {diff_file_path}")
