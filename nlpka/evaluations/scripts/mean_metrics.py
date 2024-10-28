import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import pandas as pd
import nlpka.evaluations.storage as eval_stor
eval_stor = common.get_module_location(eval_stor)

# Load the CSV file to see its structure and content
# file_name = 'ToksB1.csv'
# file_name = '12_tokenizers_26x_finetuning.csv'
# file_name = 'mbert_cased_26x_finetuning.csv' # 20240623174300
# file_name = 'byte_level_26x_finetuning.csv' # 20240617202755
# file_name = '13_tokenizers_4x.csv'
# file_name = 'wp_8k_toxd_cross_val.csv' # 20240603030916
# file_name = 'wp_8k_toxd_cross_val_5x.csv' # 1__ / 2__ / 3__ / 4__ / 5__
# file_name = 'wp_8k_toxd_cross_val_5x_mean.csv' # __
# file_name = 'spu_64k_sa_gss_cross_val.csv' # # 'mi_20240605082227', / 'ma_20240605082227', / 'w_20240605082227',
# file_name = '13_tokenizers_gss_26x_finetuning.csv'
# file_name = 'byte_level_26x_sa_gss.csv' # 20240617202755
file_name = 'wp_8k_toxd_stratified_cross_val_5x.csv' #  20240603030916
# file_name = 'mwp_toxd_stratified_cross_val_5x.csv' #  20240623174300

file_path = f'{eval_stor}/{file_name}'
data = pd.read_csv(file_path)

# Display the first few rows and the column names to understand its structure
data.head(), data.columns

idents = [
    # 'mi_20240605082227',
    # 'ma_20240605082227',
    # 'w_20240605082227',
    '20240603030916'
    # '20240617202755',
    # '20240623174300',
    # 'byte_level_bpe|all_8k',
    # 'byte_level_bpe|all_16k',
    # 'byte_level_bpe|all_32k',
    # 'byte_level_bpe|all_64k',
    # 'wordpiece|all_8k',
    # 'wordpiece|all_16k',
    # 'wordpiece|all_32k',
    # 'wordpiece|all_64k',
    # 'unigram|all_8k',
    # 'unigram|all_16k',
    # 'unigram|all_32k',
    # 'unigram|all_64k',
]

# Function to assign the appropriate identifier based on 'Name'
def assign_identifier(name):
    for ident in idents:
        if ident in name:
            return ident
    return None  # or return a default value if no identifier matches

# Apply this function to the 'Name' column to create a new 'Identifier' column
data['Identifier'] = data['Name'].apply(assign_identifier)

numeric_columns = [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
numeric_columns.append('Identifier')
data = data[numeric_columns]

# Group by the new 'Identifier' column and calculate the mean for the numeric columns
grouped_data = data.groupby('Identifier').mean()

# Save the grouped data to a new CSV file
output_file_name = file_name.replace('.csv', '_mean.csv')
output_path = f'{eval_stor}/{output_file_name}'
grouped_data.to_csv(output_path)
print(f"Data saved to: {output_path}")

# Calculate the standard deviations for the numeric columns
std_data = data.groupby('Identifier').std()

# Save the grouped data and standard deviations to new CSV files
output_file_name_std = file_name.replace('.csv', '_std.csv')
output_path_std = f'{eval_stor}/{output_file_name_std}'
std_data.to_csv(output_path_std)
print(f"Standard deviations saved to: {output_path_std}")