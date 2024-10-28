import pandas as pd

path = 'nlpka/datasets/storage/raw/toxd/'

feather_file_path = path + 'comments.feather' 
df = pd.read_feather(feather_file_path)

# Reverse the order of the columns
df = df[df.columns[::-1]]

csv_file_path = path + 'comments.csv'
df.to_csv(csv_file_path, index=False)
