
import pandas as pd
storp='/Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/benchmarks/text_classification/toxd'
path = f'{storp}/comments_train.csv'
df = pd.read_csv(path)
toxic_df = df[df['toxity_label'] == 1]
non_toxic_df = df[df['toxity_label'] == 0]

toxic_df.to_csv(f'{storp}/toxic_comments.csv', index=False)
non_toxic_df.to_csv(f'{storp}/non_toxic_comments.csv', index=False)