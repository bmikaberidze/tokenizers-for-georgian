import conllu
from datasets import Dataset, DatasetDict

ud_pos_name = "xpos"
ud_pos_path = f"/Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/benchmarks/pos/ud/{ud_pos_name}"
ud_path = "/Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/ud/ka_glc-ud-test-corrected.conllu"
train_split = 110
validation_split = train_split + 20

def create_pos_benchmark(sentences):
    pos_benchmark_data = {
        'id': [],
        'pos_tags': [],
        'tokens': []
    }

    for sentence in sentences:
        sentence_ids = []
        sentence_xpos_tags = []
        sentence_token_forms = []

        for token in sentence:
            id = token['id']
            if not isinstance(id, tuple):
                sentence_ids.append(id)
                sentence_xpos_tags.append(token[ud_pos_name])
                sentence_token_forms.append(token['form'])

        assert len(sentence_ids) == len(sentence_xpos_tags) == len(sentence_token_forms)

        pos_benchmark_data['id'].append(sentence_ids)
        pos_benchmark_data['pos_tags'].append(sentence_xpos_tags)
        pos_benchmark_data['tokens'].append(sentence_token_forms)

    return Dataset.from_dict(pos_benchmark_data)


with open(ud_path, "r", encoding="utf-8") as ud_file:
    ud_sentences = list(conllu.parse_incr(ud_file))

    dataset_dict = {
        'train': create_pos_benchmark(ud_sentences[:train_split]),
        'validation': create_pos_benchmark(ud_sentences[train_split:validation_split]),
        'test': create_pos_benchmark(ud_sentences[validation_split:]),
    }

    dataset_dict = DatasetDict(dataset_dict)
    print(dataset_dict)

    dataset_dict.save_to_disk(ud_pos_path)