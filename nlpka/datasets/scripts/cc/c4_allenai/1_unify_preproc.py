if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import os
    import json
    from tqdm import tqdm

    import spacy
    spacy = spacy.blank("en")
    spacy.add_pipe('sentencizer')

    from nltk.tokenize import word_tokenize as word_punct_tokenize, RegexpTokenizer, sent_tokenize
    word_tokenize = RegexpTokenizer(r'\w+')

    from nlpka.tokenizers.lib.sent.ka_sen_tok import KaSenTok
    ka_sen_tok = KaSenTok()

    from nlpka.tools.fb.lid import FB_LID
    lid = FB_LID()

    import nlpka.datasets.storage.raw.cc.c4_allenai as raw_c4
    raw_c4_path = common.get_module_location(raw_c4)
    raw_c4_ka_path = os.path.join(raw_c4_path, 'ka')

    sent_tok_methods = ['kast'] # nltksentok | kast | spacysentok
    for sent_tok_method in sent_tok_methods:
        text_limit = 0
        output_file_name = f'{sent_tok_method}_lid_dedup_{text_limit}.txt' if text_limit else f'{sent_tok_method}_lid_dedup.txt'
        output_file_path = os.path.join(raw_c4_path, output_file_name)

        # Initialize a list to hold the extracted text
        all_filtered_count = 0
        extracted_texts_count = 0
        extracted_sentences = set()
        extracted_words_count = 0
        extracted_tokens_count = 0

        # Loop through each file in the directory
        for filename in tqdm(os.listdir(raw_c4_ka_path), total=len(os.listdir(raw_c4_ka_path))):
            # Check if the file is a .json file
            if filename.endswith('.json'):
                # Construct the full file path
                file_path = os.path.join(raw_c4_ka_path, filename)

                # Open and read the file line by line
                with open(file_path, 'r') as file:
                    total_lines = sum(1 for line in file)
                    print(f'total_lines: {total_lines}')
                with open(file_path, 'r') as file:
                    for line in tqdm(file, total=total_lines):
                        # Parse the JSON string
                        try:
                            json_data = json.loads(line)
                            # Extract the 'text' key
                            if 'text' in json_data:
                                text = json_data['text']
                                extracted_texts_count += 1

                                # Tokenize text as sentences
                                sents = []
                                if sent_tok_method == 'kast':
                                    sents = ka_sen_tok.tokenize(text)

                                elif sent_tok_method == 'nltksentok':
                                    sents = sent_tokenize(text)

                                else:
                                    doc = spacy(text)
                                    sents = [sent.text for sent in doc.sents]

                                # Filter not Georgian sentences
                                sents_ka, filtered_count = lid.predict_ka(sents)
                                all_filtered_count += filtered_count

                                # Tokenize using nltk and update the counts
                                for sent in sents_ka:
                                    words_count = len(word_tokenize.tokenize(sent))
                                    if words_count > 2:
                                        # Deduplicate extrcted sentences by adding them into the set
                                        prev_len = len(extracted_sentences)
                                        extracted_sentences.add(sent)
                                        if prev_len != len(extracted_sentences):
                                            extracted_words_count += words_count
                                            extracted_tokens_count += len(word_punct_tokenize(sent))
                                        else:
                                            all_filtered_count += 1
                                    else:
                                        all_filtered_count += 1

                        except json.JSONDecodeError:
                            continue
                        if text_limit and extracted_texts_count >= text_limit:
                            break
            if text_limit and extracted_texts_count >= text_limit:
                break
        
    print('Output File Path: ', output_file_path)
    print('Output File Name: ', output_file_name)
    print('Texts: ', extracted_texts_count)
    print('Sentences: ', len(extracted_sentences))
    print('Filtered Sentences: ', all_filtered_count)
    print('Filtered Sentences %: ', all_filtered_count/((all_filtered_count+len(extracted_sentences))/100))
    print('Words: ', extracted_words_count)
    print('Tokens: ', extracted_tokens_count)
    
    # Write extracted sentences into the unified output file
    with open(output_file_path, 'w') as output_file:
        for sentence in tqdm(extracted_sentences):
            output_file.write(sentence + '\n')

# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/kasentok_lid_dedup_1000.txt
# Output File Name:  kasentok_lid_dedup_1000.txt
# Texts:  1000
# Sentences:  17177
# Words:  306707
# Tokens:  372588

# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/nltksentok_lid_dedup_1000.txt
# Output File Name:  nltksentok_lid_dedup_1000.txt
# Texts:  1000
# Sentences:  17452
# Words:  311145
# Tokens:  372010

# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/spacysentok_lid_dedup_1000.txt
# Output File Name:  spacysentok_lid_dedup_1000.txt
# Texts:  1000
# Sentences:  3796
# Words:  319805
# Tokens:  383084

# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/kasentok_lid_dedup.txt
# Output File Name:  kasentok_lid_dedup.txt
# Texts:  2,295,551
# Sentences:  39,238,429
# Words:  742,896,262
# Tokens:  901,376,863
            
# Output File Path:  /nlpka_runner/nlpka/datasets/storage/raw/cc/c4_allenai/kast_lid_dedup.txt
# Output File Name:  kast_lid_dedup.txt
# Texts:  2,295,551
# Sentences:  39,178,693 (~40%)
# Removed Sentences:  52,932,985 (~60%)
# Words:  729,593,291
# Tokens:  883,622,084


# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/nltksentok_lid_dedup.txt
# Output File Name:  nltksentok_lid_dedup.txt
# Texts:  2,295,551
# Sentences:  39,322,042
# Words:  0
# Tokens:  0

# Output File Path:  /Users/besom/Documents/Projects/AI/GAIN/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/spacysentok_lid_dedup.txt
# Output File Name:  spacysentok_lid_dedup.txt
# Texts:  2,295,551
# Sentences:  9,049,492
# Words:  0
# Tokens:  0