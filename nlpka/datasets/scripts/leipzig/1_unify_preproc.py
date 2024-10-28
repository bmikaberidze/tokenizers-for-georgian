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
    
    # =============================================================================================

    import nlpka.datasets.storage.raw.leipzig as raw_lpz
    raw_lpz_path = common.get_module_location(raw_lpz)
    raw_lpz_dirs = [
        'kat_news_2019_100K',
        'kat_news_2020_100K',
        'kat_newscrawl_2011_300K',
        'kat_wikipedia_2016_300K',
        'kat_wikipedia_2021_300K',
        'kat_newscrawl_2016_1M',
        'kat-ge_web_2019_1M',
    ]

    sent_tok_method = 'kasentok'
    
    text_limit = 0
    # output_file_name = f'lid_dedup_{text_limit}.txt' if text_limit else f'lid_dedup.txt'
    output_file_name = f'unified_exact_dedup_{text_limit}.txt' if text_limit else f'unified_exact_dedup.txt'
    output_file_path = os.path.join(raw_lpz_path, output_file_name)

    # Initialize a list to hold the extracted text
    extracted_texts_count = 0
    extracted_sentences = set()
    extracted_words_count = 0
    extracted_tokens_count = 0

    for raw_lpz_dir in raw_lpz_dirs:
        raw_lpz_file_name = f'{raw_lpz_dir}-sentences.txt'
        raw_lpz_file_path = f'{raw_lpz_path}/{raw_lpz_dir}/{raw_lpz_file_name}'

        # Open and read the file line by line
        with open(raw_lpz_file_path, 'r') as file:
            for line in tqdm(file):
                text = line[line.index('\t')+1:]
                if text.endswith('\n'): text = text[:-1]
                extracted_texts_count += 1
                extracted_sentences.add(text)

                # Tokenize text as sentences
                # sents = []
                # if sent_tok_method == 'kasentok':
                #     sents = ka_sen_tok.tokenize(text)

                # elif sent_tok_method == 'nltksentok':
                #     sents = sent_tokenize(text)

                # else:
                #     doc = spacy(text)
                #     sents = [sent.text for sent in doc.sents]

                # # Filter not Georgian sentences
                # sents_ka = lid.predict_ka([text])

                # # Deduplicate extrcted sentences by adding them into the set
                # extracted_sentences.update(sents_ka)

                # Tokenize using nltk and update the counts
                # for sent in sents_ka:
                #     extracted_words_count += len(word_tokenize.tokenize(sent))
                #     extracted_tokens_count += len(word_punct_tokenize(sent))

                if text_limit and extracted_texts_count >= text_limit:
                    break
        if text_limit and extracted_texts_count >= text_limit:
            break

    print('Output File Path: ', output_file_path)
    print('Output File Name: ', output_file_name)
    print('Texts: ', extracted_texts_count)
    print('Sentences: ', len(extracted_sentences))
    print('Words: ', extracted_words_count)
    print('Tokens: ', extracted_tokens_count)
    
    # Write extracted sentences into the unified output file
    with open(output_file_path, 'w') as output_file:
        for sentence in tqdm(extracted_sentences):
            output_file.write(sentence + '\n')


# with ka_sen_tok
# 
# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/leipzig/lid_dedup_1000.txt
# Output File Name:  lid_dedup_1000.txt
# Texts:  1000
# Sentences:  969
# Words:  15113
# Tokens:  17876
# 
# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/leipzig/lid_dedup.txt
# Output File Name:  lid_dedup.txt
# Texts:  2500000
# Sentences:  2409839
# Words:  32738245
# Tokens:  39129054

# without ka_sen_tok
# 
# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/leipzig/lid_dedup_1000.txt
# Output File Name:  lid_dedup_1000.txt
# Texts:  1000
# Sentences:  966
# Words:  15108
# Tokens:  17769
# 
# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/leipzig/lid_dedup.txt
# Output File Name:  lid_dedup.txt
# Texts:  2500000
# Sentences:  2406982
# Words:  32795486
# Tokens:  39074167