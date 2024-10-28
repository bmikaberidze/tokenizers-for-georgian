if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import os
    from tqdm import tqdm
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
    
    text_limit = 0
    output_file_name = f'unified_exact_dedup_{text_limit}.txt' if text_limit else f'unified_exact_dedup.txt'
    output_file_path = os.path.join(raw_lpz_path, output_file_name)

    texts_count = 0
    texts = set()

    for raw_lpz_dir in raw_lpz_dirs:
        raw_lpz_file_name = f'{raw_lpz_dir}-sentences.txt'
        raw_lpz_file_path = f'{raw_lpz_path}/{raw_lpz_dir}/{raw_lpz_file_name}'

        # Open and read the file line by line
        with open(raw_lpz_file_path, 'r', encoding='utf-8') as file:
            for line in tqdm(file):
                texts_count += 1
                text = line[line.index('\t')+1:]
                if len(text) < 20: continue
                if text.endswith('\n'): text = text[:-1]
                texts.add(text)

                if text_limit and texts_count >= text_limit:
                    break
        if text_limit and texts_count >= text_limit:
            break

    print('Output File Path: ', output_file_path)
    print('Output File Name: ', output_file_name)
    print('Texts all: ', texts_count)
    print('Texts clean: ', len(texts))
    print('Texts exact dedups: ', texts_count - len(texts))
    
    # Write clean texts into the unified output file
    with open(output_file_path, 'w', encoding='utf-8') as output_file:
        for text in tqdm(texts):
            output_file.write(text + '\n')

# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/leipzig/unified_exact_dedup.txt
# Output File Name:  unified_exact_dedup.txt
# Texts all:  3100000
# Texts clean:  3014297
# Texts exact dedups:  85703