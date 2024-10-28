if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import os
    import chardet
    from tqdm import tqdm
    import nlpka.datasets.storage.raw.wiki as raw_wiki
    out_wiki_path = common.get_module_location(raw_wiki)

    raw_wiki_path = '/Users/besom/Documents/Projects/AI/Georgian/Corpora/wiki/wikiextractor/text'

    text_limit = 0
    output_file_name = f'unified_exact_dedup_{text_limit}.txt' if text_limit else f'unified_exact_dedup.txt'
    output_file_path = os.path.join(out_wiki_path, output_file_name)

    texts_count = 0
    texts = set()

    # Iterate through all sub-directories
    for subdir, _, files in os.walk(raw_wiki_path):
        for file in files:
            filepath = os.path.join(subdir, file)
            with open(filepath, 'rb') as file:
                raw_data = file.read()
                encoding = chardet.detect(raw_data)['encoding']
                print(encoding)
            with open(filepath, 'r', encoding=encoding) as file:
                for line in tqdm(file):
                    text = line.strip()
                    if text.startswith('<'): continue
                    texts_count += 1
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
# Texts all:  1,934,946
# Texts clean:  712,332
# Texts exact dedups:  1,222,614