if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import os
    import json
    import chardet
    from tqdm import tqdm

    import nlpka.datasets.storage.raw.cc.c4_allenai as raw_c4
    raw_c4_path = common.get_module_location(raw_c4)
    raw_c4_ka_path = os.path.join(raw_c4_path, 'ka')

    text_limit = 0
    output_file_name = f'unified_exact_dedup_{text_limit}.txt' if text_limit else f'unified_exact_dedup.txt'
    output_file_path = os.path.join(raw_c4_path, output_file_name)

    # Initialize a list to hold the extracted text
    texts_count = 0
    texts = set()

    # Loop through each file in the directory
    for filename in tqdm(os.listdir(raw_c4_ka_path), total=len(os.listdir(raw_c4_ka_path))):
        print(len(os.listdir(raw_c4_ka_path)), filename)
        # Check if the file is a .json file
        if filename.endswith('.json'):
            # Construct the full file path
            file_path = os.path.join(raw_c4_ka_path, filename)

            with open(file_path, 'r') as file:
                total_lines = sum(1 for _ in file)
                print(f'total_lines: {total_lines}')
            with open(file_path, 'r') as file:
                for line in tqdm(file, total=total_lines):
                    # Parse the JSON string
                    try:
                        json_data = json.loads(line)
                        # Extract the 'text' key
                        if 'text' in json_data:
                            text = json_data['text']
                            if text_limit and texts_count >= text_limit:
                                break
                            texts_count += 1
                            if len(text) < 20: continue
                            if text.endswith('\n'): text = text[:-1]
                            # print(text)
                            # print('=================')
                            texts.add(text)

                    except json.JSONDecodeError:
                        continue
                    if text_limit and texts_count >= text_limit:
                        break
        if text_limit and texts_count >= text_limit:
            break

    print('Output File Path: ', output_file_path)
    print('Output File Name: ', output_file_name)
    print('Texts all: ', texts_count)
    print('Texts clean: ', len(texts))
    print('Texts exact dedups: ', texts_count - len(texts))
    
    # Write extracted sentences into the unified output file
    with open(output_file_path, 'w', newline='', encoding='utf-8') as output_file:
        for text in tqdm(texts):
            text = text.replace('\n', '\\n')  # Escape newlines
            output_file.write(text + '\n')

# Output File Path:  /Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/cc/c4_allenai/_unified_exact_dedup.txt
# Output File Name:  unified_exact_dedup.txt
# Texts all:  2296551
# Texts clean:  2295551
# Texts exact dedups:  0