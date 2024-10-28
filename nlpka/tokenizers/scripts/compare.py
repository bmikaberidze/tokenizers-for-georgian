import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from types import SimpleNamespace
from nlpka.tokenizers.tokenizer import TOKENIZER
from nlpka.tools.enums import ModelArchSE, PretSourceSE, TokTypeSE, TokAlgSE
# import transformers
# transformers.logging.set_verbosity_debug()


if (__name__ == '__main__'):

    # Specify the sentence to tokenize
    sentences = [
        # "ეს არის სატესტო წინადადება ßßßß",
        # "მე დედაჩემისთვის მინდოდა მეთქვა, რომ მალე მოვალ",
        # "თოვლი და ტალახი, შავ-თეთრი კადრები",
        # "ჰიდროელექტროსადგური",

        # "საქართველოს სამხედრო-პოლიტიკური ძლიერება დამყარებული იყო თავისი დროისათვის განვითარებულ მრავალდარგოვან ეკონომიკაზე. კერძოდ, ქვეყნის ეკონომიკურ შესაძლებლობებზე მიუთითებს სარწყავი არხების რთული სისტემის შექმნა. მაგალითად, თამარ მეფის დროს გაყვანილი მარტო ერთი ასეთი არხი სიგრძით 119 კმ იყო და 53 ათას ჰექტარ ფართობს რწყავდა. არხების მშენებლობას თან სდევდა მემინდვრეობისა და მებაღეობა-მევენახეობის შემდგომი განვითარება. საქართველოში მოჰყავდათ, აგრეთვე, ბრინჯი, სელი, ბამბა, გავრცელებული იყო მეაბრეშუმეობა. სოფლის მეურნეობის მეორე მნიშვნელოვან დარგს წარმოადგენდა მეცხოველეობა.",
        # "საქართველოს სამხედრო-პოლიტიკური ძლიერება დამყარებული იყო თავისი დროისათვის განვითარებულ მრავალდარგოვან ეკონომიკაზე. კერძოდ, ქვეყნის ეკონომიკურ შესაძლებლობებზე მიუთითებს სარწყავი არხების რთული სისტემის შექმნა. მაგალითად, თამარ მეფის დროს გაყვანილი მარტო ერთი ასეთი არხი სიგრძით 119 კმ იყო და 53 ათას ჰექტარ ფართობს რწყავდა. არხების მშენებლობას თან სდევდა მემინდვრეობისა და მებაღეობა-მევენახეობის შემდგომი განვითარება. საქართველოში მოჰყავდათ, აგრეთვე, ბრინჯი, სელი, ბამბა, გავრცელებული იყო მეაბრეშუმეობა. სოფლის მეურნეობის მეორე მნიშვნელოვან დარგს წარმოადგენდა მეცხოველეობა. \
        # ვაჭრობა-ხელოსნობის ძირითად ცენტრებს ქალაქები წარმოადგენდა. თბილისში XIII ს-ის დამდეგს 100 ათასამდე ადამიანი ცხოვრობდა. მნიშვნელოვანი ქალაქები იყო ქუთაისი, რუსთავი, გორი, დმანისი და სხვ. ამ პერიოდის საქართველოში, განსაკუთრებით, განვითრებული იყო თიხის ჭურჭლის წარმოება. თამარის დროს უბრალო თიხის ჭურჭელთან ერთად დიდი რაოდენობით მზადდებოდა მოჭიქული ჭურჭლები. საქართველოში აგრეთვე ფართოდ იყო გავრცელებული სპილენძისა და ოქრო-ვერცხლის ჭურჭლის წარმოება. საქართველო ვაჭრობდა ახლო აღმოსავლეთის ქვეყნებთან, ბიზანტიასთან, რუსეთთან. იმდროინდელ საქართველოს მნიშვნელოვანი სავაჭრო ურთიერთობები ჰქონდა მეზობლებთან - არაბეთთან, ბიზანტიასთან და სხვა სახელმწიფოებთან. საქართველოში იმპორტის სახით შემოჰქონდათ სხვადასხვა სახის ქსოვილი, ქაღალდი და სხვა ნივთები.\
        # თამარის ეპოქის ეკონომიკურ ცხოვრებაში ფული აქტიურ როლს ასრულებდა. თბილისში საუკუნეთა განმავლობაში არსებობდა ზარაფხანა. ზარაფხანა იყო აგრეთვე ქუთაისშიც. სხვადასხვა პერიოდში საქართველოს სხვადასხვა ტერიტორიაზე, თამარ მეფის დროს მოჭრილი არაერთი მონეტა აღმოუჩენიათ.\
        # XI-XIII ს-ის დასაწყისში ფეოდალურმა ქართულმა კულტურამ თავისი აყვავების უმაღლეს წერტილს მიაღწია. განვითარდა ფილოსოფიური აზროვნება, ისტორიოგრაფია, ფილოლოგია, საეკლესიო და საერო ლიტერატურა, ხელოვნება. XII ს-ის დასასრულს განეკუთვნება დიდი ქართველი პოეტის, შოთა რუსთაველის, „ვეფხისტყაოსანი“.\
        # XII საუკუნეშია შექმნილი, აგრეთვე, ქართული საისტორიო თხზულებათა კრებული „ქართლის ცხოვრება“, რომელიც მეტად მნიშვნელოვან ცნობებს შეიცავს როგორც საქართველოს, ისე კავკასიის სხვა ქვეყნების შესახებ.\
        # ოქროს ხანაშია შექმნილი ქართული არქიტექტურის მონუმენტური ძეგლებიდან აღსანიშნავია ბაგრატის, სვეტიცხოვლისა და ალავერდის ტაძრები (XI ს.), გელათის მონასტერი, მეფის სასახლე გეგუთში, კლდეში ნაკვეთი სამონასტრო ანსამბლი ვარძია (XII ს.), ფიტარეთისა და ბეთანიის ეკლესიები (XIII ს-ის დასაწყისი) და სხვ. ეკლესია-მონასტრებმა შემოინახეს ქვის მხატვრული დამუშავებისა და კედლის მოხატულობის ბრწყინვალე ნიმუშები. განვითარების მაღალ დონეზე იდგა ხელნაწერი წიგნების გაფორმება, ოქრომჭედლობა, ტიხრული მინანქრის წარმოება და სხვ.",
        
        # "კა­ლათ­ბურ­თე­ლი გი­ორ­გი ცინ­ცა­ძე ნოე სუ­ლა­ბე­რი­ძის გა­და­ცე­მა­ში 'ნო­ეს­თან' 90-იანი წლე­ბის რთულ პე­რი­ოდს იხ­სე­ნებს და დე­დის შე­სა­ხებ სა­უბ­რობს.\
        # \
        # ყვე­ლა­ზე დიდი მად­ლო­ბა დე­დას ეკუთ­ვნის. ხომ ამ­ბო­ბენ, რომ 90-ია­ნებ­ში ქა­ლებ­მა გა­და­არ­ჩი­ნეს სა­ქარ­თვე­ლო, ჩემი ოჯა­ხი დე­დამ გა­და­არ­ჩი­ნა. საკ­მა­ოდ პა­ტა­რა ასაკ­ში და­შორ­დნენ დედა და მამა, საკ­მა­ოდ შეძ­ლე­ბუ­ლი ოჯა­ხის წევ­რე­ბი ვი­ყა­ვით.\
        # შემ­დეგ მხედ­რი­ონ­მა მა­მა­ჩემს სა­ერ­თოდ ყვე­ლა­ფე­რი (წა­არ­თვა).\
        # \
        # შემ­დეგ იყო ათწ­ლი­ა­ნი პე­რი­ო­დი, რო­დე­საც დედა გახ­და ჩვე­უ­ლებ­რი­ვი მე­ო­მა­რი. ჩემ­თვის და ჩემი დის­თვის აკე­თებ­და ყვე­ლა­ფერს - რაც შე­ეძ­ლო და რაც არ შე­ეძ­ლო.",

        # "ლე­ო­ნარ­დო დი­კაპ­რი­ოს ფა­ნებ­მა უკვე იცი­ან, რომ მისი ახა­ლი შეყ­ვა­რე­ბუ­ლი იტა­ლი­ე­ლი სუ­პერ­მო­დე­ლი, ვი­ტო­რია ჩე­რე­ტია. ბოლო რამ­დე­ნი­მე კვი­რაა ვრცელ­დე­ბა ინ­ფორ­მა­ცია, რომ ვი­ტო­რია და ლეო და­ი­ნიშ­ნენ, თუმ­ცა Page Six-ის წყა­რო­ე­ბის ცნო­ბით, ეს ინ­ფორ­მა­ცია სი­მარ­თლეს არ შე­ე­სა­ბა­მე­ბა.\
        # \
        # რო­გორც გა­მო­ცე­მა წერს, წყვილს შო­რის ურ­თი­ერ­თო­ბა საკ­მა­ოდ სე­რი­ო­ზუ­ლია, თუმ­ცა საქ­მე ნიშ­ნო­ბამ­დე ჯერ არ მი­სუ­ლა.\
        # ახ­ლა­ხან ლეო და ვი­ტო­რია კა­ლი­ფორ­ნი­ა­ში, სან­ტა მო­ნი­კა­ში შე­ნიშ­ნეს. წყვი­ლი რო­ბერტ დე ნი­როს­თან, შონ პენ­თან და სო­ფია ვერ­გა­რას­თან ერ­თად სა­ვახ­შმოდ, ერთ-ერთ რეს­ტო­რან­ში იმ­ყო­ფე­ბო­და."
        
        "[CLS] კატამარანი ƃ [SEP]",
        # "კატამარანმა",
        # "კატამარანის",
        # "კატამარანს",
        # "კატამარანამდე",
        # "კატამარანით",
        # "კატამარანად",
        # "კატამარანო",
        # "კატამარანისთვის",
        # "კატამარანისეული",
        
        # "ხე",
        # "ხემ",
        # "ხეს",
        # "ხის",
        # "ხით",
        # "ხედ",
        # "ხევ",
        # "ხეო",
    ]

    tokenizers = []
    config = SimpleNamespace()
    config.model = SimpleNamespace()
    config.tokenizer = SimpleNamespace()
    from transformers import AutoTokenizer
    p = 'path/to/save'
    for name, source, type, alg, lm_arch in [
        ("all_64k", PretSourceSE.LOCAL, TokTypeSE.WORDPIECE, None, ModelArchSE.ELECTRA),
        ("all_64k", PretSourceSE.LOCAL, TokTypeSE.BYTE_LEVEL_BPE, None, ModelArchSE.ROBERTA),
        ("all_64k", PretSourceSE.LOCAL, TokTypeSE.NATIVE_SENTPIECE, TokAlgSE.UNIGRAM, ModelArchSE.XLNET),
        # ("bert-base-multilingual-cased", PretSourceSE.HUGGINGFACE, TokTypeSE.WORDPIECE, None, ModelArchSE.BERT),
        # ("bert-base-multilingual-uncased", PretSourceSE.HUGGINGFACE, TokTypeSE.WORDPIECE, None, ModelArchSE.BERT),
        # ("jnz/electra-ka", PretSourceSE.HUGGINGFACE, TokTypeSE.WORDPIECE, None, ModelArchSE.BERT),
        # ("xlm-mlm-100-1280", PretSourceSE.HUGGINGFACE, TokTypeSE.BPE, None, ModelArchSE.BERT),
        # ("xlm-mlm-17-1280", PretSourceSE.HUGGINGFACE, TokTypeSE.BPE, None, ModelArchSE.BERT),
        # ("google/mt5-base", PretSourceSE.HUGGINGFACE, TokTypeSE.HUGGINGFACE_SENTPIECE, TokAlgSE.UNIGRAM, ModelArchSE.BERT),
        # ("xlm-roberta-base", PretSourceSE.HUGGINGFACE, TokTypeSE.HUGGINGFACE_SENTPIECE, TokAlgSE.UNIGRAM, ModelArchSE.BERT),
        # ("xlm-roberta-large", PretSourceSE.HUGGINGFACE, TokTypeSE.HUGGINGFACE_SENTPIECE, TokAlgSE.UNIGRAM, ModelArchSE.BERT),
    ]:
        config.model.architecture = lm_arch
        config.tokenizer.source = source
        config.tokenizer.name = f'{name}/{lm_arch}'
        config.tokenizer.type = type
        config.tokenizer.algorithm = alg
        t =  SimpleNamespace(**{ 
                'name': f'{type}/{name}', 
                'tokenizer': TOKENIZER.load(config) 
            })
        tokenizers.append(t)
        # tokenizer_path = TOKENIZER.gen_path(PretSourceSE.LOCAL, f'{name}/{ModelArchSE.ROBERTA}', type, alg)
        # print(tokenizer_path)
        # t.tokenizer = TOKENIZER.to_lm_fasttok(t.tokenizer, ModelArchSE.ROBERTA)
        # t.tokenizer.save_pretrained(tokenizer_path)
    
    # exit()
    native_sentpiece_key = 'native_sentpiece'
    byte_level_bpe_key = 'byte_level_bpe'
    wordpiece_key = 'wordpiece'
    overlap_map = {
        native_sentpiece_key: [
            byte_level_bpe_key,
            wordpiece_key,
        ],
        byte_level_bpe_key: [
            native_sentpiece_key,
            wordpiece_key,
        ],
        wordpiece_key: [
            native_sentpiece_key,
            byte_level_bpe_key,
        ],
    }

    import nlpka.datasets.storage as ds_stor
    ds_stor_path = common.get_module_location(ds_stor)

    ds_name = 'scripts_ds'

    # ds_name = 'kast_near_10000.txt'
    # path = f'{ds_stor_path}/unigram/high_quality/{ds_name}'

    # ds_name = 'ELRC-5218-Georgian_Legal_MT.en-ka.ka'
    # path = f'/Users/besom/Documents/Projects/AI/Georgian/Corpora/OPUS/ELRC-5218-Georgian_Legal_MT_v1/en-ka.txt/{ds_name}'
    
    ds_name = 'tox_comments.txt'
    path = f'{ds_stor_path}/benchmarks/text_classification/toxd/{ds_name}'
    
    with open(f'{path}', 'r') as file:
        sentences = [line.strip() for line in file.readlines()]

    results = []
    for t in tqdm(tokenizers):

        # t.tokenizer.save_pretrained(f'{TOKENIZER.stor_path}/native_sentpiece/{t.name}')
        # continue

        vocab = t.tokenizer.get_vocab()
        vocab_id_to_token = {id: token for token, id in vocab.items()}

        print(t.name)
        print('pad', t.tokenizer.pad_token, t.tokenizer.pad_token_id, vocab[t.tokenizer.pad_token], vocab_id_to_token[t.tokenizer.pad_token_id]) if t.tokenizer.pad_token else None
        print('unk', t.tokenizer.unk_token, t.tokenizer.unk_token_id, vocab[t.tokenizer.unk_token], vocab_id_to_token[t.tokenizer.unk_token_id]) if t.tokenizer.unk_token else None
        print('bos', t.tokenizer.bos_token, t.tokenizer.bos_token_id, vocab[t.tokenizer.bos_token], vocab_id_to_token[t.tokenizer.bos_token_id]) if t.tokenizer.bos_token else None
        print('eos', t.tokenizer.eos_token, t.tokenizer.eos_token_id, vocab[t.tokenizer.eos_token], vocab_id_to_token[t.tokenizer.eos_token_id]) if t.tokenizer.eos_token else None
        print('cls', t.tokenizer.cls_token, t.tokenizer.cls_token_id, vocab[t.tokenizer.cls_token], vocab_id_to_token[t.tokenizer.cls_token_id]) if t.tokenizer.cls_token else None
        print('sep', t.tokenizer.sep_token, t.tokenizer.sep_token_id, vocab[t.tokenizer.sep_token], vocab_id_to_token[t.tokenizer.sep_token_id]) if t.tokenizer.sep_token else None
        print('mask', t.tokenizer.mask_token, t.tokenizer.mask_token_id, vocab[t.tokenizer.mask_token], vocab_id_to_token[t.tokenizer.mask_token_id]) if t.tokenizer.mask_token else None
        # continue
        # exit()

        sentences = [text.replace('\xad', '').replace('[EOT]', '') for text in sentences]

        max_length = 2048 # 512 # 1024 # 2048
        tokenized_sents = [
            t.tokenizer(
                # f'{t.tokenizer.bos_token}{text}{t.tokenizer.eos_token}', 
                text,
                return_tensors="np", 
                truncation=False,
                padding=True, # 'max_length',
                max_length=max_length,
                add_special_tokens=True,
                return_token_type_ids=False, 
                return_length=True,
            ) for text in sentences
        ]

        def splits_per_word(sentences):
            # Preprocess dataset to isolate words
            words = [word for sentence in sentences for word in sentence.split()]
            # Tokenize each word and count how many tokens it is split into
            split_counts = [len(t.tokenizer.tokenize(word)) for word in words]
            # for w in words:
            #     print(w, t.tokenizer.tokenize(w))
            # Calculate the average number of splits per word
            average_splits_per_word = sum(split_counts) / len(words)
            # print(average_splits_per_word, sum(split_counts), len(words), words)
            return average_splits_per_word
    
        def token_mean_length(sentences):
            '''Analyze average token length in characters'''
            tokens_lengths = []
            for text in sentences:
                tokens_lengths.extend([len(token) for token in t.tokenizer.tokenize(text)])
            return np.mean(tokens_lengths)
        
        def round_trips(sentences, false_examples=10):
            rt = SimpleNamespace()
            rt.len = SimpleNamespace()
            rt.perc = SimpleNamespace()
            rt.false_examples = []
            rt.list = []
            for text in sentences:
                encoded = t.tokenizer.tokenize(text)
                decoded = t.tokenizer.convert_tokens_to_string(encoded)
                is_true = text.strip() == decoded.strip()
                rt.list.append(is_true)
                if not is_true and false_examples: 
                    rt.false_examples.append((text, decoded))
                    false_examples -= 1
            rt.len.all = len(rt.list)
            rt.len.true = rt.list.count(True)
            rt.len.false = rt.len.all - rt.len.true
            rt.perc.true = rt.len.true / rt.len.all * 100
            rt.perc.false = rt.len.false / rt.len.all * 100
            return rt

        def count_tokens(tokenized_sents, most_frequent_examples=25):
            counts = SimpleNamespace()
            counts.dict = {}
            for sent in tokenized_sents:
                # print(sent)
                # print(len(sent['input_ids'][0]), sent['input_ids']); 
                # exit()
                for tokens in sent['input_ids']:
                    # print(tokens)
                    for token in tokens:
                        token = int(token)
                        if token in counts.dict:
                            counts.dict[token] += 1
                        else:
                            counts.dict[token] = 1
            counts.all = sum(counts.dict.values())
            counts.unique = len(counts.dict)
            counts.unique_perc = counts.unique / len(vocab) * 100
            counts.most_frequents = sorted(counts.dict.items(), key=lambda item: item[1], reverse=True)[:most_frequent_examples]
            return counts

        rt = round_trips(sentences, false_examples = 0)
        tc = count_tokens(tokenized_sents, most_frequent_examples=0)
                
        def get_token_count(tc, token):
            count = tc.dict[vocab[token]] if token in vocab and vocab[token] in tc.dict else 0
            return f'{count} ({count / tc.all * 100:.2f}%)'
        
        def get_overlaps():
            def pars_tokens(type, t):
                x=5
                parsed_toks = []
                v = t.tokenizer.get_vocab()
                if type == native_sentpiece_key:
                    parsed_toks = list(v.keys())
                else:
                    tokens = list(v.keys())
                    for token in tokens:
                        decoded = t.tokenizer.decode(t.tokenizer.convert_tokens_to_ids(token))
                        if type == byte_level_bpe_key:
                            decoded = f'▁{decoded[1:]}' if decoded.startswith(' ') else decoded
                            parsed_toks.append(decoded)
                        elif type == wordpiece_key:
                            decoded = decoded[2:] if decoded.startswith('##') else f'▁{decoded}'
                            parsed_toks.append(decoded)
                # print('\n', t.name, type, '\n', list(v.keys())[:x], '\n', parsed_toks[:x])
                return set(parsed_toks)

            res = {
                native_sentpiece_key: 0,
                byte_level_bpe_key: 0,
                wordpiece_key: 0,
            }
            for key in overlap_map:
                if t.name.startswith(key):
                    tokens = pars_tokens(key, t)
                    for over_key in overlap_map[key]:
                        over_t_name = t.name.replace(key, over_key)
                        for t_2 in tokenizers:
                            if t_2.name == over_t_name:
                                tokens_2 = pars_tokens(over_key, t_2)
                                over = len(tokens.intersection(tokens_2)) / len(tokens) * 100
                                print('\n', t.name, t_2.name, '\n', list(tokens.intersection(tokens_2))[:100])
                                res[over_key] = f'{over:.2f}'
            return res
        over_res = get_overlaps()

        def count_georgian_tokens(t):
            # Define a regex pattern for Georgian letters
            georgian_pattern = r'[\u10A0-\u10FF]'
            
            if t.name.startswith('byte_level'):
                tokens = [ 
                    t.tokenizer.decode(t.tokenizer.convert_tokens_to_ids(token)) 
                    for token in list(t.tokenizer.get_vocab().keys())
                ]
            else:
                tokens = list(t.tokenizer.get_vocab().keys())
                
            georgian_matches = sum([1 for token in tokens if re.search(georgian_pattern, token)])

            # Return the count of unique Georgian characters found
            return georgian_matches
        size = len(vocab)
        size_geo = count_georgian_tokens(t)
        size_geo_perc = size_geo / size * 100
        # print(size, size_geo, size_geo_perc)

        result = {
            'model':                t.name,
            'type':                 '',
            'size':                 size,
            'size_geo':             f"{size_geo} ({size_geo_perc:.2f}%)",
            'splits':               f'{splits_per_word(sentences):.2f}',
            'over_sp':              f'{over_res[native_sentpiece_key]}%',
            'over_bpe':             f'{over_res[byte_level_bpe_key]}%',
            'over_wp':              f'{over_res[wordpiece_key]}%',
            'mean_len':             f'{token_mean_length(sentences):.2f}',
            'true_round-trips':     f"{rt.len.true}/{rt.len.all} ({rt.perc.true:.2f}%)",
            'all':                  tc.all,
            'unique':               f"{tc.unique} ({tc.unique_perc:.2f}%)",
            'unk':     get_token_count(tc, t.tokenizer.unk_token),
            'pad':     get_token_count(tc, t.tokenizer.pad_token),
            'bos':     get_token_count(tc, t.tokenizer.bos_token),
            'eos':     get_token_count(tc, t.tokenizer.eos_token),
            'cls':     get_token_count(tc, t.tokenizer.cls_token),
            'sep':     get_token_count(tc, t.tokenizer.sep_token),
        }
        
        results.append(result)
        print(common.json_dumps(result))

        if rt.false_examples:
            print('False round-trips:')
            for original, decoded in rt.false_examples:
                print(f"        {original}\n        {decoded}\n")

        if tc.most_frequents:
            print('Most frequent Tokens:')
            i = 0
            for id, count in tc.most_frequents:
                i += 1
                print(f"        {i}.    {count}     - {id}: '{vocab_id_to_token[id]}'")


    df = pd.DataFrame(results)
    df.to_csv(f'{TOKENIZER.stor_path}/comparison_results/ps_ds_{ds_name}.csv', index=False)


    # Tavs da bolo tokens saerTod ar amatebs
    # da unk tokeni rcheba sentenc pieceis da ara shesabamisi modelis
    # მორფოლოგიური ენების სუბვორდ ტოკენაიზერების თტეშჰოლდი