if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.tokenizers.tokenizer import TOKENIZER

    model_names = [
        'bert-base-multilingual-uncased',
        'bert-base-multilingual-cased',
        'distilbert-base-multilingual-cased',
        'jnz/electra-ka',
        'xlm-roberta-base',
        'xlm-roberta-large',
        # 'xlm-mlm-17-1280', # Don't includes Georgian!!!
        # 'xlm-mlm-100-1280',
    ]

    local_model_paths = [
        'wordpiece/wiki_kasentok_lid_dedup_1000_5k',
    ]

    tokenizers = TOKENIZER.load_many(model_names, local_model_paths)

    # Print vocabulary size plus the count of Georgian letter containing tokens 
    import re
    contains_ka = r"^.*[ა-ჰ].*$"    
    for t in tokenizers:
        geo_vocab = [ x for x in list(t.tokenizer.vocab.keys()) if re.match(contains_ka, x)]
        print(t.name, len(geo_vocab), len(t.tokenizer.vocab))


    # model_name                            ka_voc_size     voc_size
    #                                     #               #    
    # bert-base-multilingual-uncased        665             105879
    # bert-base-multilingual-cased          703             119547
    # distilbert-base-multilingual-cased    703             119547
    # xlm-roberta-base                      3762            250002
    # xlm-roberta-large                     3762            250002
    # jnz/electra-ka                        58450           62004
    # corpusge|wiki_kasentok_lid_dedup_62k  52985           62000
