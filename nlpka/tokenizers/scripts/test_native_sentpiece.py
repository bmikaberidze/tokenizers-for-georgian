
if(__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)
        
    sentences = [
        "ეს არის სატესტო წინადადება",
        "მე დედაჩემისთვის მინდოდა მეთქვა, რომ მალე მოვალ",
        "ჰიდროელექტროსადგური",
    ]

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()

    import nlpka.tokenizers.storage as sp_stor
    sp_stor_path = common.get_module_location(sp_stor)
    custom_model_dirs = [
        'sentpiece/high_quality_16k',
    ]

    from nlpka.tokenizers.tokenizer import TOKENIZER
    for dir in custom_model_dirs:
        sp.load(f'{sp_stor_path}/{dir}/{TOKENIZER.sentpiece_pref}.model')
        for s in sentences:
            # encoded_text = sp.encode_as_pieces(s)
            encoded_text = sp.encode(s)
            print(encoded_text, dir) 
