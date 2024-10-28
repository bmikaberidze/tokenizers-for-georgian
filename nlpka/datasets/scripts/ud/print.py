import conllu

ud_path = "/Users/besom/Documents/Projects/AI/group5_nlp/NLPKAInDocker/nlpka/datasets/storage/raw/ud/ka_glc-ud-test-corrected.conllu"
with open(ud_path, "r", encoding="utf-8") as ud_file:

    ud_sentences = list(conllu.parse_incr(ud_file))
    for ud_sentence in ud_sentences:

        ud_metadata = ud_sentence.metadata
        print(ud_metadata['sent_id'])
        print(ud_metadata['text'])
        print(ud_metadata['translit'])
        print()

        for token in ud_sentence:
            print('id', token['id'])
            print('form', token['form'])
            print('lemma', token['lemma'])
            print('upos', token['upos'])
            print('xpos', token['xpos'])
            print('feats', token['feats'])
            print('head', token['head'])
            print('deprel', token['deprel'])
            print('deps', token['deps'])
            print('misc', token['misc'])
            print()

        print('------------------------------------------------------------------------------------------------------------------')
