import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import os
from tqdm import tqdm
from pathlib import Path
from itertools import islice
from types import SimpleNamespace
from datasketch import MinHash, MinHashLSH
import nlpka.datasets.storage.raw as raw
from nlpka.tools.fb.lid import FB_LID
from nlpka.tokenizers.tokenizer import TOKENIZER
    
class CLEANER:

    lid = FB_LID()
    raw_path = common.get_module_location(raw)

    def __init__(self, config):
        self.config = config
        self.text_rule = config.rules.text
        self.word_rule = config.rules.word
        self.save_rule = config.rules.save
        self._set_paths()

    def _set_paths(self):
        self.corpus_dir = os.path.join(self.raw_path, self.config.corpus.dir)
        self.raw_corpus_path = os.path.join(self.corpus_dir, self.config.corpus.name)

        sent_tok_or_txt = self.save_rule.write_sents if self.save_rule.write_sents else 'text' 
        not_geo_acc = f'_{self.text_rule.remove.not_geo.accuracy}' if self.text_rule.run and self.text_rule.remove.not_geo else ''
        dedup = '_exact' if self.text_rule.run and self.text_rule.remove.exact_dupl else ''
        dedup = '_near' if self.word_rule.run and self.word_rule.remove.near_dupl else dedup
        read_limit = f'_{self.config.corpus.limit}' if self.config.corpus.limit else ''

        self.clean_corpus_path = f'{self.corpus_dir}/{sent_tok_or_txt}{not_geo_acc}{dedup}{read_limit}.txt'
        self.clean_corpus_name = '/'.join(self.clean_corpus_path.split('/')[-2:])

        print('Raw Corpus Path: ', self.raw_corpus_path)

    def _setup_counter(self):
        self.count = SimpleNamespace()
        self.count.texts = SimpleNamespace()
        self.count.texts.all = 0
        self.count.texts.clean = 0
        self.count.texts.removed = 0
        self.count.texts.short = 0
        self.count.texts.exact_dupl = 0
        self.count.texts.not_geo = 0
        self.count.texts.near_dupl = 0
        self.count.sents = 0
        self.count.words = 0

    def _print_counter(self):
        count = self.count
        def percent(x): return round(x/(count.texts.all/100))
        print()
        print('Name: ', self.clean_corpus_name)
        print('Words: ', count.words)
        print('Sents: ', count.sents)
        print('Texts: ')
        for k, v in common.simple_nsp_to_dict(count.texts).items():
            print(f'    {k}: {v} (~{percent(v)}%)')
        check_counter = count.texts.all == count.texts.clean + count.texts.short + count.texts.exact_dupl + count.texts.not_geo + count.texts.near_dupl
        print('Check Counter: ', check_counter)
        print()

    def run(self):
        '''
        Clean the Corpus:
            * Run Text Level Rules
            * Run Word Level Rules
            * Run Save Level Rules
        '''
        self._setup_counter()

        self._save_level_rules(
            self._word_level_rules(
                self._text_level_rules()
            )
        )
    
    def _text_level_rules(self):
        '''
        Run Text Level Rules:
            * Remove short texts
            * Remove not Georgian texts with FB LID
            * Remove exact duplicate texts
        '''
        texts = []
        if self.text_rule.run:
            print('Reading texts...')
            if self.text_rule.min_len:
                print('Text Level Rules: Removing short texts...')
            if self.text_rule.remove.exact_dupl:
                print('Text Level Rules: Removeing exact duplicates...')
                texts = set()
                
            # Read texts from the file
            read_limit = self.config.corpus.limit if self.config.corpus.limit else common.file_len(self.raw_corpus_path)
            with open(self.raw_corpus_path, 'r', encoding='utf-8') as file:
                for text in tqdm(file, total=read_limit):
                    if read_limit <= self.count.texts.all: 
                        break
                    self.count.texts.all += 1
                    # Remove (skip) short texts
                    if self.text_rule.min_len and self.text_rule.min_len > len(text):
                        self.count.texts.short += 1
                        continue
                    # Remove newline char from the end of the text
                    if self.text_rule.remove.last_newline and text.endswith('\n'): 
                        text = text[:-1]
                    # Remove exact duplicates
                    if self.text_rule.remove.exact_dupl:
                        texts.add(text)
                    else:
                        texts.append(text)

            self.count.texts.exact_dupl = self.count.texts.all - (self.count.texts.short + len(texts))

            if self.text_rule.remove.not_geo:
                print('Text Level Rules: Removing not Georgian texts...')
                texts_ka = self._remove_not_georgians(texts)
                self.count.texts.not_geo += len(texts) - len(texts_ka)
                texts = texts_ka

        return texts

    def _word_level_rules(self, texts: set):
        '''
        Run Word Level Rules:
            * Tokenize texts into words
            * Remove near duplicate texts by comparing Jaccard Similarity of word token MinHashes
        '''
        if self.word_rule.run and self.word_rule.tokenizer and self.word_rule.remove.near_dupl:
            if not self.count.texts.all:
                print('Reading texts...')
            print('Word Level Rules: Tokenizing texts into words...')
            print('Word Level Rules: Removing near duplicate...')
            
            minhashes = {}
            lsh_conf = self.word_rule.remove.near_dupl.lsh
            lsh = MinHashLSH(threshold=lsh_conf.threshold, num_perm=lsh_conf.num_perm)

            def insert_minhesh_into_lsh(key, text):
                minhesh = MinHash(num_perm=lsh_conf.num_perm)
                tokens = TOKENIZER.tokenize_words(text, self.word_rule.tokenizer)
                self.count.words += len(tokens)
                for token in tokens:
                    # Create MinHash
                    minhesh.update(token.encode('utf8'))
                minhashes[key] = minhesh
                # Insert MinHash into LSH
                lsh.insert(key, minhesh)

            print(' Create MinHeashes...')
            if self.text_rule.run:
                for i, text in tqdm(enumerate(texts), total=len(texts)):
                    insert_minhesh_into_lsh(i, text)
            else:
                read_limit = self.config.corpus.limit if self.config.corpus.limit else common.file_len(self.raw_corpus_path)
                with open(self.raw_corpus_path, 'r', encoding='utf-8') as file:
                    for text in tqdm(file, total=read_limit):
                        if read_limit <= self.count.texts.all: 
                            break
                        self.count.texts.all += 1
                        insert_minhesh_into_lsh(i, text)

            print(' Query duplicate keys...')
            dup_keys = set()
            for key, m in tqdm(minhashes.items()):
                if key not in dup_keys:
                    # Query to find duplicate keys
                    q_dup_keys = lsh.query(m)
                    # if lsh_conf.print and len(q_dup_keys)>1:
                    #     print(len(q_dup_keys))
                    #     print([minhashes[k][1] for k in q_dup_keys])
                    #     print('---')
                    q_dup_keys.remove(key)
                    dup_keys.update(q_dup_keys)
            del minhashes

            print(' Removing duplicate keys...')
            # texts = [minhashes[i][1] for i in minhashes if i not in dup_keys]
            if self.text_rule.run:
                for i in range(len(texts), 0, -1):
                    d = dup_keys[i-1]
                    del texts[d]
            else:
                i = -1
                texts = []
                with open(self.raw_corpus_path, 'r', encoding='utf-8') as file:
                    for text in tqdm(file, total=read_limit):
                        i += 1
                        if read_limit <= i: 
                            break
                        if i in dup_keys: 
                            continue
                        texts.append(text)

            self.count.texts.near_dupl = len(dup_keys)

        return texts
    
    def _save_level_rules(self, texts: set):
        '''
        Run Save Level Rules:
            * Sort texrs by length
            * Tokenize texts into sentences
        '''

        if not self.text_rule.run and not self.word_rule.run:
            print('Reading texts...')
            texts = []
            read_limit = self.config.corpus.limit if self.config.corpus.limit else common.file_len(self.raw_corpus_path)
            with open(self.raw_corpus_path, 'r', encoding='utf-8') as file:
                for text in tqdm(file, total=read_limit):
                    if read_limit <= self.count.texts.all: break
                    self.count.texts.all += 1
                    texts.append(text)

        self.count.texts.clean = len(texts)
        self.count.texts.removed = self.count.texts.all - self.count.texts.clean

        if self.save_rule.sort_by_len:
            print('Save Level Rules: Sorting texts by length...')
            texts = sorted(texts, key=len)

        if self.save_rule.write_sents:
            print('Save Level Rules: Tokenizing texts into sentences...')
            texts = self._sentence_tokenize(texts)

        self._print_counter()

        self._save(texts, self.clean_corpus_path)
    
    def _remove_not_georgians(self, texts: set):
        '''
        Text Level Rules: Remove not Georgian texts
        '''
        not_geo = self.text_rule.remove.not_geo
        texts_iterator = iter(texts)
        texts_ka = []
        with tqdm(total=len(texts)) as pbar:
            while True:
                texts_batch = list(islice(texts_iterator, not_geo.batch_size))
                if not texts_batch: break
                texts_batch_ka = self.lid.predict_ka(texts_batch, not_geo.accuracy)
                texts_ka.extend(texts_batch_ka)
                pbar.update(not_geo.batch_size)
        return texts_ka

    def _sentence_tokenize(self, texts: set):
        '''
        Tokenize texts into sentences
        '''
        sentences = []
        for text in tqdm(texts, total=len(texts)):
            sents_batch = TOKENIZER.tokenize_sentences(text, method=self.save_rule.write_sents)
            self.count.sents += len(sents_batch)
            sentences.extend(sents_batch)
        return sentences
    
    def _save(self, corpus, path):
        print('Writing clean corpus into the file...')
        print('Clean Corpus Path: ', self.clean_corpus_path)
        with open(path, 'w', encoding='utf-8') as f:
            for s in tqdm(corpus):
                f.write(s + '\n')

    # Estimated Jaccard Similarity (MinHash)
    @staticmethod
    def estimated_jaccard_similarity(token_list_1, token_list_2, num_perm=128):
        m1, m2 = MinHash(num_perm=num_perm), MinHash(num_perm=num_perm)
        for t in token_list_1: m1.update(t.encode('utf8'))
        for t in token_list_2: m2.update(t.encode('utf8'))
        return m1.jaccard(m2)
    
    # Actual Jaccard Similarity
    @staticmethod
    def actual_jaccard_similarity(token_list_1, token_list_2):
        s1, s2 = set(token_list_1), set(token_list_2)
        return float(len(s1.intersection(s2)))/float(len(s1.union(s2)))

# Name:  all/text_0.99_exact.txt
# Words:  0
# Sents:  0
# Texts: 
#     all: 13802554 (~100%)
#     clean: 11831064 (~86%)
#     removed: 1971490 (~14%)
#     short: 918213 (~7%)
#     exact_dupl: 0 (~0%)
#     not_geo: 1053277 (~8%)
#     near_dupl: 0 (~0%)
# Check Counts:  True

# Name:  all/text_near.txt
# Words:  1,507,098,935
# Sents:  0
# Texts: 
#     all: 11831064 (~100%)
#     clean: 11,027,479 (~93%)
#     removed: 803585 (~7%)
#     short: 0 (~0%)
#     exact_dupl: 0 (~0%)
#     not_geo: 0 (~0%)
#     near_dupl: 803585 (~7%)
# Check Counts:  True

# Name:  high_quality/text_0.99_exact.txt
# Words:  0
# Sents:  0
# Texts: 
#     all: 5475262 (~100%)
#     clean: 5227677 (~95%)
#     removed: 247585 (~5%)
#     short: 63234 (~1%)
#     exact_dupl: 0 (~0%)
#     not_geo: 184351 (~3%)
#     near_dupl: 0 (~0%)
# Check Counts:  True
    
# Name:  high_quality/text_near.txt
# Words:  453,472,207
# Sents:  0
# Texts: 
#     all: 5,227,677 (~100%)
#     clean: 4,898,086 (~94%)
#     removed: 329591 (~6%)
#     short: 0 (~0%)
#     exact_dupl: 0 (~0%)
#     not_geo: 0 (~0%)
#     near_dupl: 329591 (~6%)
# Check Counts:  True

