import nlpka.tools.common as common
common.info(__file__, __name__, __package__)

import gc
from tqdm import tqdm
from pathlib import Path
from types import SimpleNamespace
import nlpka.datasets.storage as ds_stor
from transformers import PreTrainedTokenizerFast
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from nlpka.tools.enums import DsStateSE, SaveDatasetAsSE, TaskCatSE, DsSplitSE, DsTypeSE, TaskNameSE, PretSourceSE
from nlpka.tokenizers.tokenizer import TOKENIZER

class DATASET:
    
    seed = 42
    stor_path = common.get_module_location(ds_stor)

    keys = SimpleNamespace()
    keys.labels = 'labels'
    keys.length = 'length'
    keys.input_ids = 'input_ids'
    keys.attention_mask = 'attention_mask'
    keys.special_tokens_mask = 'special_tokens_mask'

    # Dataset types map to file extensions: 
    FILE_EXT_MAP = {
        DsTypeSE.CSV: 'csv',
        DsTypeSE.TEXT: 'txt',
        DsTypeSE.JSON: 'json',
    }
    
    def __init__(self, config, tokenizer):

        self._config = config
        self._tokenizer = tokenizer
        
        self._load()
        self._preprocess()

        self._print_counts()

    def _set_paths(self):
        '''
        Set Paths
        '''
        self._dir = f'{self.stor_path}/{self._config.ds.category}/{self._config.ds.dirs}'
        if DsTypeSE.HUGGINGFACE_SAVED == self._config.ds.type:
            self._save_path = f'{self._dir}'
            self._tokenized_path = self._save_path
        else:
            self._save_path = f'{self._dir}/{self._config.ds.name}'
            tok_dirs = ''
            tok_type = self._config.tokenizer.type
            tok_source = self._config.tokenizer.source
            if tok_source == PretSourceSE.LOCAL:
                tok_dirs = tok_type + self._tokenizer.path.split(tok_type)[-1]
            elif tok_source == PretSourceSE.HUGGINGFACE:
                tok_dirs = f'{tok_type}/{self._config.tokenizer.name}' 
            self._tokenized_path = f'{self._save_path}/{tok_dirs}'

    def _load(self):
        '''
        Load Dataset
        '''
        self._set_paths()
        ds_conf = self._config.ds
        if ds_conf.type == DsTypeSE.HUGGINGFACE_SAVED:
            dataset = load_from_disk(self._dir)
            print('Load Dataset From: ', self._dir)
        else:
            data_files = {}
            file_ext = self.FILE_EXT_MAP[ds_conf.type]
            def add_data_file(split):
                ds_key = DsSplitSE.TRAIN if split == DsSplitSE.NONE else split
                ds_suff = '' if split == DsSplitSE.NONE else f'_{split}'
                file_path = f'{self._dir}/{ds_conf.name}{ds_suff}.{file_ext}'
                data_files[ds_key] = file_path
                print('Load Dataset From: ', file_path)
            if not ds_conf.comes_with_splits.train:     add_data_file(DsSplitSE.NONE)    
            else:                                       add_data_file(DsSplitSE.TRAIN)
            if ds_conf.comes_with_splits.test:          add_data_file(DsSplitSE.TEST)
            if ds_conf.comes_with_splits.validation:    add_data_file(DsSplitSE.VALIDATION)
            dataset = load_dataset(ds_conf.type, data_files = data_files)
        self.train      = dataset[DsSplitSE.TRAIN] if DsSplitSE.TRAIN in dataset else None
        self.test       = dataset[DsSplitSE.TEST] if DsSplitSE.TEST in dataset else None
        self.validation = dataset[DsSplitSE.VALIDATION] if DsSplitSE.VALIDATION in dataset else None
        
        # In case of K-Fold Cross-Validation
        if hasattr(ds_conf, 'cross_validation') and ds_conf.type != DsTypeSE.HUGGINGFACE_SAVED:
            folds = ds_conf.cross_validation.folds
            step = int(100 // folds)
            train_df = { 'train': data_files[DsSplitSE.TRAIN] }
            self.train_folds = load_dataset(ds_conf.type, data_files = train_df, split=[f"train[:{k}%]+train[{k+step}%:]" for k in range(0, 100, step)])
            if not ds_conf.cross_validation.iterate_test_split:
                self.validation_folds = load_dataset(ds_conf.type, data_files = train_df, split=[f"train[{k}%:{k+step}%]" for k in range(0, 100, step)])
            else:
                half_step = int(step / 2)
                self.validation_folds = load_dataset(ds_conf.type, data_files = train_df, split=[f"train[{k}%:{k+half_step}%]" for k in range(0, 100, step)])
                self.test_folds = load_dataset(ds_conf.type, data_files = train_df, split=[f"train[{k+half_step}%:{k+step}%]" for k in range(0, 100, step)])


    def _preprocess(self):
        '''
        Preprocess Dataset
        '''
        if self._config.ds.preproc_rules: 
            self._subset()
            self._tokenize()
            self._split_by_tokens_len()
            self._split_train_val_test()

    def _subset(self):
        '''
        Subset Dataset and Use Only X% Of It
        '''
        subset_rules = getattr(self._config.ds.preproc_rules, 'subset', None)
        if subset_rules and subset_rules.run and 0 < subset_rules.use < 1:
            print('Subset Dataset...')
            def subset(set):
                subset = None
                if set:
                    samples = int(len(set) * subset_rules.use)
                    subset = set.shuffle(seed=self.seed).select(range(samples))
                    print(f'Use {samples} samples from {len(set)} ({subset_rules.use * 100}%)')
                return subset
            
            self.train = subset(self.train)
            self.test = subset(self.test)
            self.validation = subset(self.validation)

            if subset_rules.save_as:
                self._save_as_txt(f'{DsStateSE.SUBSET}/{subset_rules.use}')
    
    def _split_train_val_test(self):
        '''
        Split Dataset Into Train, Test, and Validations Sets
        '''
        split_conf = getattr(self._config.ds.preproc_rules, 'split', None)
        if split_conf and split_conf.run and (split_conf.test or split_conf.validation):
            print('Split Dataset Into Sets...')
            if split_conf.test:
                split_conf.validation = split_conf.validation / (1 - split_conf.test)
                print(' Separate Test Set...')
                split = self.train.train_test_split(
                    test_size=split_conf.test, 
                    shuffle=split_conf.shuffle, 
                    seed=self.seed
                )
                self.train = split[DsSplitSE.TRAIN]
                self.test = split[DsSplitSE.TEST]
            if split_conf.validation:
                print(' Separate Validation Set...')
                split = self.train.train_test_split(
                    test_size=split_conf.validation, 
                    shuffle=split_conf.shuffle, 
                    seed=self.seed
                )
                self.train = split[DsSplitSE.TRAIN]
                self.validation = split[DsSplitSE.TEST]
           
            # Test Function
            # train = 100
            # test = train * split_conf.test
            # eval = (train - test) * split_conf.eval
            # train -= test + eval
            # print(test, eval, train)
            # exit()

            def check():
                '''
                Check Split Sets VS Configuration 
                '''
                ds_conf = self._config.ds
                split_conf = ds_conf.preproc_rules.split
                must_exist = SimpleNamespace()
                must_exist.train = True # if ds_conf.comes_with_splits.train else False
                must_exist.test = True if ds_conf.comes_with_splits.test or (split_conf and split_conf.test) else False
                must_exist.validation = True if ds_conf.comes_with_splits.validation or (split_conf and split_conf.validation) else False
                exists =  SimpleNamespace()
                exists.train = True if self.train else False
                exists.test = True if self.test else False
                exists.validation = True if self.validation else False
                if must_exist != exists:
                    print('Exists: ', exists)
                    print('Must exist: ', must_exist)
                    raise Exception('DS.check_split - existing datasets mismatch with configuration.')
            check()

            if split_conf.save_as == SaveDatasetAsSE.TXT: 
                self._save_as_txt(DsStateSE.SPLITS)
            elif split_conf.save_as == SaveDatasetAsSE.HUGGINGFACE:
                self._save_as_huggingface(DsStateSE.SPLITS, self.train, self.test, self.validation)

    def _split_by_tokens_len(self):
        '''
        Split Dataset By Tokens Length
        '''
        split_by_tokens_len = getattr(self._config.ds.preproc_rules, 'split_by_tokens_len', None)
        if split_by_tokens_len and split_by_tokens_len.run:
            print('Split Dataset By Tokens Length...')
            length_k = self.keys.length
            split_treshold = split_by_tokens_len.treshold
            def split(dataset):
                print(f'Filter {DsStateSE.SHORT} samples...')
                short_samples_ds = dataset.filter(lambda sample: sample[length_k] <= split_treshold)
                print(f'Filter {DsStateSE.LONG} samples...')
                long_samples_ds = dataset.filter(lambda sample: sample[length_k] > split_treshold)
                del dataset; gc.collect()
                return short_samples_ds, long_samples_ds
            if self.train: self.train_short, self.train_long = split(self.train)
            if self.test: self.test_short, self.test_long = split(self.test)
            if self.validation: self.validation_short, self.validation_long = split(self.validation)
            if split_by_tokens_len.save_as:
                self._save_as_huggingface(
                    DsStateSE.SHORT, 
                    self.train_short, 
                    self.test_short if self.test else None, 
                    self.validation_short if self.validation else None
                )
                self._save_as_huggingface(
                    DsStateSE.LONG, 
                    self.train_long, 
                    self.test_long if self.test else None, 
                    self.validation_long if self.validation else None
                )

    def _tokenize(self):
        '''
        Preprocess Dataset for LM Training or Finetuning
        '''
        tokenize = getattr(self._config.ds.preproc_rules, 'tokenize', None)
        if tokenize and tokenize.run:

            def tokenized(dataset):
                return all(key in dataset.features for key in [self.keys.input_ids, self.keys.attention_mask])

            if self.train and not tokenized(self.train): self.train = self._run_tokenization_rules(DsSplitSE.TRAIN, self.train)
            if self.test and not tokenized(self.test): self.test = self._run_tokenization_rules(DsSplitSE.TEST, self.test)
            if self.validation and not tokenized(self.validation): self.validation = self._run_tokenization_rules(DsSplitSE.VALIDATION, self.validation)

            if hasattr(self, 'train_folds'):
                for idx, fold in enumerate(self.train_folds):
                    if not tokenized(fold): self.train_folds[idx] = self._run_tokenization_rules(DsSplitSE.TRAIN, fold)
                for idx, fold in enumerate(self.validation_folds):
                    if not tokenized(fold): self.validation_folds[idx] = self._run_tokenization_rules(DsSplitSE.VALIDATION, fold)
                if hasattr(self, 'test_folds'):
                    for idx, fold in enumerate(self.test_folds):
                        if not tokenized(fold): self.test_folds[idx] = self._run_tokenization_rules(DsSplitSE.TEST, fold)

            if tokenize.save_as:
                self._save_as_huggingface('', self.train, self.test, self.validation)

            def prin(dataset, num=10):
                '''
                Print Preprocessed Dataset
                '''
                print('Printing Preprocessed Dataset...')
                text_key = self._config.ds.input.key
                for i in range(0, len(dataset[text_key])): 
                    text = dataset[text_key][i]
                    mask = dataset[self.keys.attention_mask][i]
                    ids = dataset[self.keys.input_ids][i]
                    print(len(text), text)
                    print(len(mask), mask)
                    print(len(ids), ids)
                    if self._get_labels_key():
                        labels = dataset[self._get_labels_key()][i]
                        print(len(labels), labels)
                    print('---')
                    if i == num: break
            # prin()
    
    def _run_tokenization_rules(self, split_name, dataset):
        '''
        Run Pre Tokenization, Tokenization, and Post Tokenization Rules
        '''
        print(f'Run Tokenization Rules for {split_name} set...')
        
        preproc_rules = self._config.ds.preproc_rules
        tokenize = preproc_rules.tokenize
        pre_tok_rules = tokenize.pre_rules
        tok_rules = tokenize.rules
        post_tok_rules = tokenize.post_rules

        # #
        # PRE TOKENIZE STAGE ======================================================================
        # 
        # 
        # Set tokenizer.return_length flag according to other rules
        split_by_tokens_len = getattr(preproc_rules, 'split_by_tokens_len', None)
        if split_by_tokens_len and split_by_tokens_len.run:
            tok_rules.return_length = True
        elif post_tok_rules.sort_by_len:
            tok_rules.return_length = True
        # 
        # Set Huggingface standard label key
        if pre_tok_rules.label.standardize_key:
            dataset = dataset.rename_column(self._config.ds.label.key, self.keys.labels)
        # 
        # Convert label names into indexes
        if pre_tok_rules.label.name_to_id: 
            dataset = self._label_names_to_ids(dataset)
        # 
        # Split to Sentences
        if pre_tok_rules.split_sentences:
            print('Split Texts Into Sentences...')
            dataset = self._split_samples_into_sents(dataset)
        
        # #
        # TOKENIZE STAGE ==========================================================================
        #
        # 
        # Tokenize and add EOS Tokens in case of concatenating samples
        def _tokenize_batch(samples_batch):
            '''
            Tokenize Batch
            '''
            texts = samples_batch[self._config.ds.input.key]
            
            # 
            # Add EOS Tokens in the end of each TEXT in case of "concatenate samples" rule
            # (If EOS Tokens are not already added while splitting texts into sentences)
            if post_tok_rules.concat_samples and not pre_tok_rules.split_sentences:
                texts = self._add_eos_token(texts)
            # 
            # Tokenize
            encoded = self._tokenizer(texts, **vars(tok_rules))
            # 
            # Expand each word Label to according Tokens in case of Token Classification
            if tok_rules.is_split_into_words:
                encoded = self._expand_labels_to_tokens(samples_batch, encoded)
            # 
            return encoded
        
        encoded = dataset.map(lambda batch: _tokenize_batch(batch), batched=True)
        # 
        # Delete dataset and collect garbage to free memory
        del dataset; gc.collect()
        
        # #
        # POST TOKENIZE STAGE =====================================================================
        #
        # 
        # Concatenate samples
        if post_tok_rules.concat_samples:
            print('Concatenat Samples...')
            encoded = self._concatenate_samples(encoded)
        # 
        # Sort dataset by samples tokens length
        if post_tok_rules.sort_by_len:
            print('Sort Dataset By Tokens Length...')
            encoded = encoded.sort(self.keys.length)

        # 
        # print(encoded)
        return encoded
    
    def _get_labels_key(self):
        '''
        Get Labels Key
        '''
        def ds_label_key(): return self._config.ds.label.key if self._config.ds.label else None
        try:
            if self._config.ds.preproc_rules.tokenize.pre_rules.label.standardize_key:
                return self.keys.labels
            else:
                return ds_label_key()
        except:
            return ds_label_key()
    
    def _add_eos_token(self, texts):
        '''
        Add the EOS token in the end of each text
        '''
        eos_token = self._tokenizer.eos_token or self._tokenizer.sep_token
        if type(texts) == str: 
            return texts + eos_token

        return [ text + eos_token for text in texts ]

    def _split_samples_into_sents(self, dataset):
        '''
        Tokenize Texts As Sentences
        '''
        input_k = self._config.ds.input.key
        texts = dataset[input_k]
        tokenize = self._config.ds.preproc_rules.tokenize
        sentence_tokenizer = tokenize.pre_rules.split_sentences
        concat_samples = tokenize.post_rules.concat_samples
        sents_dataset = { input_k: [] }
        # Tokenize Texts As Sentences
        for text in tqdm(texts, total=len(texts)):
            sentences = TOKENIZER.tokenize_sentences(text, sentence_tokenizer)
            # print(text)
            # print(sentences)
            
            # If you are going to concatenate samples
            # Add EOS Tokens only at the end of the last sentence
            if concat_samples and len(sentences): 
                sentences[-1] = self._add_eos_token(sentences[-1])
            sents_dataset[input_k].extend(sentences)
        return Dataset.from_dict(sents_dataset)
    
    def _expand_labels_to_tokens(self, samples_batch, encoded):
        '''
        Expand each word Label to according Tokens in case of Token Classification
        '''
        # print('Expand each word Label to according Tokens in case of Token Classification')
        expanded_labels = []
        for batch_index in range(0, len(encoded[self.keys.input_ids])):
            token_labels = []
            try: # To which word belongss each token
                word_ids = encoded.word_ids(batch_index=batch_index)
            except ValueError or AttributeError:
                word_ids = self._custom_word_ids(samples_batch, encoded, batch_index)
            word_labels = samples_batch[self._get_labels_key()][batch_index]
            for wid in word_ids:
                label = self._config.ds.label.pad_id if wid is None else word_labels[wid]
                token_labels.append(label)
            expanded_labels.append(token_labels)
        encoded[self.keys.labels] = expanded_labels
        # p = 0
        # print(encoded.word_ids(batch_index=p))
        # print(encoded[self.keys.input_ids][p])
        # print(encoded[self.keys.attention_mask][p])
        # print(expanded_labels[0])
        # exit()
        return encoded

    def _custom_word_ids(self, samples_batch, encoded, batch_index):
        word_start = 1 if self._config.ds.preproc_rules.tokenize.rules.add_special_tokens else 0
        word_ids = [ None ] * len(encoded[self.keys.input_ids][batch_index])
        custom_input_ids = []
        words = samples_batch[self._config.ds.input.key][batch_index]
        for i, word in enumerate(words):
            word_input_ids = self._tokenizer.encode(word, add_special_tokens=False)
            custom_input_ids.extend(word_input_ids)
            for j in range(word_start, word_start + len(word_input_ids)):
                word_ids[j] = i 
            word_start += len(word_input_ids)
        input_ids = encoded[self.keys.input_ids][batch_index]
        if not common.is_sublist(custom_input_ids, input_ids):
            print('input_ids:', input_ids)
            print('custom_input_ids:', custom_input_ids)
            raise Exception('In custom word ids function Input IDs does not match with custom input IDs!')
        return word_ids

    def _concatenate_samples(self, dataset):
        '''
        Concatenate samples to 
        Maximize the use of the allowed input sequence length
        '''
        tokenize = self._config.ds.preproc_rules.tokenize
        rules = tokenize.rules
        concat_rules = tokenize.post_rules.concat_samples
        min_len_multi = concat_rules.min_len_multiplier
        min_len = concat_rules.min_len
        
        input_k = self._config.ds.input.key
        length_k = self.keys.length
        input_ids_k = self.keys.input_ids
        attention_mask_k = self.keys.attention_mask
        special_tokens_mask_k = self.keys.special_tokens_mask
        conc_dataset = {
            # input_k: [],
            input_ids_k: [], 
            attention_mask_k: [], 
        }
        if rules.return_length: conc_dataset[length_k] = []
        if rules.return_special_tokens_mask: conc_dataset[special_tokens_mask_k] = []

        # Adjust a sample's length to a multiple of a minimum length
        def get_conc_min_len(sample):
            sample_len = len(sample[input_ids_k])
            calc_len = min_len_multi * (sample_len - (sample_len % min_len))
            return max(min_len, calc_len)

        def conc_sample_padd(sample):
            padd_len = rules.max_length - len(sample[input_ids_k])
            sample[attention_mask_k] += padd_len * [0]
            sample[input_ids_k] += padd_len * [self._tokenizer.pad_token_id]
            return sample
        
        def conc_dataset_add(sample):
            eos_id = self._tokenizer.eos_token_id
            if sample[input_ids_k][-2] == sample[input_ids_k][-1] == eos_id: 
                for k in conc_dataset.keys():
                    if k == input_k:
                        pass
                    elif k == length_k:
                        sample[k] -= 1
                    elif k == special_tokens_mask_k:
                        sample[k] = sample[k][:-2] + [eos_id]
                    else:
                        sample[k] = sample[k][:-1]
            if concat_rules.padd:
                sample = conc_sample_padd(sample)
            for k in conc_dataset.keys():
                conc_dataset[k].append(sample[k])
        
        conc_sample = dataset[0]
        conc_min_len = get_conc_min_len(conc_sample)
        for curr_sample in tqdm(dataset, total=len(dataset)):
            if conc_sample == curr_sample:
                continue
            conc_len = len(conc_sample[input_ids_k])
            possible_len = len(curr_sample[input_ids_k]) + conc_len
            # print(f'{conc_len} < {conc_min_len} and {possible_len} < {rules.max_length}')
            # if conc_len < min_len or (conc_len < conc_min_len and possible_len < rules.max_length):
            if conc_len < conc_min_len and possible_len < rules.max_length:
                for k in conc_sample.keys():
                    if k == input_k: 
                        conc_sample[k] += ' ' + curr_sample[k]
                    else:
                        if not rules.add_special_tokens:
                            conc_sample[k] += curr_sample[k]
                        else:
                            if k == length_k:
                                conc_sample[k] += curr_sample[k] - 2
                            else:
                                conc_sample[k] = conc_sample[k][:-1] + curr_sample[k][1:]
            else:
                conc_dataset_add(conc_sample)
                conc_sample = curr_sample
                conc_min_len = get_conc_min_len(conc_sample)
        conc_dataset_add(conc_sample)
        return Dataset.from_dict(conc_dataset)
    
    def _label_names_to_ids(self, dataset):
        '''
        Convert Label Names Into Indexes
        '''
        label_names = self._config.ds.label.names
        def _tokenize_batch(samples_batch):
            
            all_labels = samples_batch[self._get_labels_key()]
            for i, word_labels in enumerate(all_labels):

                if self._config.task.category == TaskCatSE.TEXT_CLASSIFICATION:
                    sentence_label_name = word_labels
                    all_labels[i] = label_names.index(sentence_label_name)
                
                elif self._config.task.category == TaskCatSE.TOKEN_CLASSIFICATION:
                    for j, token_label_name in enumerate(word_labels):
                        all_labels[i][j] = label_names.index(token_label_name)

            return samples_batch
        return dataset.map(lambda samples_batch: _tokenize_batch(samples_batch), batched=True)

    def _print_counts(self):
        '''
        Print Dataset Counts
        '''
        def print_counts(dataset, set_name):
            samples_len = len(dataset)
            if self.keys.length in dataset.features:
                total_tokens_len = sum(dataset[self.keys.length])
            elif self.keys.attention_mask in dataset.features:
                total_tokens_len = sum(mask.count(1) for mask in dataset[self.keys.attention_mask])
            else:
                total_tokens_len = 0
            print()
            print('Set: ', set_name)
            print('Samples: ', samples_len)
            print('Tokens: ', total_tokens_len)

        if self.train:
            print_counts(self.train, DsSplitSE.TRAIN)
            train_short_split = f'{DsSplitSE.TRAIN}_{DsStateSE.SHORT}'
            train_long_split = f'{DsSplitSE.TRAIN}_{DsStateSE.LONG}'
            if getattr(self, train_short_split, None): print_counts(self.train_short, train_short_split)
            if getattr(self, train_long_split, None): print_counts(self.train_long, train_long_split)
        if self.test:
            print_counts(self.test, DsSplitSE.TEST)
            test_short_split = f'{DsSplitSE.TEST}_{DsStateSE.SHORT}'
            test_long_split = f'{DsSplitSE.TEST}_{DsStateSE.LONG}'
            if getattr(self, test_short_split, None): print_counts(self.test_short, test_short_split)
            if getattr(self, test_long_split, None): print_counts(self.test_long, test_long_split)
        if self.validation:
            print_counts(self.validation, DsSplitSE.VALIDATION)
            valid_short_split = f'{DsSplitSE.VALIDATION}_{DsStateSE.SHORT}'
            valid_long_split = f'{DsSplitSE.VALIDATION}_{DsStateSE.LONG}'
            if getattr(self, valid_short_split, None): print_counts(self.validation_short, valid_short_split)
            if getattr(self, valid_long_split, None): print_counts(self.validation_long, valid_long_split)

        print()

    def _save_as_txt(self, dirs):
        save_path = f'{self._save_path}/{dirs}'
        print('Save Dataset as TXT: ', save_path)
        Path(save_path).mkdir(parents=True, exist_ok=True)
        def save_split(split, set_name):
            save_file_path = f'{save_path}/{self._config.ds.name}_{set_name}.txt'
            with open(save_file_path, 'w', encoding='utf-8') as f:
                for sample in tqdm(split):
                    f.write(f"{sample[self._config.ds.input.key]}\n")    
        if self.train: save_split(self.train, DsSplitSE.TRAIN)
        if self.test: save_split(self.test, DsSplitSE.TEST)
        if self.validation: save_split(self.validation, DsSplitSE.VALIDATION)

    def _save_as_huggingface(self, state, train_split, test_split=None, validation_split=None):
        '''
        Save as Huggingface Dataset
        '''
        save_path = f'{self._tokenized_path}/{state}'
        Path(save_path).mkdir(parents=True, exist_ok=True)
        print('Save as Huggingface Dataset: ', common.absolute_to_root_relative(save_path))
        def save_tok_counts(set_name, dataset):
            length_k = self.keys.length
            if length_k in dataset.features:
                with open(f'{save_path}/{length_k}s_{set_name}.txt', 'w') as f:
                    for _, l in enumerate(dataset[length_k]):
                        f.write(f"{l}\n")
        dataset = {}
        if train_split:
            train_split = train_split
            dataset[DsSplitSE.TRAIN] = train_split
            save_tok_counts(DsSplitSE.TRAIN, train_split)
        if test_split: 
            test_split = test_split.sort(self.keys.length)
            dataset[DsSplitSE.TEST] = test_split
            save_tok_counts(DsSplitSE.TEST, test_split)
        if validation_split: 
            validation_split = validation_split.sort(self.keys.length)
            dataset[DsSplitSE.VALIDATION] = validation_split
            save_tok_counts(DsSplitSE.VALIDATION, validation_split)
        DatasetDict(dataset).save_to_disk(save_path)
