if __name__ == '__main__':

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.configs.config import CONFIG
    from nlpka.tools.enums import ConfigTypeSE, TokTypeSE, TokAlgSE, PretSourceSE
    from nlpka.models.scripts.run_short_long import train_on_short_long

    # Parse Config Name Argument
    # config_name = common.parse_script_args()
    config_name = 'bert/train/mlm'

    for tok_name, tok_sourc, tok_type, tok_alg in zip(
        [
            # 'bert-base-multilingual-cased',
            # 'bert-base-multilingual-uncased',
            # 'jnz/electra-ka',
            'xlm-roberta-base',
            'google/mt5-base',
            # 'google/byt5-small',
        ],
        [
            # PretSourceSE.HUGGINGFACE,
            # PretSourceSE.HUGGINGFACE,
            # PretSourceSE.HUGGINGFACE,
            PretSourceSE.HUGGINGFACE,
            PretSourceSE.HUGGINGFACE,
            # PretSourceSE.LOCAL
        ],
        [ 
            # TokTypeSE.WORDPIECE,  
            # TokTypeSE.WORDPIECE, 
            # TokTypeSE.WORDPIECE, 
            TokTypeSE.HUGGINGFACE_SENTPIECE, 
            TokTypeSE.HUGGINGFACE_SENTPIECE, 
            # TokTypeSE.BYTE_LEVEL,
        ],
        [ 
            # None, 
            # None, 
            # None, 
            TokAlgSE.UNIGRAM,
            TokAlgSE.UNIGRAM,
            # None, 
        ],
    ):
        # for tok_vocab_size in [ 8, 16, 32, 64 ]: 
        #     for tok_ds in [ 'all' ]: # [ 'all', 'high_quality' ]
                
                # Load Configuration
                config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)

                # setup tokenization config
                old_tok_dirs = f'native_sentpiece/unigram/'
                old_tok_name = config.tokenizer.name
                tok_dirs = f'{tok_type}/{tok_alg}/' if tok_type == TokTypeSE.NATIVE_SENTPIECE else f'{tok_type}/'
                # tok_name = f'{tok_ds}_{tok_vocab_size}k/{config.model.architecture}'
                
                config.tokenizer.source = tok_sourc
                config.tokenizer.type = tok_type
                config.tokenizer.algorithm = tok_alg
                config.tokenizer.name = tok_name
                config.ds.dirs = config.ds.dirs.replace(f'{old_tok_dirs}{old_tok_name}', f'{tok_dirs}{tok_name}')

                print(f'old_tok_name: {old_tok_name}')
                print(f'tok_name: {tok_name}')
                print(f'ds.dirs: {config.ds.dirs}')

                # Run Model
                train_on_short_long(config)
