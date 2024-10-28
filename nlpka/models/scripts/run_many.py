if __name__ == '__main__':

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.configs.config import CONFIG
    from nlpka.tools.enums import ConfigTypeSE, ModelArchSE, SubWordTokTypeSE, TokAlgSE
    from nlpka.models.scripts.train_on_short_long import train_on_short_long
    from nlpka.models.scripts.run import run

    # Parse Config Name Argument
    # config_name = common.parse_config_name()
    config_name = 'bert/train/mlm'

    # for architecture, source, name, checkpoint, db_dir in zip(
    #     [ModelArchSE.BERT]*4,
    #     ['local']*4,
    #     [
    #         '20240522022231_65_88_high_quality|text_near|subset|0.2|text_near|kast_concat_16|native_sentpiece|unigram|all_16k|bert|short|splits',
    #         '20240522153034_65_88_high_quality|text_near|subset|0.2|text_near|kast_concat_32|native_sentpiece|unigram|all_16k|bert|short|splits',
    #         '20240524111513_65_88_high_quality|text_near|subset|0.2|text_near|kast_concat_null|native_sentpiece|unigram|all_16k|bert|short|splits',
    #     ],
    #     [
    #         316020,
    #         322141,
    #         953088,

    #     ],
    #     [
    #         'kast_concat_16',
    #         'kast_concat_32',
    #         'kast_concat_null',

    #     ],
    # ):
        
        # # Load Configuration
        # config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL) # Load Config

        # # setup model config
        # config.model.architecture = architecture
        # config.model.pretrained.name = name
        # config.model.pretrained.source = source
        # config.model.pretrained.checkpoint = checkpoint
        # config.ds.dirs = config.ds.dirs.replace('kast_concat_16', db_dir)

    for tok_type, tok_alg in zip(
        [ 
            # SubWordTokTypeSE.BYTE_LEVEL_BPE, 
            # SubWordTokTypeSE.WORDPIECE, 
            SubWordTokTypeSE.NATIVE_SENTPIECE ],
        [ 
            # None, 
            # None, 
            TokAlgSE.UNIGRAM ],
    ):
        for tok_vocab_size in [ 64 ]: 
            for tok_ds in [ 'all' ]: # [ 'all', 'high_quality' ]
                
                # Load Configuration
                config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL) # Load Config

                # setup tokenization config
                old_tok_dirs = f'native_sentpiece/unigram/'
                old_tok_name = config.tokenizer.name
                new_tok_dirs = f'{tok_type}/{tok_alg}/' if tok_type == SubWordTokTypeSE.NATIVE_SENTPIECE else f'{tok_type}/'
                new_tok_name = f'{tok_ds}_{tok_vocab_size}k/{config.model.architecture}'
                config.tokenizer.type = tok_type
                config.tokenizer.algorithm = tok_alg
                config.tokenizer.name = new_tok_name
                config.ds.dirs = config.ds.dirs.replace(f'{old_tok_dirs}{old_tok_name}', f'{new_tok_dirs}{new_tok_name}')

                # print(f'old_tok_name: {old_tok_name}')
                # print(f'new_tok_name: {new_tok_name}')
                # print(f'ds.dirs: {config.ds.dirs}')

                # Run Model
                # run(config)
                train_on_short_long(config)
