if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)
    
    from nlpka.tools.enums import ConfigTypeSE, TokTypeSE
    from nlpka.tokenizers.tokenizer import TOKENIZER
    from nlpka.configs.config import CONFIG
    
    # Parse Config Name Argument

    for type in [ 
        TokTypeSE.WORDPIECE,
        TokTypeSE.BYTE_LEVEL_BPE, 
        TokTypeSE.NATIVE_SENTPIECE, 
    ]:
        # Load Configuration
        config_name = type
        config = CONFIG.load(config_name, ConfigTypeSE.TOKENIZER)

        for vocab_size in [ 64000 ]: # 1000, 8000, 16000, 32000, 64000
            for dirs in [ 'raw/all' ]: # 'corpora/cge', 'raw/all'

                # Set Vocab Size
                config.model.vocab_size = vocab_size

                # Set Corpora Dirs
                config.corpora.dirs = [ dirs ]

                # Configure Tokenizer
                tokenizer = TOKENIZER(config)

                # Train Tokenizer
                tokenizer.train()