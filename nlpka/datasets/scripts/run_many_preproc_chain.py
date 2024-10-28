if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.configs.config import CONFIG
    from nlpka.tools.enums import ConfigTypeSE, PretSourceSE, TokTypeSE, TokAlgSE, ModelArchSE

    # Parse Config Name Argument
    config_name = common.parse_script_args()

    from nlpka.datasets.scripts.run_preproc_chain import run_preprocess_chain
    def adapt_and_run(config, tok_source, tok_name, tok_type, tok_alg = None):
        # Adapt Tokenizer Configuration
        config.tokenizer.name = tok_name
        config.tokenizer.type = tok_type
        config.tokenizer.source = tok_source
        config.tokenizer.algorithm = tok_alg
        run_preprocess_chain(config)

    # # Run Preprocess Chain For All Huggingface Tokenizers
    # # 
    # for tok_name, tok_type, tok_alg in zip(
    #     [ 
    #         # 'bert-base-multilingual-cased', 
    #         # 'bert-base-multilingual-uncased', 
    #         # 'jnz/electra-ka', 
    #         'xlm-roberta-base', 
    #         # 'google/mt5-base'
    #     ],
    #     [
    #         # TokTypeSE.WORDPIECE,
    #         # TokTypeSE.WORDPIECE,
    #         # TokTypeSE.WORDPIECE,
    #         TokTypeSE.HUGGINGFACE_SENTPIECE,
    #         # TokTypeSE.HUGGINGFACE_SENTPIECE,
    #     ],
    #     [
    #         # None,
    #         # None,
    #         # None,
    #         TokAlgSE.UNIGRAM,
    #         # TokAlgSE.UNIGRAM,
    #     ]
    # ):
    #     config = CONFIG.load(config_name, ConfigTypeSE.DATASET)
    #     adapt_and_run(config, PretSourceSE.HUGGINGFACE, tok_name, tok_type, tok_alg)

    # Run Preprocess Chain For All Local Tokenizers
    # 
    for tok_vocab_size in [ 64 ]: #[ 15, 25, 5, 20, 10, 18, 12, 16, 14 ]:
        for tok_ds in [ 'all' ]: # None, 'all', 'high_quality' 
            for ds_dirs in [ 'all' ]:
                for tok_type, tok_alg, model_arch in zip(
                    [ 
                        TokTypeSE.WORDPIECE, 
                        TokTypeSE.BYTE_LEVEL_BPE, 
                        TokTypeSE.NATIVE_SENTPIECE 
                    ],
                    [ 
                        None, 
                        None, 
                        TokAlgSE.UNIGRAM 
                    ],
                    [ 
                        ModelArchSE.ELECTRA, 
                        ModelArchSE.ROBERTA, 
                        ModelArchSE.XLNET 
                    ],
                ):
                    config = CONFIG.load(config_name, ConfigTypeSE.DATASET)
                    config.ds.dirs = ds_dirs
                    config.model.architecture = model_arch
                    tok_name = f'{tok_ds}_{tok_vocab_size}k/{config.model.architecture}'
                    adapt_and_run(config, PretSourceSE.LOCAL, tok_name, tok_type, tok_alg)
 