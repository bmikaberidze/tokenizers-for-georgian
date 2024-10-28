if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)
    
    from nlpka.tools.enums import ConfigTypeSE, TokTypeSE
    from nlpka.tokenizers.tokenizer import TOKENIZER
    from nlpka.configs.config import CONFIG
    
    # Parse Config Name Argument
    config_name = common.parse_script_args()
   
    # Load Configuration
    config = CONFIG.load(config_name, ConfigTypeSE.TOKENIZER)

    # Configure Tokenizer
    tokenizer = TOKENIZER(config)

    # Train Tokenizer
    tokenizer.save_lm_adapted_native_sentpieces()