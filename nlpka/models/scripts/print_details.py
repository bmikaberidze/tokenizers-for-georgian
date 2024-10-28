if __name__ == '__main__':

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.tools.enums import ConfigTypeSE, DsSplitSE

    from nlpka.tokenizers.tokenizer import TOKENIZER
    from nlpka.datasets.dataset import DATASET
    from nlpka.configs.config import CONFIG
    from nlpka.models.model import MODEL
    
    # Parse Config Name Argument
    config_name = common.parse_script_args()
   
    # Load Configuration
    config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)
    
    # Load Tokenizer
    tokenizer = TOKENIZER.load(config)

    # Load, Split and Preprocess Dataset
    dataset = DATASET(config, tokenizer)

    # Configure Model and Trainer
    m = MODEL(config, tokenizer, dataset)

    if m.embedding_size:
        print()
        print('Appropriate vocabulary size according to language model size:')
        for ratio in range(15, 45, 5):
            print(TOKENIZER.vocab_size_by_lm_size(m.param_size, m.embedding_size, ratio/100), f'(for ratio {ratio}%)')
    
    batches=50 
    samples_per_batch=1
    m.print_batch_examples(DsSplitSE.TRAIN, batches, samples_per_batch)
    m.print_batch_examples(DsSplitSE.VALIDATION, batches, samples_per_batch)

    # bert 8/8/512: 46,968,744 (apropriet vocab_size = 18,350)
    # bert 12/12/768: 105,267,880 (apropriet vocab_size = 27,400)
    # 15%:  20560
    # 20%:  27413
    # 25%:  34266
    # 30%:  41120
    # 35%:  47973
    # 40%:  54827

    # best size:  13000 for wiki bep
    # best size:  12000 for high_quality bep
    # best size:  11000 for high_quality unigram
