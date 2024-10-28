if __name__ == '__main__':

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.configs.config import CONFIG
    from nlpka.tools.enums import ConfigTypeSE, ModelArchSE, TokTypeSE, PretSourceSE
    from nlpka.models.scripts.run import run

    # Parse Config Name Argument
    config_name = common.parse_script_args()

    w = 22
    while w:
        w -= 1
        for architecture, source, time_id, t in zip(
            [ModelArchSE.BERT]*13,
            ['local']*13,
            [
                20240623174300,
                20240605134612, 
                # 20240605134612_20240605082227_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_64k|bert|long|splits
                # '20240605082227_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_64k|bert|short|splits',
                20240605011825, 
                # 20240605011825_20240604205959_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_32k|bert|long|splits
                # '20240604205959_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_32k|bert|short|splits',
                20240604180639, 
                # 20240604180639_20240604091950_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_16k|bert|long|splits
                # '20240604091950_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_16k|bert|short|splits',
                20240604061020, 
                # 20240604061020_20240604024334_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_8k|bert|long|splits
                # '20240604024334_30_88_high_quality|text_near|subset|0.2|text_near|native_sentpiece|unigram|all_8k|bert|short|splits',
                20240604003007, 
                # 20240604003007_20240603190211_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_64k|bert|long|splits
                # '20240603190211_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_64k|bert|short|splits',
                20240603165237, 
                # 20240603165237_20240603122721_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_32k|bert|long|splits
                # '20240603122721_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_32k|bert|short|splits',
                20240603100229, 
                # 20240603100229_20240603061137_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_16k|bert|long|splits
                # '20240603061137_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_16k|bert|short|splits',
                20240603030916, 
                # 20240603030916_20240602234030_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_8k|bert|long|splits
                # '20240602234030_30_88_high_quality|text_near|subset|0.2|text_near|wordpiece|all_8k|bert|short|splits',
                20240602125403, 
                # 20240602125403_20240601011031_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_64k|bert|long|splits
                # '20240601011031_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_64k|bert|short|splits',
                20240531212122, 
                # 20240531212122_20240531150739_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_32k|bert|long|splits
                # '20240531150739_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_32k|bert|short|splits',
                2024053111260, 
                # 20240531112602_20240531053011_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_16k|bert|long|splits
                # '20240531053011_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_16k|bert|short|splits',
                20240531011915,
                # 20240531011915_20240530194959_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_8k|bert|long|splits
                # '20240530194959_30_88_high_quality|text_near|subset|0.2|text_near|byte_level_bpe|all_8k|bert|short|splits',

            ],
            [
                {
                    'source': 'local',
                    'name': 'bert-base-multilingual-cased',
                    'type': 'wordpiece',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_64k',
                    'type': 'native_sentpiece',
                    'algorithm': 'unigram',
                },
                {
                    'source': 'local',
                    'name': 'all_32k',
                    'type': 'native_sentpiece',
                    'algorithm': 'unigram',
                },
                {
                    'source': 'local',
                    'name': 'all_16k',
                    'type': 'native_sentpiece',
                    'algorithm': 'unigram',
                },
                {
                    'source': 'local',
                    'name': 'all_8k',
                    'type': 'native_sentpiece',
                    'algorithm': 'unigram',
                },
                {
                    'source': 'local',
                    'name': 'all_64k',
                    'type': 'wordpiece',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_32k',
                    'type': 'wordpiece',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_16k',
                    'type': 'wordpiece',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_8k',
                    'type': 'wordpiece',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_64k',
                    'type': 'byte_level_bpe',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_32k',
                    'type': 'byte_level_bpe',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_16k',
                    'type': 'byte_level_bpe',
                    'algorithm': None,
                },
                {
                    'source': 'local',
                    'name': 'all_8k',
                    'type': 'byte_level_bpe',
                    'algorithm': None,
                },
            ]
        ):

            #     # Load Configuration
            #     
            config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)

            # setup model config
            config.model.architecture = architecture
            config.model.pretrained.source = source
            config.model.pretrained.name = None
            config.model.pretrained.time_id = time_id
            config.model.pretrained.checkpoint = None

            # setup tokenization config
            old_tok_name = config.tokenizer.name
            old_tok_dirs = f'{config.tokenizer.type}/{config.tokenizer.algorithm}/{old_tok_name}'
            # 
            new_tok_source = t["source"]
            new_tok_type = t["type"]
            new_tok_alg = t["algorithm"]
            new_tok_name = f'{t["name"]}/{config.model.architecture}'
            new_tok_dirs = f'{new_tok_type}/{new_tok_alg}' if new_tok_type == TokTypeSE.NATIVE_SENTPIECE else f'{new_tok_type}'
            new_tok_dirs = f'{new_tok_dirs}/{new_tok_name}'
            # 
            config.tokenizer.source = new_tok_source
            config.tokenizer.type = new_tok_type
            config.tokenizer.algorithm = new_tok_alg
            config.tokenizer.name = new_tok_name
            config.ds.dirs = config.ds.dirs.replace(f'{old_tok_dirs}', f'{new_tok_dirs}')

            print()
            print(f'old_tok_name: {old_tok_name}')
            print(f'new_tok_name: {new_tok_name}')
            print(f'ds.dirs: {config.ds.dirs}')

            # Run Model
            run(config)
            # exit()
