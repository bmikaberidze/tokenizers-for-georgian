

import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

from nlpka.tools.enums import ConfigTypeSE, DsStateSE, DsTypeSE, SaveDatasetAsSE

from nlpka.tokenizers.tokenizer import TOKENIZER
from nlpka.datasets.dataset import DATASET
from nlpka.configs.config import CONFIG

def run_preprocess_chain(config):

    tokenizer = TOKENIZER.load(config)

    # Subset Dataset (runs only once)
    subset_dirs = None
    if config.ds.preproc_rules.subset.run:
        config.ds.preproc_rules.subset.save_as = SaveDatasetAsSE.TXT
        config.ds.preproc_rules.tokenize.run = False
        config.ds.preproc_rules.split_by_tokens_len.run = False
        config.ds.preproc_rules.split.run = False 
        ds = DATASET(config, tokenizer)
        subset_dirs = f'{ds._save_path.split(config.ds.category)[-1][1:]}/{DsStateSE.SUBSET}/{config.ds.preproc_rules.subset.use}'
        
    # Split Dataset by Tokens Length
    if subset_dirs:
        config.ds.dirs = subset_dirs
        config.ds.comes_with_splits.train = True
    config.ds.preproc_rules.subset.run = False
    config.ds.preproc_rules.tokenize.run = True
    config.ds.preproc_rules.tokenize.save_as = False
    config.ds.preproc_rules.split_by_tokens_len.run = True
    config.ds.preproc_rules.split_by_tokens_len.save_as = SaveDatasetAsSE.HUGGINGFACE
    config.ds.preproc_rules.split.run = False 
    ds = DATASET(config, tokenizer)
    saved_ds_dirs = ds._tokenized_path.split(config.ds.category)[-1][1:]

    # Split Dataset into Train and Validation
    config.ds.preproc_rules.tokenize.run = False
    config.ds.preproc_rules.split_by_tokens_len.run = False
    config.ds.preproc_rules.split.run = True 
    config.ds.preproc_rules.split.save_as = SaveDatasetAsSE.HUGGINGFACE
    for ds_state in [ DsStateSE.SHORT, DsStateSE.LONG ]:
        config.ds.dirs = f'{saved_ds_dirs}/{ds_state}'
        config.ds.name = None
        config.ds.type = DsTypeSE.HUGGINGFACE_SAVED
        print(config.ds.dirs)
        DATASET(config, tokenizer)

if (__name__ == '__main__'):

    # Parse Config Name Argument
    config_name = common.parse_script_args()

    # Load Config
    config = CONFIG.load(config_name, ConfigTypeSE.DATASET)

    # Run Preprocess Chain
    run_preprocess_chain(config)
