import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import wandb
import warnings
from tqdm import tqdm
from datasets import concatenate_datasets
warnings.filterwarnings('ignore', message="`max_length` is ignored when `padding`=`True` and there is no truncation strategy. To pad to max length, use `padding='max_length'`.")
warnings.filterwarnings('ignore', message="Was asked to gather along dimension 0, but all input tensors were scalars; will instead unsqueeze and return a vector.")
warnings.filterwarnings('ignore', message="The following columns in the training set don't have a corresponding argument in `BertForMaskedLM.forward` and have been ignored: length. If length are not expected by `BertForMaskedLM.forward`,  you can safely ignore this message.")

def run_cross_validation(config):
    from nlpka.models.model import MODEL
    from nlpka.datasets.dataset import DATASET
    from nlpka.tokenizers.tokenizer import TOKENIZER
    # Load Tokenizer
    tokenizer = TOKENIZER.load(config)
    # Load toxic comments
    config.ds.name = 'toxic_comments'
    tox_ds = DATASET(config, tokenizer)
    # Load non toxic comments
    config.ds.name = 'non_toxic_comments'
    non_tox_ds = DATASET(config, tokenizer)
    # Merge and shuffle the datasets Function
    def merge_and_shuffle(ds1, ds2):
        # Merge the toxic and non-toxic datasets
        ds = concatenate_datasets([ds1, ds2])
        # Shuffle the combined dataset
        ds = ds.shuffle(seed=42)
        return ds
    # Merge and shuffle the datasets
    tox_ds.train = merge_and_shuffle(tox_ds.train, non_tox_ds.train) if tox_ds.train else None
    tox_ds.validation = merge_and_shuffle(tox_ds.validation, non_tox_ds.validation) if tox_ds.validation else None
    tox_ds.test = merge_and_shuffle(tox_ds.test, non_tox_ds.test) if tox_ds.test else None
    # Merge and shuffle every fold
    merged_train_folds = []
    merged_validation_folds = []
    merged_test_folds = []
    for tox_train_f, tox_val_f, tox_test_f, non_tox_train_f, non_tox_val_f, non_tox_test_f in zip(
        tox_ds.train_folds, 
        tox_ds.validation_folds, 
        tox_ds.test_folds,
        non_tox_ds.train_folds,
        non_tox_ds.validation_folds,
        non_tox_ds.test_folds
    ):
        merged_train_folds.append(merge_and_shuffle(tox_train_f, non_tox_train_f))
        merged_validation_folds.append(merge_and_shuffle(tox_val_f, non_tox_val_f))
        merged_test_folds.append(merge_and_shuffle(tox_test_f, non_tox_test_f))
    tox_ds.train_folds = merged_train_folds
    tox_ds.validation_folds = merged_validation_folds
    tox_ds.test_folds = merged_test_folds
    dataset = tox_ds
    # 
    train_set = dataset.train
    test_set = getattr(dataset, 'test', None)
    # 
    train_folds = dataset.train_folds
    validation_folds = dataset.validation_folds
    test_folds = getattr(dataset, 'test_folds', [None] * len(train_folds))
    # 
    # Run K-Fold Cross-Validation
    for train, validation, test in zip(train_folds, validation_folds, test_folds):
        dataset.train = train
        dataset.validation = validation
        dataset.test = test
        print('toxic / non-toxic counts:')
        print(
            'train: ',
            len(dataset.train.filter(lambda example: example['labels'] == 1)),
            len(dataset.train.filter(lambda example: example['labels'] == 0))
        )
        print(
            'validation: ',
            len(dataset.validation.filter(lambda example: example['labels'] == 1)),
            len(dataset.validation.filter(lambda example: example['labels'] == 0))
        )
        print(
            'test: ',
            len(dataset.test.filter(lambda example: example['labels'] == 1)),
            len(dataset.test.filter(lambda example: example['labels'] == 0))
        )
        # Configure Model and Trainer
        model = MODEL(config, tokenizer, dataset)
        # Run Model
        model.run()
        # Finish WandB Run If Active
        wandb.finish()
    # 
    if test_set:
        # Run final finetuning on full dataset
        dataset.train = train_set
        dataset.test = test_set
        dataset.validation = None
        config.training_args.evaluation_strategy = 'no'
        # Configure Model and Trainer
        model = MODEL(config, tokenizer, dataset)
        # Run Model
        model.run()
        # Finish WandB Run If Active
        wandb.finish()



if __name__ == '__main__':

    from nlpka.tools.enums import ConfigTypeSE
    from nlpka.configs.config import CONFIG

    # Parse Config Name Argument
    # config_name = common.parse_script_args()
    config_name = 'bert/finetune/toxd_cross_val'
   
    # Run K-Fold Cross-Validation
    x = 5
    for _ in tqdm(range(x)):
        # Load Configuration
        config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)
        # Run Cross-Validation
        run_cross_validation(config)

    
    
