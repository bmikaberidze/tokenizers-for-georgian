import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import wandb
import warnings
warnings.filterwarnings('ignore', message="`max_length` is ignored when `padding`=`True` and there is no truncation strategy. To pad to max length, use `padding='max_length'`.")
warnings.filterwarnings('ignore', message="Was asked to gather along dimension 0, but all input tensors were scalars; will instead unsqueeze and return a vector.")
warnings.filterwarnings('ignore', message="The following columns in the training set don't have a corresponding argument in `BertForMaskedLM.forward` and have been ignored: length. If length are not expected by `BertForMaskedLM.forward`,  you can safely ignore this message.")

def run_cross_validation(config):
    from nlpka.models.model import MODEL
    from nlpka.datasets.dataset import DATASET
    from nlpka.tokenizers.tokenizer import TOKENIZER
    # Load Tokenizer
    tokenizer = TOKENIZER.load(config)
    # Load, Split and Preprocess Dataset
    dataset = DATASET(config, tokenizer)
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
    config_name = common.parse_script_args()
   
    # Load Configuration
    config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)

    # Run K-Fold Cross-Validation
    x = 20
    while x:
        run_cross_validation(config)
        x -= 1
    
    
