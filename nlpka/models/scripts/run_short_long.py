import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import wandb
from nlpka.configs.config import CONFIG
from nlpka.models.scripts.run import run as model_run
from nlpka.tools.enums import ConfigTypeSE, ModeSE, DsStateSE, PretSourceSE

def train_on_short_long(config):

    # --- TRAIN ON SHORTS  ----------------------------------------------------------
    # 
    # Train Model on Short Sampled Dataset
    model = model_run(config)


    # --- FINETUNE ON LONGS  --------------------------------------------------------
    # 
    # Adapt Configuration for Finetuning Model on Long Sampled Dataset
    accumulation_multiplier = 4
    config.training_args.per_device_train_batch_size //= accumulation_multiplier
    config.training_args.gradient_accumulation_steps *= accumulation_multiplier
    config.training_args.per_device_eval_batch_size //= accumulation_multiplier
    config.training_args.eval_accumulation_steps *= accumulation_multiplier
    config.ds.dirs = config.ds.dirs.replace(DsStateSE.SHORT, DsStateSE.LONG)
    config.model.pretrained.checkpoint = None # model.get_last_checkpoint(model.path)
    config.model.pretrained.source = PretSourceSE.LOCAL
    config.model.pretrained.name = model.name
    config.mode = ModeSE.FINETUNE
    # 
    # Finetune Model on Long Sampled Dataset
    model = model_run(config)

if __name__ == '__main__':

    # Parse Config Name Argument
    config_name = common.parse_script_args()

    # Load Configuration
    config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)

    # Run Training and Finetuning on Short and Long Sampled Datasets
    train_on_short_long(config)

    # Finish WandB Run If Active
    wandb.finish()