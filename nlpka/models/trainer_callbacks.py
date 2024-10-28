import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import torch
from nlpka.tools.enums import PretSourceSE
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
from nlpka.tools.enums import PretSourceSE
# from transformers.trainer_utils import get_last_checkpoint

class EmptyCudaCacheCallback(TrainerCallback):
    """A custom callback that empties the CUDA cache at specified intervals."""
    
    def __init__(self, empty_cache_steps = None):
        self.empty_cache_steps = empty_cache_steps
        self.device = torch.cuda.current_device()
        self.gb_coeff = 1024*1024*1024

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.empty_cache_steps and state.global_step % self.empty_cache_steps == 0:
            print('Empty CUDA cache!')
            torch.cuda.empty_cache()

class DownstreamFineTuningCallback(TrainerCallback):
    '''
    A custom callback that performs downstream fine-tuning on evaluation.
    '''

    def __init__(self, config, model_path):
        self._is_training = False
        self._model_path = model_path
        self._config = config
    
    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._is_training = True

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        self._is_training = False
    
    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        pret = self._config.model.pretrained
        # print('\n on_evaluate >>>>>>>', self._is_training, state.global_step, pret.name, '<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n')
        if  (state.global_step == 0 and (pret.name or pret.time_id)) \
            or \
            (state.global_step != 0 and not self._is_training):
            self.finetune_on_downstream_tasks(state.global_step)
    
    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # print('\n on_save >>>>>>>', self._is_training, state.global_step, self._config.model.pretrained.name, '<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n')
        not_while_training = self._config.eval.downstream_tasks.not_while_training
        if state.global_step != 0 and not (self._is_training and not_while_training):
            self.finetune_on_downstream_tasks(state.global_step)

    def finetune_on_downstream_tasks(self, state_global_step):
        '''
        Finetune the model on all downstream tasks.
        '''

        from nlpka.models.scripts.run import run as finetune
        from nlpka.tools.enums import ConfigTypeSE
        from nlpka.configs.config import CONFIG

        for conf_name in self._config.eval.downstream_tasks.config_names:
            # Load Downstream Tasks Configuration
            config = CONFIG.load(conf_name, ConfigTypeSE.LANGUAGE_MODEL)
            # Set up the pretrained model for evaluatiing it on downstream tasks
            # First, copy the tokenizer and model configs from the main config
            config.tokenizer = common.copy_simple_nsp(self._config.tokenizer)
            config.model = common.copy_simple_nsp(self._config.model)
            # If state_global_step is 0, it means that the model is not trained yet, and we can only evaluate the starting point pre-trained model we are finetuning on
            # If state_global_step is more than 0, it means that the model was trained, and we can evaluate it
            #   In case the training is ongoing, we can use state_global_step as the model's last checkpoint
            #   In case the training is finished, we don't set checkpoint, and the model seeks the best checkpoint automatically
            if state_global_step:
                config.model.pretrained.source = PretSourceSE.LOCAL
                config.model.pretrained.name = self._model_path.split(f'/{self._config.model.architecture}/')[-1]
                config.model.pretrained.checkpoint = state_global_step if self._is_training else None
            # print('finetune_on_downstream_tasks', self._is_training, state_global_step, config.model.pretrained.checkpoint)
            # return
            finetune(config)
