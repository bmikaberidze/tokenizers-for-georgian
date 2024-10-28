import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

import os
import torch
import wandb
import random
import shutil
import logging
import numpy as np
import pandas as pd
from transformers import logging as hf_logging
# from transformers.trainer_utils import get_last_checkpoint
from datetime import datetime
import nlpka.models.storage as model_stor
from nlpka.evaluations.evaluate import EVALUATE
from nlpka.tokenizers.tokenizer import TOKENIZER
from nlpka.models.trainer_callbacks import DownstreamFineTuningCallback, EmptyCudaCacheCallback

from nlpka.models.custom_trainer import CustomTrainer
from transformers import Trainer, TrainingArguments
from transformers import AutoModel, BertConfig, XLNetConfig, ElectraConfig, RobertaConfig
from transformers import AutoModel, BertForMaskedLM, XLNetLMHeadModel, ElectraForMaskedLM, RobertaForMaskedLM
from transformers import AutoModelForSequenceClassification, BertForSequenceClassification
from transformers import AutoModelForTokenClassification
from transformers import DataCollatorForLanguageModeling, DataCollatorWithPadding, DataCollatorForTokenClassification, DataCollatorForPermutationLanguageModeling

from nlpka.tools.enums import DeviceSE, DsSplitSE, ModeSE, ModelArchSE, PretSourceSE, TaskCatSE

class MODEL:

    _logs_dir = 'logs'
    _checkpoint_pref = 'checkpoint-'
    stor_path = common.get_module_location(model_stor)

    embedding_len_map = {
        ModelArchSE.BERT: 'hidden_size',
        ModelArchSE.ELECTRA: 'hidden_size',
        ModelArchSE.ROBERTA: 'hidden_size',
        ModelArchSE.XLMR: 'hidden_size',
        ModelArchSE.XLNET: 'd_model',
    }
    input_len_map = {
        ModelArchSE.BERT: 'max_position_embeddings',
        ModelArchSE.ELECTRA: 'max_position_embeddings',
        ModelArchSE.ROBERTA: 'max_position_embeddings',
        ModelArchSE.XLMR: 'max_position_embeddings',
        ModelArchSE.XLNET: 'mem_len',
    }

    def __init__(self, config, tokenizer, dataset):
        self._config = config
        self._tokenizer = tokenizer
        self._dataset = dataset
        self._set_paths()
        # self._setup_logs()
        self._setup_model()
        self.print_details()

    # Get huggingface's model object
    def get(self):
        return self._model

    def run(self):
        '''
        Run Model According to the Configuration
        '''

        # Initialize Weights and Biases
        self._model.wandb_run = self._init_wandb() if not wandb.run else None

        # Evaluate Model
        if self._config.mode == ModeSE.EVALUATE:
            self._evaluate()

        # Train and Evaluate Model
        elif self._config.mode in [ ModeSE.TRAIN, ModeSE.FINETUNE ]:
            self._evaluate() if self._config.eval.before_training else None
            self._train()
            self._evaluate() if self._config.eval.after_training else None

        # Test Model
        self._test()

        # Finish Weights and Biases
        if self._model.wandb_run:
            self._model.wandb_run.finish()

    def _train(self):
        print('Train Model...')
        self.trainer.train()
        # shutil.rmtree(self.path)
        # self.trainer.save_model(self.path)
        # print(common.json_dumps(self.trainer.state.__dict__))

    def _evaluate(self):
        eval_res = None
        if self._dataset.validation: 
            print('Evaluate Model...')
            eval_res = self.trainer.evaluate()
        return eval_res

    def _test(self):
        test_res = None
        if self._dataset.test: 
            print('Test Model...')
            if self._config.mode in [ ModeSE.TRAIN, ModeSE.FINETUNE, ModeSE.EVALUATE ]:
                test_res = self.trainer.predict(self._dataset.test, metric_key_prefix='test/')
                print(common.json_dumps(test_res.metrics))

                if self._config.test.report_to_wandb:
                    test_metrics = {k.replace('/_','/'): v for k, v in test_res.metrics.items()}
                    wandb.log(test_metrics)

                if self._config.test.save_predictions:
                    predictions_to_save = []
                    labels = test_res.label_ids
                    predictions = test_res.predictions
                    # print(len(predictions), len(labels), len(self._dataset.test))
                    # print(predictions, labels)
                    # exit()
                    if self._config.eval.filter_padded:
                        masked_preds = []
                        masked_labs = []
                        for preds, labs in zip(predictions, labels):
                            mask = (labs != self.label_pad_id)
                            masked_preds.append(preds[mask])
                            masked_labs.append(labs[mask])
                        predictions = masked_preds
                        labels = masked_labs
                    if self._config.eval.label_id_to_name:
                        label_names = np.array(self._config.ds.label.names)
                        named_preds = []
                        named_labs = []
                        for preds, labs in zip(predictions, labels):
                            named_preds.append(label_names[preds])
                            named_labs.append(label_names[labs])
                        predictions = named_preds
                        labels = named_labs
                    # print(len(predictions), len(labels), len(self._dataset.test))
                    # print(predictions, labels)
                    # exit()
                    print_num = 5
                    for prediction, label, sample in zip(predictions, labels, self._dataset.test):
                        input_ids = sample[self._dataset.keys.input_ids]
                        readable_tokens = [self._tokenizer.decode(tok_id) for tok_id in input_ids]
                        if self._config.task.category == TaskCatSE.TEXT_CLASSIFICATION:
                            readable_tokens = ' '.join(readable_tokens)
                        elif self._config.task.category == TaskCatSE.TOKEN_CLASSIFICATION:
                            # predictions_to_save.extend([prediction, label, readable_tokens, []])
                            # Convert numpy arrays to lists if not already in list format
                            predictions_row = prediction.tolist() if isinstance(prediction, np.ndarray) else list(prediction)
                            labels_row = label.tolist() if isinstance(label, np.ndarray) else list(label)
                            tokens_row = readable_tokens[1:-1]  # Token texts are already in list format
                            # Append each row to the predictions_to_save list
                            predictions_to_save.extend([predictions_row, labels_row, tokens_row, []])  # Include an empty list for separation

                        if print_num: 
                            print_num -= 1
                            print(f'Predicted: {prediction} - True: {label} - Text: {readable_tokens}')
                
                    eval_stor_path = EVALUATE.stor_path
                    csv_file_path = f'{eval_stor_path}/predictions/{self.name}.csv'
                    
                    if self._config.task.category in [TaskCatSE.TEXT_CLASSIFICATION, TaskCatSE.TOKEN_CLASSIFICATION]:
                        if self._config.task.category == TaskCatSE.TEXT_CLASSIFICATION:
                            df = pd.DataFrame(predictions_to_save, columns=['Predicted', 'True', 'Text'])
                            df.to_csv(csv_file_path, index=False)
                        elif self._config.task.category == TaskCatSE.TOKEN_CLASSIFICATION:
                            # Convert the list of data to a DataFrame
                            # The maximum length of row determines the number of columns
                            max_len = max(len(row) for row in predictions_to_save)
                            # Standardize the length of each row
                            standardized_rows = [row + [''] * (max_len - len(row)) for row in predictions_to_save]
                            df = pd.DataFrame(standardized_rows)
                            df.to_csv(csv_file_path, index=False)
                        print(f"Predictions data to {csv_file_path}")
                    
            elif self._config.mode == ModeSE.TEST:
                if self._config.task.category == TaskCatSE.TEXT_SIMILARITIY:
                    EVALUATE.compute_word_similarity(self._model, self._dataset.test, self._tokenizer)
        return test_res

    def _get_init_path(self, name = None):
        name = f'/{name}' if name else ''
        return f'{self.stor_path}/{self._config.model.architecture}{name}'

    def _set_paths(self):
        mode = self._config.mode
        # Set Pretrained Model Path
        if mode in [ ModeSE.TEST, ModeSE.EVALUATE, ModeSE.FINETUNE ]:
            self._set_pret_path()
        # Set Model Path
        if mode in [ ModeSE.TRAIN, ModeSE.FINETUNE, ModeSE.EVALUATE ]:
            self._set_name()
            if mode == ModeSE.TRAIN:
                self.path = self._get_init_path(self.name)
            elif mode in [ ModeSE.EVALUATE, ModeSE.FINETUNE ]:
                task_name = self._config.task.name
                self.path = f'{self.pret_path}/{task_name}/{self.name}'
            self.logs_path = f'{self.path}/{self._logs_dir}'

    def _set_name(self):
        # Gnerate a unic time ID for the model
        self.time_id = datetime.now().strftime('%Y%m%d%H%M%S')
        # Get the pretrained model time ID if available
        pret = self._config.model.pretrained
        self.pret_time_id = getattr(pret, 'time_id', None)
        if not self.pret_time_id:
            self.pret_time_id = pret.name[:14] if pret.name else None
        # Calculate the effective batch size (TO DO: Consider also the parrallelism)
        self.effective_batch_size = (
            self._config.training_args.per_device_train_batch_size
            * 
            self._config.training_args.gradient_accumulation_steps
        )
        # Generate the model name
        name_params = [
            self.time_id,
            self.pret_time_id,
            self._config.training_args.num_train_epochs,
            self.effective_batch_size,
            self._config.ds.dirs.replace('/','|'),
            self._config.ds.name,
        ]
        self.name = '_'.join([ str(p) for p in name_params if p is not None])

    def _get_pret_time_id(self):
        pass

    def _set_pret_path(self):
        pret_path = None
        pret = self._config.model.pretrained

        if pret.source == PretSourceSE.HUGGINGFACE:
            pret_path = pret.name

        elif pret.source == PretSourceSE.LOCAL:
            if pret.name:           pret_path       = self._get_init_path(pret.name)
            else:                   pret_path       = self._find_pret_path(pret.time_id)
            if not pret.checkpoint: pret.checkpoint = MODEL.get_last_checkpoint(pret_path) # Can return None
            if pret.checkpoint:     pret_path       += f'/{self._checkpoint_pref}{pret.checkpoint}'
       
        self.pret_path = pret_path

    def _set_model_properties(self):
        model_arch = self._config.model.architecture\
        # Set token embedding length and model input sequence length
        self.embedding_len_key = self.embedding_len_map[model_arch]
        self.embedding_len = self._model.config.__dict__[self.embedding_len_key]
        self.input_len_key = self.input_len_map[model_arch]
        self.input_len = self._model.config.__dict__[self.input_len_key]
        # Count and Set the total number of parameters in the model
        self.param_size = sum(p.numel() for p in self._model.parameters())
        # Set label padding Id
        self.label_pad_id = getattr(self._config.ds.label, 'pad_id', None)

    def _setup_logs(self):
        '''
        Setup Logs
        '''
        # logging.basicConfig(level=logging.DEBUG)
        hf_logging.set_verbosity_info()
        hf_logging.enable_default_handler()
        hf_logging.enable_explicit_format()

    def _setup_model(self):
        print('Setup Model...')

        if self._config.mode in [ ModeSE.FINETUNE, ModeSE.EVALUATE, ModeSE.TEST ]:
            if not self.pret_path: raise Exception('Pretrained model path not set')

        task = self._config.task.category
        if task == TaskCatSE.LANGUAGE_MODELING:
            self._setup_language_model()
        elif task == TaskCatSE.TEXT_CLASSIFICATION:
            self._setup_text_classif_model()
        elif task == TaskCatSE.TOKEN_CLASSIFICATION:
            self._setup_token_classif_model()
        elif task == TaskCatSE.TEXT_SIMILARITIY:
            self._model = AutoModel.from_pretrained(self.pret_path)

        if not self._model: raise Exception('Model not set')

        self._set_model_properties()
        self._setup_model_device()
        
        if self._config.mode in [ ModeSE.TRAIN, ModeSE.FINETUNE, ModeSE.EVALUATE ]:
            self._setup_data_collator()
            self._setup_trainer()

    def _setup_model_device(self):
        """
        Set model to available device (CUDA or CPU)
        """
        print('Setup Model to available device (CUDA or CPU)...')
        device = DeviceSE.CPU
        if torch.cuda.is_available():
            device = DeviceSE.CUDA
            
        self.device = torch.device(device)
        self._model.to(self.device)

    def _setup_language_model(self):

        if self._config.model.architecture == ModelArchSE.BERT:
            ModelConfig = BertConfig
            LanguageModel = BertForMaskedLM

        elif self._config.model.architecture == ModelArchSE.ELECTRA:
            ModelConfig = ElectraConfig
            LanguageModel = ElectraForMaskedLM

        elif self._config.model.architecture == ModelArchSE.ROBERTA:
            ModelConfig = RobertaConfig
            LanguageModel = RobertaForMaskedLM

        elif self._config.model.architecture == ModelArchSE.XLNET:
            ModelConfig = XLNetConfig
            LanguageModel = XLNetLMHeadModel
        
        else:
            ModelConfig = AutoModel
            LanguageModel = AutoModel
        
        # Set Model 
        if self._config.mode in [ ModeSE.FINETUNE, ModeSE.EVALUATE ]:
            self._model = LanguageModel.from_pretrained(self.pret_path)

        elif self._config.mode == ModeSE.TRAIN:

            model_config = ModelConfig(
                # vocab_size = self._tokenizer.vocab_size,
                vocab_size = len(self._tokenizer.get_vocab()),
                **vars(self._config.model_config),
            )
            self._model = LanguageModel(config=model_config)

    def _setup_text_classif_model(self):
        # Set Model
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.pret_path, num_labels=self._config.ds.label.number
        )
        # if self._config.model.pretrained.source == PretSourceSE.HUGGINGFACE:
        #     self._model = AutoModelForSequenceClassification.from_pretrained(self.pret_path, num_labels=self._config.ds.label.number)
        # elif self._config.model.pretrained.source == PretSourceSE.LOCAL:
        #     if self._config.model.architecture == ModelArchSE.BERT:
        #         self._model = BertForSequenceClassification.from_pretrained(self.pret_path, num_labels=self._config.ds.label.number)

    def _setup_token_classif_model(self):
        # Set Model 
        self._model = AutoModelForTokenClassification.from_pretrained(
            self.pret_path, num_labels=self._config.ds.label.number
        ) 

    def _setup_data_collator(self):

        print('Setup data collator...')
        task = self._config.task.category
        model_arch = self._config.model.architecture

        if task == TaskCatSE.LANGUAGE_MODELING:
            if model_arch in [ ModelArchSE.BERT, ModelArchSE.ELECTRA, ModelArchSE.ROBERTA ]:
                DataCollator = DataCollatorForLanguageModeling
            elif model_arch == ModelArchSE.XLNET:
                DataCollator = DataCollatorForPermutationLanguageModeling

        else:
            if task == TaskCatSE.TEXT_CLASSIFICATION:
                DataCollator = DataCollatorWithPadding
            elif task == TaskCatSE.TOKEN_CLASSIFICATION:
                DataCollator = DataCollatorForTokenClassification
                self._config.data_collator.label_pad_token_id = self.label_pad_id

            self._config.data_collator.max_length = self.input_len
        
        # Set Data Collator
        self.data_collator = DataCollator(
            **vars(self._config.data_collator),
            tokenizer = self._tokenizer,
        )

    def _setup_metrics(self):
        print('Setup evaluation functions...')

        # Set Metric Prefix
        if self._config.task.category == TaskCatSE.LANGUAGE_MODELING:
            self._metric_prefix = ''
        else:
            config_name = self._config.file_path.split('/')[-1]
            self._metric_prefix = f'{config_name}/'
            # # Including Pretrained Model Checkpoint in Metric Prefix                                                             
            # if condition:
            #     pret_checkpoint = self._config.model.pretrained.checkpoint
            #     self._metric_prefix += f'{pret_checkpoint}_' if pret_checkpoint else ''

        # Set Compute Metrics Function
        self.compute_metrics = EVALUATE.get_compute_metrics(self._config, self.label_pad_id, self._metric_prefix, self.path)

        # Set Preprocessing Logits Function
        self.preprocess_logits_for_metrics = EVALUATE.get_preprocess_logits_for_metrics(self._config)

    def _setup_wandb(self):
        '''
        Setup Weights and Biases
        '''
        print('Setup Weights and Biases...')
        wandb_proj_name_params = [
            self._config.task.category,
            self._config.task.name
        ]
        self.wandb_project_name = '_'.join([ str(p) for p in wandb_proj_name_params if p is not None])
        # os.environ['WANDB_PROJECT'] = self.wandb_project_name
        # os.environ['WANDB_LOG_MODEL'] = 'true'

        # Nested Runs Example
        # import wandb
        # # Start the pretraining run
        # wandb.init(project="bert_pretraining", entity="your_entity", name="pretraining_run", id="pretrain1", resume="allow")
        # # At some point, initiate a nested run for fine-tuning
        # with wandb.init(project="bert_finetuning", entity="your_entity", name="sentiment_analysis_ft", reinit=True) as child_run:
        #     # Load model from a checkpoint saved by the pretraining run
        #     model = load_model(checkpoint_path)
        #     # Fine-tune the model on sentiment analysis
        #     # [Your training code here]
        #     child_run.log({"accuracy": 0.92, "loss": 0.08})
        # # The pretraining run continues...
        # # Log additional pretraining metrics or checkpoints
        # wandb.log({"pretraining_metric": value})
        # # When pretraining is completely finished
        # wandb.finish()

    def _init_wandb(self):
        '''
        Initialize Weights and Biases
        '''
        wandb_run = wandb.init(
            name=self.name,
            project=self.wandb_project_name, 
            config=common.simple_nsp_to_dict(self._config),
        )   
        return wandb_run

    def _setup_trainer_callbacks(self):
        '''
        Setup Trainer Callbacks
        '''
        print('Setup Trainer Callbacks...')
        self._trainer_callbacks = []

        # Free up the VRAM in every X training steps
        if self.device == DeviceSE.CUDA:
            steps = self._config.cuda.empty_cache_steps
            if steps: self._trainer_callbacks.append(EmptyCudaCacheCallback(steps))
        
        # Set callback for finetuning checkpoints on downstream tasks
        if self._config.eval.downstream_tasks:
            self._trainer_callbacks.append(DownstreamFineTuningCallback(self._config, self.path))

    def _setup_trainer(self):

        self._setup_wandb()
        self._setup_metrics()
        self._setup_trainer_callbacks()

        # Training Arguments
        print('Setup TrainingArguments...')
        self._config.training_args.fp16 = self._config.training_args.fp16 and self.device == DeviceSE.CUDA
        # self._config.training_args.torch_compile = self._config.training_args.torch_compile and self.device == DeviceSE.CUDA
        # print(self._config.training_args.torch_compile)
        # exit()
        
        # Randomly generate a seed (it affects: weight initialization, training data ordering, dropout)
        #     Reproducibility: https://pytorch.org/docs/stable/notes/randomness.html
        #     https://github.com/huggingface/transformers/issues/14647
        #     https://ådiscuss.huggingface.co/t/fixing-the-random-seed-in-the-trainer-does-not-produce-the-same-results-across-runs/3442/3
        reproducibility = getattr(self._config.training_args, 'full_determinism', False)
        if not reproducibility:
            self._config.training_args.seed = random.randint(0, 2**32-1)
        
        if hasattr(self._config.training_args, 'metric_for_best_model'):
            self._config.training_args.metric_for_best_model = self._metric_prefix + self._config.training_args.metric_for_best_model
        self.training_args = TrainingArguments(
            run_name = self.name,
            output_dir = self.path,
            logging_dir = self.logs_path,
            **vars(self._config.training_args)
        )

        # Trainer
        print('Setup Trainer...')
        self.trainer = CustomTrainer(
            model = self._model,
            tokenizer = self._tokenizer,
            args = self.training_args,
            data_collator = self.data_collator,
            train_dataset = self._dataset.train,
            eval_dataset = self._dataset.validation,
            callbacks = self._trainer_callbacks,
            compute_metrics = self.compute_metrics,
            preprocess_logits_for_metrics = self.preprocess_logits_for_metrics,
            custom_args = self._config.custom_training_args,
        )

    def print_batch_examples(self, split, batches=2, samples_per_batch=2):
        dataloader = None
        if split == DsSplitSE.TRAIN:
            dataloader = self.trainer.get_train_dataloader()
        elif split == DsSplitSE.VALIDATION:
            dataloader = self.trainer.get_eval_dataloader()
        elif split == DsSplitSE.TEST:
            dataloader = self.trainer.get_test_dataloader()
        if not dataloader: return
        for i, batch in enumerate(dataloader):
            if i == batches: break
            if 'input_ids' in batch:
                input_ids = batch['input_ids']
                print()
                print(f'{split.upper()} Batch {i+1} - max_len: {len(input_ids[0])}')
                print(f'{split.upper()} Batch {i+1} - items: {len(batch)}, keys: {batch.keys()}')
                for key, value in batch.items():
                    if torch.is_tensor(value):
                        print(f"    Tensor Item: {key}, Tensor Shape: {value.shape}, Device: {value.device}")
                for j, ids in enumerate(input_ids): 
                    if j == samples_per_batch: break
                    all_count = len(ids)
                    pad_count = list(ids).count(self._tokenizer.pad_token_id)
                    real_count = all_count - pad_count
                    mask_count = list(ids).count(self._tokenizer.mask_token_id)
                    print(f'{split.upper()} Sample {j+1} - len: {real_count} | pads: {pad_count} | masks: {mask_count} ({mask_count/real_count*100:.2f}%)')
                    print(self._tokenizer.decode(ids))
                    # Assuming 'inputs' is the dictionary containing all input tensors to your model
                

                # Specific checks right before the failing operation
                max_id = input_ids.max()
                min_id = input_ids.min()
            #     print()
            #     print(f"Max ID in input_ids: {max_id}")
            #     print(f"Min ID in input_ids: {min_id}")

            #     # Check if max_id is within the expected range (e.g., tokenizer's vocabulary size)
            #     vocab_size = self._model.config.vocab_size  # Assuming 'model' is your instantiated model
            #     print(f"Vocabulary Size: {vocab_size}")
            #     if max_id >= vocab_size:
            #         print("Error: max_id in input_ids exceeds vocabulary size")
            #         exit()
            #     if min_id < 0:
            #         print("Error: min_id in input_ids is negative")
            #         exit()

            # # This is to check the alignment and batching
            # if "attention_mask" in batch:
            #     attention_mask = batch["attention_mask"]
            #     if attention_mask.shape != input_ids.shape:
            #         print("Mismatch in shape between attention_mask and input_ids")
            #         exit()


    def print_details(self):
        print()
        print('Task Details >')
        print('Mode: ', self._config.mode)
        print('Category: ', self._config.task.category)
        print('Name: ', self._config.task.name)
        if 'training_args' in self._config.__dict__:
            print('Epochs: ', self._config.training_args.num_train_epochs)
            print('Batch: ', self.effective_batch_size)
        print()
        print('Model Details >')
        if 'pret_path' in self.__dict__:
            print('Pretrained Path: ', self.pret_path)
        print('Name: ', self.name)
        print('Architecture: ', self._config.model.architecture)
        print('Parameters Size: ', self.param_size)
        if 'model_config' in self._config.__dict__:
            print('NLPKA model_config:', common.json_dumps_simple_nsp(self._config.model_config))
        print('Config: ', self._model.config)
        print('Environment Details >')
        print(' Available Device: ', self.device)
        if self.device == DeviceSE.CUDA:
            print(' Device Name: ', torch.cuda.get_device_name())
            print(' Current Device Rank: ', torch.cuda.current_device())
            print(' Device Count: ', torch.cuda.device_count())
        print(' CUDA_VISIBLE_DEVICES: ',  os.getenv('CUDA_VISIBLE_DEVICES'))
        print(' MASTER_PORT: ', os.getenv('MASTER_PORT'))
        print(' Place Model on Device: ', self.trainer.place_model_on_device) # **place_model_on_device** -- Whether or not to automatically place the model on the device - it will be set to `False` if model parallel or deepspeed is used, or if the default `TrainingArguments.place_model_on_device` is overridden to return `False` .
        print(' Data Parralelism: ', self.trainer.args.parallel_mode)
        print(' ZeRO: ', self.trainer.is_deepspeed_enabled)
        print(' FSDP: ', self.trainer.is_fsdp_enabled)
        print(' FSDP_XLA: ', self.trainer.is_fsdp_xla_enabled)
        print(' Model Parralelism: ', self.trainer.is_model_parallel)

        print(' RANK: ', os.getenv('RANK'))
        print(' LOCAL_RANK: ', os.getenv('LOCAL_RANK'))
        print(' WORLD_SIZE: ', os.getenv('WORLD_SIZE'))
        print(' LOCAL_WORLD_SIZE: ', os.getenv('LOCAL_WORLD_SIZE'))
        print(' MASTER_ADDR: ', os.getenv('MASTER_ADDR'))
        print(' MASTER_PORT: ', os.getenv('MASTER_PORT'))

        print(' NCCL_DEBUG: ', os.getenv('NCCL_DEBUG'))
        print(' TORCH_CPP_LOG_LEVEL: ', os.getenv('TORCH_CPP_LOG_LEVEL'))
        print(' TORCH_DISTRIBUTED_DEBUG: ', os.getenv('TORCH_DISTRIBUTED_DEBUG'))
        print(' CUDA_HOME: ', os.getenv('CUDA_HOME'))
        print(' NCCL_CUDA_PATH: ', os.getenv('NCCL_CUDA_PATH'))
        print(' LD_LIBRARY_PATH: ', os.getenv('LD_LIBRARY_PATH'))
        
        print(' Distributed State: '); print(self.trainer.args.distributed_state)
        
        self.print_batch_examples(DsSplitSE.TRAIN)
        # self.print_batch_examples(DsSplitSE.VALIDATION, 1)
        # self.print_batch_examples(DsSplitSE.TEST, 1)
        # exit()

    def _find_pret_path(self, pret_time_id):
        init_path = self._get_init_path()
        pret_paths = common.find_dir_path(root_dir=init_path, dir_prefix=str(pret_time_id))
        if 1 < len(pret_paths): raise Exception('Multiple directories for the pre-trained model by time ID are found!')
        if not len(pret_paths): raise Exception('No directory for the pre-trained model by time ID is found!')
        return pret_paths[0]

    @staticmethod
    def get_last_checkpoint(path):
        # List all dirs from the saved models path
        dirs = os.listdir(path)
        # Filter for directories that start with self._checkpoint_pref
        checkpoints = [ int(dir.split('-')[-1]) for dir in dirs if dir.startswith(MODEL._checkpoint_pref)]
        # return the max checkpoint
        return max(checkpoints) if checkpoints else None
