import nlpka.tools.common as common
from transformers import AutoTokenizer
from nlpka.tokenizers.tokenizer import TOKENIZER
from transformers import AutoTokenizer

temp_tok_path = 'path/to/save'

def add_special_tokens():
    from enum import Enum
    class SimpleEnum(Enum):
        def __get__(self, instance, owner):
            return self.value
    class BertTokenSE(SimpleEnum):
        BOS = '[CLS]'
        EOS = '[SEP]'
        SEP = '[SEP]'
        CLS = '[CLS]'
        PAD = '[PAD]'
        UNK = '[UNK]'
        MASK = '[MASK]'
        ADDITIONAL = [ ]
    special_tokens_dict = {
        'bos_token': BertTokenSE.BOS,
        'cls_token': BertTokenSE.CLS,
        # 'unk_token': BertTokenSE.UNK,
        'pad_token': BertTokenSE.PAD,
        'sep_token': BertTokenSE.SEP,
        'eos_token': BertTokenSE.EOS,
        'mask_token': BertTokenSE.MASK,
        'additional_special_tokens': BertTokenSE.ADDITIONAL,
    }
    # tokenizer.unk_token = BertTokenSE.UNK
    t.add_special_tokens(special_tokens_dict)

def update_unk_id():
    config_path = f'{temp_tok_path}/tokenizer_config.json'
    config = common.json_file_to_simple_nsp(config_path)
    config.vocab_size = len(t.get_vocab())
    common.simple_nsp_to_json_file(config, config_path)

# ///////////////////

t = AutoTokenizer.from_pretrained('xlm-roberta-base')
# t = AutoTokenizer.from_pretrained(temp_tok_path)
# print(t.vocab_size, len(t.get_vocab()))
# add_special_tokens()
t.save_pretrained(temp_tok_path)
# update_unk_id()
# t = t.from_pretrained(temp_tok_path, use_fast=True, vocab_size=len(t.get_vocab()))        
# # print(t.vocab_size, len(t.get_vocab()))

# tok_file_path = f'{temp_tok_path}/{TOKENIZER.fasttokenizer_pref}.json'
# ft_model = common.json_file_to_simple_nsp(tok_file_path)
# ft_model.model.unk_id = t.unk_token_id
# common.simple_nsp_to_json_file(ft_model, tok_file_path)
# t = t.from_pretrained(temp_tok_path, use_fast=True, vocab_size=len(t.get_vocab()))  
#  