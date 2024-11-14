import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

from nlpka.tools.enums import ModelArchSE
from transformers import ByT5Tokenizer, BertTokenizerFast

class BertByT5Tokenizer(ByT5Tokenizer):
    '''
    '''
    bert_tok_name = 'bert-base-uncased'
    def __init__(self, byt5_name = 'google/byt5-small', *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.byt5 = ByT5Tokenizer.from_pretrained(byt5_name)
        self.bert = BertTokenizerFast.from_pretrained(self.bert_tok_name)
        
        from nlpka.tokenizers.tokenizer import TOKENIZER
        TOKENIZER.add_special_tokens(self.byt5, ModelArchSE.BERT)

        self.byt5.build_inputs_with_special_tokens = self.bert.build_inputs_with_special_tokens
        
        self.__dict__.update(self.byt5.__dict__)
