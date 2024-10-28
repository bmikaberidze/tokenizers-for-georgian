if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import time
    import argparse
    from types import SimpleNamespace

    from nlpka.datasets.dataset import DATASET
    
    from datasets import load_dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding

    import nlpka.models.storage.sa as m_gmrev
    import nlpka.datasets.storage.benchmarks.sa.google_maps_reviews as ds_gmrev
    import nlpka.models.storage.bert as bert

    m_gmrev_path = common.get_module_location(m_gmrev)
    ds_gmrev_path = common.get_module_location(ds_gmrev)
    BERT_path = common.get_module_location(bert)

    model_path      = f'{m_gmrev_path}/1698958557/checkpoint-40'
    dataset_path    = f'{ds_gmrev_path}/reviews.lid_acc_0.99.classes_2.balanced.count'
    tokenizer_path  = 'bert-base-multilingual-uncased'
    pret_model_path = f'{m_gmrev_path}/1698958557/checkpoint-40'

    # Construct the argument parser
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_path", required=False, help="Model path", default=model_path)
    ap.add_argument("-d", "--dataset_path", required=False, help="Dataset path", default=dataset_path)
    ap.add_argument("-t", "--tokenizer_path", required=False, help="Tokenizer path", default=tokenizer_path)
    ap.add_argument("-p", "--pret_model_path", required=False, help="Pretrained model path", default=pret_model_path)
    args = vars(ap.parse_args())

    # get script parameters -----------------------------------------------------------------------------------------------  
    model_path, dataset_path, tokenizer_path, pret_model_path = args['model_path'], args['dataset_path'], args['tokenizer_path'], args['pret_model_path']
    # print(args, model_path, dataset_path, tokenizer_path)
    # exit()

    # start Tik-Tok -------------------------------------------------------------------------------------------------------
    tok     = {}
    start   = time.perf_counter()

    # run script ----------------------------------------------------------------------------------------------------------   
    ds = DS()

    # Config --------------------------------------------------------------------------------------------------------------
    config = SimpleNamespace()
    config.batch_size = 16
    config.max_seq_len = 512

    print('Load Tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    vocab_size = len(tokenizer.get_vocab())
    
    print('Load Dataset...')
    dataset_test = load_dataset('csv', data_files= { 'test': f'{dataset_path}_test.csv' })['test']
    
    print('Tokenize Dataset...')
    dataset_test = common.tik(tok, 'tokenize_googlemaps_reviews.test', ds.preproc_seq_class_ds, (dataset_test, tokenizer, 'review_text', config.max_seq_len))

    print('Configure Model...')
    trainer = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(model_path),
        args=TrainingArguments(
            output_dir=model_path,
            per_device_eval_batch_size=config.batch_size
        ),
        eval_dataset=dataset_test,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=ds.seq_class_compute_metrics,
    )

    print('Evaluate Model...')
    results = trainer.evaluate()

    # Print the results
    print(results)

    # end and print Tik-Tok -----------------------------------------------------------------------------------------------
    tok['all'] = common.format_seconds(time.perf_counter() - start)
    print('Tik-Tok:                 ', common.json_dumps(tok))