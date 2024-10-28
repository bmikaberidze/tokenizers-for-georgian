if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from tqdm import tqdm
    import csv
    import nlpka.datasets.storage.raw.imdb_reviews_ka as ds_imdb

    ds_sa_path = common.get_module_location(ds_imdb)

    def write_line(line):
        # print(line)
        line_split = line.split('\t')
        review_text = line_split[1][:-1]
        label = line_split[2][:-1]
        print(review_text)
        writer.writerow([label, review_text])

        if int(line_split[-1]) != 1 and int(line_split[-1]) != 0:
            print('gangashia')
            exit()
        if len(line_split) != 3:
            print('gangashia 222')
            exit()

    with open(ds_sa_path+'/test_1k.csv') as test_f, \
         open(ds_sa_path+'/eval_9k.csv') as eval_f, \
         open(ds_sa_path+'/train_40k.csv') as train_f, \
         open(ds_sa_path+'/unified.csv', 'w', newline='') as out_csv:

        writer = csv.writer(out_csv)
        writer.writerow(["label", "review_text"])

        for i, line in enumerate(test_f):
            if not i: continue
            write_line(line)
        for i, line in enumerate(eval_f):
            if not i: continue
            write_line(line)
        for i, line in enumerate(train_f):
            if not i: continue
            write_line(line)

        # exit()