if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    import csv
    import nlpka.datasets.storage.raw.imdb_reviews_ka as ds_imdb

    ds_sa_path = common.get_module_location(ds_imdb)

    with open(ds_sa_path+'/unified.csv') as uni_f, \
         open(ds_sa_path+'/tiny_test.csv', 'w', newline='') as test_f, \
         open(ds_sa_path+'/tiny_train.csv', 'w', newline='') as train_f:

        reader = csv.reader(uni_f)
        test_writer = csv.writer(test_f)
        train_writer = csv.writer(train_f)
        test_writer.writerow(["label", "review_text"])
        train_writer.writerow(["label", "review_text"])

        test_pos = 100
        test_neg = 100
        train_pos = 400 # just large num if not creating the small version
        train_neg = 400 # just large num if not creating the small version

        for i, line in enumerate(reader):
            if not i: continue
            print(line)
            if int(line[0]) == 1:
                if test_pos:
                    test_pos -= 1
                    test_writer.writerow(line)
                else: 
                    if train_pos:
                        train_pos -= 1
                        train_writer.writerow(line)   
            else:
                if test_neg:
                    test_neg -= 1
                    test_writer.writerow(line)
                else: 
                    if train_neg:
                        train_neg -= 1
                        train_writer.writerow(line)

            if test_pos + test_neg + train_pos + train_neg == 0:
                break
