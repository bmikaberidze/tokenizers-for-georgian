if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from tqdm import tqdm
    import nlpka.datasets.storage.raw as ds_raw
    ds_raw_path = common.get_module_location(ds_raw)


    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('corpora_name')
    args = ap.parse_args()

    corpora_name = args.corpora_name

    high = [
        '/leipzig/unified_exact_dedup.txt',
        '/wiki/unified_exact_dedup.txt',
        '/cge/unified.txt',
    ]
    low = [
        '/cc/oscar_2301/ka_plain.txt',
        '/cc/c4_allenai/unified_exact_dedup.txt',
    ]
    all = [
        '/high_quality/unified_exact_dedup.txt',
        '/low_quality/unified_exact_dedup.txt'
    ]
    corpora_paths_map = {
        'high_quality': high,
        'low_quality': low,
        'all': all
    }
    corpora_paths = corpora_paths_map[corpora_name]

    def write_lines(file):
        lines = file.readlines()
        l = len(lines)
        for i in tqdm(range(0, l)):
            if common.try_set_add(sen_set, lines[i]): 
                out_f.write(lines[i])
        return l

    l = 0
    sen_set = set()
    with open(f'{ds_raw_path}/{corpora_name}/unified_exact_dedup.txt', 'w', newline='', encoding='utf-8') as out_f:
        for file_path in corpora_paths:
            with open(ds_raw_path+file_path) as f:
                l += write_lines(f) 

    removed = l - len(sen_set)

    print(corpora_name + ':')
    print(f'all: {l}')
    print(f'cleaned: {len(sen_set)}')
    print(f'removed: {removed} (~{round(removed/l*100)}%)')
    
# =================================================

# For High Quality Data:
# all:          18,403,051
# duplicates:   294,015 
# deduplicated: 18,109,036

# For Low Quality Data:
# all:          48,123,746
# removed:      1,560,200 (~3.24%)
# deduplicated: 46,563,546

# For All Data:
# all:  64,672,582
# removed:  1,600,773 (~2.475%)
# deduplicated:  63,071,809
    
# =================================================
    
# high_quality:
# all: 7,273,366
# cleaned: 5,475,262
# removed: 1,798,104 (~25%)

# low_quality:
# all: 32,620,160
# cleaned: 8,421,869
# removed: 24198291 (~74%)
    
# all:
# all: 13,897,131
# cleaned: 13,802,554 (402,008,025)
# removed: 94,577 (~1%)
