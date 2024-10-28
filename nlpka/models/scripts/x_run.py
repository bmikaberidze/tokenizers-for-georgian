import nlpka.tools.common as common
common.info(__file__,__name__,__package__)

from tqdm import tqdm
from nlpka.models.scripts.run import run

if __name__ == '__main__':

    from nlpka.tools.enums import ConfigTypeSE
    from nlpka.configs.config import CONFIG

    # Parse Script Arguments
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('run_number', help = 'Number of repeated runs', type = int)
    args, config_name = common.parse_script_args(ap)
   
    # Run Model Multiple Times
    for _ in tqdm(range(args.run_number)):
        # Load Configuration
        config = CONFIG.load(config_name, ConfigTypeSE.LANGUAGE_MODEL)
        # Run Model
        run(config)
