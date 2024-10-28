if (__name__ == '__main__'):

    import nlpka.tools.common as common
    common.info(__file__,__name__,__package__)

    from nlpka.configs.config import CONFIG
    from nlpka.datasets.cleaner import CLEANER
    from nlpka.tools.enums import ConfigTypeSE

    # Parse Config Name Argument
    config_name = common.parse_script_args()
   
    # Load Configuration
    config = CONFIG.load(config_name, ConfigTypeSE.DATASET)

    # Configure Data Cleaner 
    cleaner = CLEANER(config)

    # Clean Data
    cleaner.run()

# Name:  high_quality/kast_0.99_near.txt
# Sents:  19985750
# Texts: 
#     all: 5475262 (~100%)
#     clean: 4898235 (~89%)
#     removed: 577027 (~11%)
#     short: 63234 (~1%)
#     exact_dupl: 0 (~0%)
#     not_geo: 184351 (~3%)
#     near_dupl: 329442 (~6%)
