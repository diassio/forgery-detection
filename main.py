import os
from src.utils import load_config
from src.preprocess import generate_folds
from src.train_loop import train_model
from src.submission import generate_submission


def main():
    config = load_config('config.yaml')
    folds_cfg = config['folds']
    base_dir = config['base_dir']
    auth_rel = config['paths']['authentic_dir']
    forg_rel = config['paths']['forged_dir']
    mask_rel = config['paths']['mask_dir']

    if folds_cfg.get('regenerate', False) or not (os.path.exists('folds/train.csv') and os.path.exists('folds/val.csv')):
        print('Generating folds...')
        generate_folds(base_dir, auth_rel, forg_rel, mask_rel, folds_cfg['val_ratio'], folds_cfg['seed'], 'folds')
    else:
        print('Using existing folds CSVs.')

    model = train_model(config)
    generate_submission(model, config)


if __name__ == '__main__':
    main()
