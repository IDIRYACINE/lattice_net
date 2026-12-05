import argparse


# The first arg parser parses out only the --config argument, this argument is used to
# load a yaml file containing key-values that override the defaults for the main parser below
config_parser = parser = argparse.ArgumentParser(description='Training Config', add_help=False)
parser.add_argument('-c', '--config', default='', type=str, metavar='FILE',
                    help='YAML config file specifying default arguments')

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')

# Dataset / Model parameters
parser.add_argument('data_dir', metavar='DIR',
                    help='path to dataset')
parser.add_argument('--dataset', '-d', metavar='NAME', default='',
                    help='dataset type (default: ImageFolder/ImageTar if empty)')
parser.add_argument('--train-split', metavar='NAME', default='train',
                    help='dataset train split (default: train)')
parser.add_argument('--test-split', metavar='NAME', default='test',
                    help='dataset test split (default: test)')
parser.add_argument('--val-split', metavar='NAME', default='validation',
                    help='dataset validation split (default: validation)')
parser.add_argument('--model', default='resnet101', type=str, metavar='MODEL',
                    help='Name of model to train (default: "countception"')
parser.add_argument('--pretrained', action='store_true', default=False,
                    help='Start with pretrained version of specified network (if avail)')
parser.add_argument('--no-pretrained', dest='pretrained', action='store_false',
                    help='random init even when the --config sets pretrained: True')
parser.add_argument('--initial-checkpoint', default='', type=str, metavar='PATH',
                    help='Initialize model from this checkpoint (default: none)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='Resume full model and optimizer state from checkpoint (default: none)')
parser.add_argument('--no-resume-opt', action='store_true', default=False,
                    help='prevent resume of optimizer state when resuming model')
parser.add_argument('--num-classes', type=int, default=None, metavar='N',
                    help='number of label classes (Model default if None)')
parser.add_argument('--gp', default=None, type=str, metavar='POOL',
                    help='Global pool type, one of (fast, avg, max, avgmax, avgmaxc). Model default if None.')
parser.add_argument('--img-size', type=int, default=None, metavar='N',
                    help='Image patch size (default: None => model default)')
parser.add_argument('--input-size', default=None, nargs=3, type=int,
                    metavar='N N N',
                    help='Input all image dimensions (d h w, e.g. --input-size 3 224 224), uses model default if empty')
parser.add_argument('--crop-pct', default=None, type=float,
                    metavar='N', help='Input image center crop percent (for validation only)')
parser.add_argument('--mean', type=float, nargs='+', default=None, metavar='MEAN',
                    help='Override mean pixel value of dataset')
parser.add_argument('--std', type=float, nargs='+', default=None, metavar='STD',
                    help='Override std deviation of of dataset')
parser.add_argument('--interpolation', default='', type=str, metavar='NAME',
                    help='Image resize interpolation type (overrides model)')
parser.add_argument('-b', '--batch-size', type=int, default=32, metavar='N',
                    help='input batch size for training (default: 32)')
parser.add_argument('-vb', '--validation-batch-size-multiplier', type=int, default=1, metavar='N',
                    help='ratio of validation batch size to training batch size (default: 1)')
parser.add_argument('--asymetric', default=False,
                    help='Assymetric Single Lable Loss.')
parser.add_argument('--sampler-weight-class', action='store_true', default=False,
                    help='Use weighted random sampler based on class frequency to address class imbalance.')
parser.add_argument('--class-weights', type=float,nargs='+', default=None,
                    help='Use weighted random sampler based on class frequency to address class imbalance.')
parser.add_argument('--sampler-mode', type=str, default='balance',
                    choices=['inverse', 'balance'],
                    help="Sampler weighting mode: 'inverse' = inverse-frequency, 'balance' = 1:1 class balance")
parser.add_argument('--weights', action='store_true', default=None,
                    help='Use Pretrained Model Weights.')
parser.add_argument('--gamma-pos',  default=1,type=int,
                    help='Use Pretrained Model Weights.')
parser.add_argument('--gamma-neg',  default=4,type=int,
                    help='Use Pretrained Model Weights.')
parser.add_argument('--loss-name',  default="asymmetric",type=str,
                    help='Use Pretrained Model Weights.')

# Optimizer parameters
parser.add_argument('--opt', default='sgd', type=str, metavar='OPTIMIZER',
                    help='Optimizer (default: "sgd"')
parser.add_argument('--opt-eps', default=None, type=float, metavar='EPSILON',
                    help='Optimizer Epsilon (default: None, use opt default)')
parser.add_argument('--opt-betas', default=None, type=float, nargs='+', metavar='BETA',
                    help='Optimizer Betas (default: None, use opt default)')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='Optimizer momentum (default: 0.9)')
parser.add_argument('--weight-decay', type=float, default=0.0001,
                    help='weight decay (default: 0.0001)')
parser.add_argument('--clip-grad', type=float, default=None, metavar='NORM',
                    help='Clip gradient norm (default: None, no clipping)')
parser.add_argument('--clip-mode', type=str, default='norm',
                    help='Gradient clipping mode. One of ("norm", "value", "agc")')

# Learning rate schedule parameters
parser.add_argument('--sched', default='step', type=str, metavar='SCHEDULER',
                    help='LR scheduler (default: "step"')
parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                    help='learning rate (default: 0.01)')
parser.add_argument('--lr-noise', type=float, nargs='+', default=None, metavar='pct, pct',
                    help='learning rate noise on/off epoch percentages')
parser.add_argument('--lr-noise-pct', type=float, default=0.67, metavar='PERCENT',
                    help='learning rate noise limit percent (default: 0.67)')
parser.add_argument('--lr-noise-std', type=float, default=1.0, metavar='STDDEV',
                    help='learning rate noise std-dev (default: 1.0)')
parser.add_argument('--lr-cycle-mul', type=float, default=1.0, metavar='MULT',
                    help='learning rate cycle len multiplier (default: 1.0)')
parser.add_argument('--lr-cycle-limit', type=int, default=1, metavar='N',
                    help='learning rate cycle limit')
parser.add_argument('--warmup-lr', type=float, default=0.0001, metavar='LR',
                    help='warmup learning rate (default: 0.0001)')
parser.add_argument('--min-lr', type=float, default=1e-5, metavar='LR',
                    help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')
parser.add_argument('--epochs', type=int, default=200, metavar='N',
                    help='number of epochs to train (default: 2)')
parser.add_argument('--epoch-repeats', type=float, default=0., metavar='N',
                    help='epoch repeat multiplier (number of times to repeat dataset epoch per train epoch).')
parser.add_argument('--start-epoch', default=None, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--decay-epochs', type=float, default=30, metavar='N',
                    help='epoch interval to decay LR')
parser.add_argument('--warmup-epochs', type=int, default=3, metavar='N',
                    help='epochs to warmup LR, if scheduler supports')
parser.add_argument('--cooldown-epochs', type=int, default=10, metavar='N',
                    help='epochs to cooldown LR at min_lr, after cyclic schedule ends')
parser.add_argument('--patience-epochs', type=int, default=10, metavar='N',
                    help='patience epochs for Plateau LR scheduler (default: 10')
parser.add_argument('--decay-rate', '--dr', type=float, default=0.1, metavar='RATE',
                    help='LR decay rate (default: 0.1)')

# Augmentation & regularization parameters
parser.add_argument('--no-aug', action='store_true', default=False,
                    help='Disable all training augmentation, override other train aug args')
parser.add_argument('--scale', type=float, nargs='+', default=[0.08, 1.0], metavar='PCT',
                    help='Random resize scale (default: 0.08 1.0)')
parser.add_argument('--ratio', type=float, nargs='+', default=[3. / 4., 4. / 3.], metavar='RATIO',
                    help='Random resize aspect ratio (default: 0.75 1.33)')
parser.add_argument('--hflip', type=float, default=0.5,
                    help='Horizontal flip training aug probability')
parser.add_argument('--vflip', type=float, default=0.,
                    help='Vertical flip training aug probability')
parser.add_argument('--color-jitter', type=float, default=0.4, metavar='PCT',
                    help='Color jitter factor (default: 0.4)')
parser.add_argument('--aa', type=str, default=None, metavar='NAME',
                    help='Use AutoAugment policy. "v0" or "original". (default: None)'),
parser.add_argument('--aug-splits', type=int, default=0,
                    help='Number of augmentation splits (default: 0, valid: 0 or >=2)')
parser.add_argument('--jsd', action='store_true', default=False,
                    help='Enable Jensen-Shannon Divergence + CE loss. Use with `--aug-splits`.')
parser.add_argument('--reprob', type=float, default=0., metavar='PCT',
                    help='Random erase prob (default: 0.)')
parser.add_argument('--remode', type=str, default='const',
                    help='Random erase mode (default: "const")')
parser.add_argument('--recount', type=int, default=1,
                    help='Random erase count (default: 1)')
parser.add_argument('--resplit', action='store_true', default=False,
                    help='Do not random erase first (clean) augmentation split')
parser.add_argument('--mixup', type=float, default=0.0,
                    help='mixup alpha, mixup enabled if > 0. (default: 0.)')
parser.add_argument('--cutmix', type=float, default=0.0,
                    help='cutmix alpha, cutmix enabled if > 0. (default: 0.)')
parser.add_argument('--cutmix-minmax', type=float, nargs='+', default=None,
                    help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
parser.add_argument('--mixup-prob', type=float, default=1.0,
                    help='Probability of performing mixup or cutmix when either/both is enabled')
parser.add_argument('--mixup-switch-prob', type=float, default=0.5,
                    help='Probability of switching to cutmix when both mixup and cutmix enabled')
parser.add_argument('--mixup-mode', type=str, default='batch',
                    help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')
parser.add_argument('--mixup-off-epoch', default=0, type=int, metavar='N',
                    help='Turn off mixup after this epoch, disabled if 0 (default: 0)')
parser.add_argument('--smoothing', type=float, default=0.1,
                    help='Label smoothing (default: 0.1)')
parser.add_argument('--train-interpolation', type=str, default='random',
                    help='Training interpolation (random, bilinear, bicubic default: "random")')
parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                    help='Dropout rate (default: 0.)')
parser.add_argument('--drop-connect', type=float, default=None, metavar='PCT',
                    help='Drop connect rate, DEPRECATED, use drop-path (default: None)')
parser.add_argument('--drop-path', type=float, default=None, metavar='PCT',
                    help='Drop path rate (default: None)')
parser.add_argument('--drop-block', type=float, default=None, metavar='PCT',
                    help='Drop block rate (default: None)')

# Batch norm parameters (only works with gen_efficientnet based models currently)
parser.add_argument('--bn-tf', action='store_true', default=False,
                    help='Use Tensorflow BatchNorm defaults for models that support it (default: False)')
parser.add_argument('--bn-momentum', type=float, default=None,
                    help='BatchNorm momentum override (if not None)')
parser.add_argument('--bn-eps', type=float, default=None,
                    help='BatchNorm epsilon override (if not None)')
parser.add_argument('--sync-bn', action='store_true',
                    help='Enable NVIDIA Apex or Torch synchronized BatchNorm.')
parser.add_argument('--dist-bn', type=str, default='',
                    help='Distribute BatchNorm stats between nodes after each epoch ("broadcast", "reduce", or "")')
parser.add_argument('--split-bn', action='store_true',
                    help='Enable separate BN layers per augmentation split.')

parser.add_argument('--freeze-features', action='store_true',
                    help='Freeze features for training.')

parser.add_argument('--freeze-class', action='store_true',
                    help='Freeze cassifier for training.')

parser.add_argument('--imba', action='store_true',
                    help='Apply imba for training.')
# Imbalance options. Defaults leave every other run unchanged.
parser.add_argument('--class-balanced', action='store_true', default=False,
                    help='class-balanced training batches (data_aug/imbalance_mix.ClassBalancedView): '
                         'each draw picks a class uniformly, then one of its images, with replacement. '
                         'The working replacement for --sampler-weight-class, which this timm cannot attach.')
parser.add_argument('--mix-mode', type=str, default='none', choices=('none', 'mixup', 'balanced', 'remix'),
                    help='imbalance-aware batch mixing after augmentation (data_aug/imbalance_mix.BatchMixer): '
                         'mixup (Zhang 2018), balanced = Balanced-MixUp (Galdran 2021), remix (Chou 2020).')
parser.add_argument('--train-fraction', type=float, default=1.0,
                    help='keep this fraction of '
                         'the TRAINING split, class-stratified, and train on it. The class ratio '
                         'of the official split is preserved, so this is a data-scarcity axis and '
                         'not a balancing intervention; val and test are never touched. The subset '
                         'is drawn from --seed alone, so every arm and backbone at a given seed '
                         'sees the same images, and the subsets are nested (0.25 is inside 0.5).')
parser.add_argument('--mix-alpha', type=float, default=None,
                    help='Beta parameter for --mix-mode (default: 0.2 mixup, 0.1 balanced, 1.0 remix).')


parser.add_argument('--kfold', type=int,default=5,
                    help='folds')
parser.add_argument('--fold', type=int, default=None,
                    help='Index of the fold to run (0..kfold-1)')

# Model Exponential Moving Average
parser.add_argument('--model-ema', action='store_true', default=False,
                    help='Enable tracking moving average of model weights')
parser.add_argument('--model-ema-force-cpu', action='store_true', default=False,
                    help='Force ema to be tracked on CPU, rank=0 node only. Disables EMA validation.')
parser.add_argument('--model-ema-decay', type=float, default=0.9998,
                    help='decay factor for model weights moving average (default: 0.9998)')

# Misc
parser.add_argument('--seed', type=int, default=42, metavar='S',
                    help='random seed (default: 42)')
parser.add_argument('--log-interval', type=int, default=50, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--recovery-interval', type=int, default=0, metavar='N',
                    help='how many batches to wait before writing recovery checkpoint')
parser.add_argument('--checkpoint-hist', type=int, default=1, metavar='N',
                    help='number of checkpoints to keep (default: 1)')
parser.add_argument('-j', '--workers', type=int, default=4, metavar='N',
                    help='how many training processes to use (default: 1)')
parser.add_argument('--val-workers', type=int, default=None, metavar='N',
                    help='loader workers for the per-epoch validation loader (default: --workers). '
                         'Validation has no random augmentation, so fewer workers change nothing '
                         'but start-up time, which on Windows is ~2 s per spawned worker.')
parser.add_argument('--final-eval', type=str, default='', metavar='SPLITS',
                    help='after training, evaluate model_best on these comma-separated splits '
                         '(e.g. "test,val") IN THIS PROCESS and write <experiment>_<split>/summary.csv '
                         'and confusion_matrix.csv, the files main_test.py would have written. Saves '
                         'two process start-ups per run.')
parser.add_argument('--save-every', type=int, default=0, metavar='N',
                    help='write a checkpoint only when the eval metric improves, every N epochs, '
                         'and on the last epoch (default 0: every epoch, as before). model_best is '
                         'unaffected; only the resume point (last.pth.tar) can be up to N epochs old.')
parser.add_argument('--save-best-at-end', action='store_true', default=False,
                    help='write no checkpoint during training: keep the best-metric weights in RAM '
                         '(one CPU copy of the state_dict) and write model_best once when training '
                         'ends. Nothing else changes: same selection rule, same file for --final-eval '
                         'and the test/val passes. There is no last.pth.tar, so an interrupted run '
                         'restarts from scratch instead of resuming; the saved optimizer state is the '
                         'final one, not the best epoch\'s (irrelevant for evaluation). Overrides --save-every.')
parser.add_argument('--save-images', action='store_true', default=False,
                    help='save images of input bathes every log interval for debugging')
parser.add_argument('--amp', action='store_true', default=False,
                    help='use NVIDIA Apex AMP or Native AMP for mixed precision training')
parser.add_argument('--apex-amp', action='store_true', default=False,
                    help='Use NVIDIA Apex AMP mixed precision')
parser.add_argument('--native-amp', action='store_true', default=False,
                    help='Use Native Torch AMP mixed precision')
parser.add_argument('--channels-last', action='store_true', default=False,
                    help='Use channels_last memory layout')
parser.add_argument('--torchcompile', action='store_true', default=False,
                    help='Wrap model in torch.compile to fuse ops and cut kernel launch overhead')


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', 't', '1', 'yes', 'y'):
        return True
    if v.lower() in ('false', 'f', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'boolean value expected, got {v!r}')


# Ablation factors, previously hardcoded source state in the bottleneck models,
# now selectable. Defaults reproduce the prior hardcoded behavior exactly:
#   cut_expansion=True  -> reduced (final channel-expansion layer removed)
#   nonlinear=False     -> linear bottleneck head (Hardswish absent)
parser.add_argument('--cut-expansion', type=_str2bool, default=True,
                    metavar='BOOL',
                    help='Reduced head: drop the final channel-expansion layer '
                         '(true, default) or keep it for the full head (false).')
parser.add_argument('--nonlinear', type=_str2bool, default=False,
                    metavar='BOOL',
                    help='Nonlinear bottleneck head: insert Hardswish between the '
                         'two Linear layers (true) or keep it linear (false, default). '
                         'No-op at compression ratio 1 (single Linear).')
# Text-modality args (main_text_train.py). Inert for vision runs: main.py never
# reads them, but they must exist here because the shared parser is strict and
# would reject these keys when the per-dataset text configs (configs/symptom_diag.yml,
# configs/sym2disease.yml) set them as defaults.
parser.add_argument('--max-seq-len', type=int, default=256, metavar='N',
                    help='Token budget per example; the text analogue of img_size. '
                         'Longer inputs are truncated (analogue of center-crop).')
parser.add_argument('--tokenizer', default='', type=str, metavar='NAME',
                    help='HF tokenizer id. Normally IGNORED: main_text_train.py '
                         'resolves the tokenizer from the selected model family so '
                         'it always matches the encoder vocab. Only used as a '
                         'fallback for families outside the registry.')
parser.add_argument('--linear-head', type=_str2bool, default=None, metavar='BOOL',
                    help='Text-side spelling of --nonlinear, and its INVERSE: '
                         'true = linear bottleneck head (Hardswish absent), '
                         'false = non-linear. Left as None so --nonlinear governs '
                         'when this is not passed.')
parser.add_argument('--pin-mem', action='store_true', default=False,
                    help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
parser.add_argument('--no-prefetcher', action='store_true', default=False,
                    help='disable fast prefetcher')
parser.add_argument('--aug-device', type=str, default='cpu', choices=('cpu', 'gpu'), metavar='DEV',
                    help='where training augmentation runs. cpu (default): the timm/PIL pipeline in the '
                         'loader workers, unchanged. gpu: the workers do nothing and the batch is cropped, '
                         'flipped, colour-jittered and normalised on the device (data_aug/gpu_aug.py) with '
                         'draws from a generator seeded by --seed, so the augmentation of a (seed, batch) '
                         'is the same for every model and independent of --workers. NOT bit-identical to '
                         'cpu: a different experiment. Use only on datasets with no finished runs.')
parser.add_argument('--wavelet', type=str, default='none', metavar='KIND',
                    help='re-encode every input batch (train, val, test; after augmentation) into wavelet '
                         'bands stacked as channels (data_aug/wavelet.py): haar, db2, db3, or unshuffle '
                         '(pixel unshuffle, the non-wavelet control); const, stars or hconst for the '
                         'constellation encoding (data_aug/constellation.py, full resolution, 4J or J bands '
                         'per channel); logpolar (data_aug/logpolar.py, same channels, plain model). '
                         'none (default): off. The model must '
                         'take the resulting channel count, ')
parser.add_argument('--wavelet-levels', type=int, default=1, metavar='J',
                    help='--wavelet decomposition depth: 4^J bands per channel at 1/2^J resolution (default 1)')
parser.add_argument('--wavelet-rgb', action='store_true', default=False,
                    help='--wavelet on each RGB channel (3 * 4^J channels) instead of one gray channel')
parser.add_argument('--cache-tensors', action='store_true', default=False,
                    help='with --cache-dataset: keep each cached image as a uint8 tensor and skip the PIL '
                         'transform when it is provably a no-op (full-frame crop at the target size, no '
                         'jitter), applying only the flips from the same torch RNG. Bit-identical to the '
                         'PIL path. When the transform is NOT a no-op the flag is ignored for that split '
                         'with a warning and the PIL path runs unchanged, so results cannot change.')
parser.add_argument('--cache-dataset', action='store_true', default=False,
                    help='cache decoded train images in RAM after first epoch to '
                         'stop the GPU starving on per-epoch PNG decode')
parser.add_argument('--amp-dtype', default='bfloat16', choices=['bfloat16', 'float16'],
                    help='dtype for native AMP autocast. bfloat16 (default) matches '
                         'fp32 range and is safe for the asymmetric loss; float16 is '
                         'faster on some ops but can overflow it.')
parser.add_argument('--output', default='', type=str, metavar='PATH',
                    help='path to output folder (default: none, current dir)')
parser.add_argument('--experiment', default='', type=str, metavar='NAME',
                    help='name of train experiment, name of sub-folder for output')
parser.add_argument('--eval-metric', default='top1', type=str, metavar='EVAL_METRIC',
                    help='Best metric (default: "top1"')
parser.add_argument('--tta', type=int, default=0, metavar='N',
                    help='Test/inference time augmentation (oversampling) factor. 0=None (default: 0)')
parser.add_argument("--local_rank", default=0, type=int)
parser.add_argument('--use-multi-epochs-loader', action='store_true', default=False,
                    help='use the multi-epochs-loader to save time at the beginning of every epoch')
parser.add_argument('--torchscript', dest='torchscript', action='store_true',
                    help='convert model torchscript for inference')
parser.add_argument('--log-wandb', action='store_true', default=False,
                    help='log training and validation metrics to wandb')
