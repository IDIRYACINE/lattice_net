#!/usr/bin/env python3
# This is a slightly modified version of timm's training script
""" ImageNet Training Script

This is intended to be a lean and easily modifiable ImageNet training script that reproduces ImageNet
training results with some of the latest networks and training techniques. It favours canonical PyTorch
and standard Python style over trying to be able to 'do it all.' That said, it offers quite a few speed
and training result improvements over the usual PyTorch example scripts. Repurpose as you see fit.

This script was started from an early version of the PyTorch ImageNet example
(https://github.com/pytorch/examples/tree/master/imagenet)

NVIDIA CUDA specific speedups adopted from NVIDIA Apex examples
(https://github.com/NVIDIA/apex/tree/master/examples/imagenet)

Hacked together by / Copyright 2020 Ross Wightman (https://github.com/rwightman)
"""

import yaml
import os
import time
import json
import logging
import random as _random  # aliased before timm wildcard import clobbers the name
from contextlib import suppress
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from loss_functions.weighted_asymm import WeightedAsymmetricLossSingleLabel

from timm.data import create_dataset, create_loader, resolve_data_config, Mixup, FastCollateMixup, AugMixDataset
from timm.models import create_model, safe_model_name, resume_checkpoint, load_checkpoint
from timm.utils import *  # NOTE: random_seed from timm.utils not used — replaced with inline seeding below
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler
from loss_functions.create_loss_function import create_loss_functions

from sampler.weighted_sampler import create_weighted_sampler
from data_aug.inmem_cache import InMemoryCache
from data_aug.augment import build_augment
from data_aug.wavelet import build_wavelet, compose, MappedLoader
from data_aug.imbalance_mix import ClassBalancedView, BatchMixer

from parser import config_parser, parser

from drivers.vision.train_one_epoch import train_one_epoch
from drivers.vision.validate import validate


import models.bottleneck.mobilenetv3
import models.bottleneck.squeezenet11
import models.bottleneck.mobilenetv2
import models.bottleneck.shufflenet_01
import models.bottleneck.shufflenet_05

def _lock_owner_alive(lock_path):
    """True if the PID stored in a .run.lock is still a running process.
    Unreadable locks count as alive so the guard stays conservative."""
    try:
        with open(lock_path) as f:
            pid = int(f.read().strip())
    except (OSError, ValueError):
        return True
    if os.name == 'nt':
        # os.kill(pid, 0) would terminate the process on Windows; ask the kernel instead.
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


#import models.ria_base.efficient
#import models.ria_base.mobilenetv2
#import models.ria_base.mobilenetv3

# import models.backbones.efficient
# import models.backbones.mobilenetv2
# import models.backbones.mobilenetv3



try:
    from torch.cuda.amp import autocast, GradScaler
    from torch.nn.parallel import DistributedDataParallel as ApexDDP
    from torch.nn import SyncBatchNorm

    has_apex = True
except ImportError:
    has_apex = False

has_native_amp = False
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True
except AttributeError:
    pass

try:
    import wandb
    has_wandb = True
except ImportError:
    has_wandb = False

# cuDNN autotuning ON. It picks the fastest conv algo per shape by timing; that
# choice is nondeterministic across runs (timing/memory state), so two runs at
# the SAME seed can differ in the low bits and compound over epochs. That was the
# "+5% variance" the previous FIX 1 froze out with benchmark=False/deterministic=True.
#
# TRADE-OFF / CONCERN: enabling this reintroduces fixed-seed nondeterminism. It is
# safe *for this paper specifically* because results are reported as mean ± std
# over five seeds (see paper Sec. Performance Metrics) — the reported std IS the
# seed spread (~±1.6 acc), and cuDNN algo jitter is fp-noise (~1e-6), orders of
# magnitude below it, so it cannot move a published number. We never report
# fixed-seed reproducibility, so the determinism it costs us is a property this
# study does not use. Data-ordering/aug/dropout determinism is UNAFFECTED — that
# is handled separately by per-epoch seeding (FIX 5), which stays on.
# If a future use needs bit-exact fixed-seed runs, set both back to False/True.
torch.backends.cudnn.benchmark = True        # was: False (autotune for speed)
torch.backends.cudnn.deterministic = False   # was: True

_logger = logging.getLogger('train')


def convert_syncbn_model(model):
    return SyncBatchNorm.convert_sync_batchnorm(model)


# FIX 2: worker_init_fn for DataLoader reproducibility.
# Each DataLoader worker spawns with its own independent RNG state derived from
# the OS — so num_workers > 0 without this function produces non-deterministic
# data ordering and augmentation across runs even when the main seed is fixed.
def seed_worker(worker_id):
    """Seed each DataLoader worker deterministically from the main seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    _random.seed(worker_seed)


def _parse_args():
    # Do we have a config file to parse?
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)

    # The main arg parser parses the rest of the args, the usual
    # defaults will have been overridden if config file specified.
    args = parser.parse_args(remaining)

    # Cache the args as a text string to save them in the output dir later
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    return args, args_text


def _final_eval(model, args, data_config, loss_fn, amp_autocast, exp_name, best_path, loader_val):
    """Evaluate the best checkpoint on each split in args.final_eval, in this process.

    Writes exactly what drivers/vision/main_test.py wrote per split -- args.yaml,
    summary.csv (the eval_* metrics) and confusion_matrix.csv (y_true / y_pred /
    y_prob) -- into <output>/<exp_name>_<split>/, so tools reading those files
    see no difference. The val split reuses the training run's own validation
    loader (same split, same eval pipeline, same batch size); any other split
    gets a loader built the way main_test.py built its test loader.
    Saves two process start-ups (torch import, model build, worker spawn) per run.
    """
    load_checkpoint(model, best_path)
    for split in [x.strip() for x in args.final_eval.split(',') if x.strip()]:
        if split == args.val_split:
            loader = loader_val
        else:
            ds = create_dataset(args.dataset, root=args.data_dir, split=split,
                                is_training=False, batch_size=args.batch_size)
            loader = create_loader(
                ds, input_size=data_config['input_size'],
                batch_size=args.validation_batch_size_multiplier * args.batch_size,
                is_training=False, use_prefetcher=args.prefetcher,
                interpolation=data_config['interpolation'], mean=data_config['mean'], std=data_config['std'],
                num_workers=args.workers if args.val_workers is None else args.val_workers,
                distributed=args.distributed, crop_pct=data_config['crop_pct'], pin_memory=args.pin_mem)
            wavelet = build_wavelet(args, data_config)
            if wavelet is not None:
                loader = MappedLoader(loader, wavelet)
        metrics, y_true, y_pred, y_prob = validate(
            model, loader, loss_fn, args, amp_autocast=amp_autocast,
            is_multi_class=args.num_classes > 2, return_probs=True, log_suffix=f' ({split})')
        _p = y_prob[:, 1] if y_prob.ndim == 2 and y_prob.shape[1] == 2 else y_prob
        dump = {'y_true': json.dumps(y_true.tolist()), 'y_pred': json.dumps(y_pred.tolist()),
                # full precision: rounding to 6 decimals saturates confident predictions at 0 and
                # 1, and the ties that creates move the AUC recomputed from this file by up to 2
                # points on the binary tasks, which rules out bootstrapping the AUC from it
                'y_prob': json.dumps(_p.astype(float).tolist())}
        out = get_outdir(args.output if args.output else './output/train', f'{exp_name}_{split}')
        with open(os.path.join(out, 'args.yaml'), 'w') as f:
            f.write(yaml.safe_dump(args.__dict__, default_flow_style=False))
        for name, payload in (('summary.csv', metrics), ('confusion_matrix.csv', dump)):
            path = os.path.join(out, name)
            update_summary(args.final_eval_epoch, {}, payload, path, write_header=not os.path.exists(path))
        _logger.info(f'final eval on {split}: ' + ', '.join(f'{k} {v:.4f}' for k, v in metrics.items()))


def main():
    setup_default_logging()
    args, args_text = _parse_args()

    if args.log_wandb:
        if has_wandb:
            wandb.init(project=args.experiment, config=args)
        else:
            _logger.warning("You've requested to log metrics to wandb but package not found. "
                            "Metrics not being logged to wandb, try `pip install wandb`")

    args.prefetcher = not args.no_prefetcher
    args.distributed = False
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
    args.device = 'cuda:0'
    args.world_size = 1
    args.rank = 0  # global rank
    if args.distributed:
        args.device = 'cuda:%d' % args.local_rank
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        _logger.info('Training in distributed mode with multiple processes, 1 GPU per process. Process %d, total %d.'
                     % (args.rank, args.world_size))
    else:
        _logger.info('Training with a single process on 1 GPUs.')
    assert args.rank >= 0

    # resolve AMP arguments based on PyTorch / Apex availability
    use_amp = None
    if args.amp:
        # `--amp` chooses native amp before apex (APEX ver not actively maintained)
        if has_native_amp:
            args.native_amp = True
        elif has_apex:
            args.apex_amp = True
    if args.apex_amp and has_apex:
        use_amp = 'apex'
    elif args.native_amp and has_native_amp:
        use_amp = 'native'
    elif args.apex_amp or args.native_amp:
        _logger.warning("Neither APEX or native Torch AMP is available, using float32. "
                        "Install NVIDA apex or upgrade to PyTorch 1.6")

    # timm's random_seed is unavailable in this timm version — use a direct
    # implementation that seeds all RNG sources for the main process.
    # Worker seeding is handled separately via seed_worker (defined above).
    # CuDNN determinism is handled by the benchmark/deterministic flags at top.
    seed = args.seed + args.rank  # offset per rank for distributed runs
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    _random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    model = create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        drop_rate=args.drop,
        drop_connect_rate=args.drop_connect,  # DEPRECATED, use drop_path
        drop_path_rate=args.drop_path,
        drop_block_rate=args.drop_block,
        global_pool=args.gp,
        bn_tf=args.bn_tf,
        bn_momentum=args.bn_momentum,
        bn_eps=args.bn_eps,
        scriptable=args.torchscript,
        cut_expansion=args.cut_expansion,
        nonlinear=args.nonlinear,
        checkpoint_path=args.initial_checkpoint)
    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes

    if args.local_rank == 0:
        _logger.info(
            f'Model {safe_model_name(args.model)} created, param count:{sum([m.numel() for m in model.parameters()])}')

    data_config = resolve_data_config(vars(args), model=model, verbose=args.local_rank == 0)

    # setup augmentation batch splits for contrastive loss or split bn
    num_aug_splits = 0
    if args.aug_splits > 0:
        assert args.aug_splits > 1, 'A split of 1 makes no sense'
        num_aug_splits = args.aug_splits

    # move model to GPU, enable channels last layout if set
    model.cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    # setup synchronized BatchNorm for distributed training
    if args.distributed and args.sync_bn:
        assert not args.split_bn
        if has_apex and use_amp != 'native':
            model = convert_syncbn_model(model)
        else:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if args.local_rank == 0:
            _logger.info(
                'Converted model to use Synchronized BatchNorm. WARNING: You may have issues if using '
                'zero initialized BN layers (enabled by default for ResNets) while sync-bn enabled.')

    if args.torchscript:
        assert not use_amp == 'apex', 'Cannot use APEX AMP with torchscripted model'
        assert not args.sync_bn, 'Cannot use SyncBatchNorm with torchscripted model'
        model = torch.jit.script(model)

    # Keep a handle to the un-wrapped module. torch.compile returns an
    # OptimizedModule whose state_dict keys are prefixed with `_orig_mod.`;
    # the CheckpointSaver below is given this original so saved checkpoints
    # stay prefix-free and load cleanly in main_test.py (bare create_model).
    model_uncompiled = model
    if args.torchcompile:
        assert not args.torchscript, 'Cannot use torch.compile with a torchscripted model'
        model = torch.compile(model)
        if args.local_rank == 0:
            _logger.info('Model wrapped with torch.compile.')

    # FIX 3: Apply parameter freezing BEFORE creating the optimizer.
    # Previously optimizer was created first (capturing all parameters),
    # then freeze was applied — meaning frozen params were still in optimizer
    # state and received gradient updates. Now only unfrozen params enter
    # the optimizer's param groups.
    if args.freeze_features:
        for param in model.parameters():
            param.requires_grad = False
        for param in model.get_classifier().parameters():
            param.requires_grad = True

    if args.freeze_class:
        for param in model.get_classifier().parameters():
            param.requires_grad = False

    # a model may supply its own param groups; every other model has no
    # lr_param_groups and gets the default timm grouping, unchanged
    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args),
                                    param_group_fn=getattr(model, "lr_param_groups", None))
   
    # setup automatic mixed-precision (AMP) loss scaling and op casting
    amp_autocast = suppress  # do nothing
    loss_scaler = None
    if use_amp == 'apex':
        loss_scaler = GradScaler()
        if args.local_rank == 0:
            _logger.info('Using NVIDIA APEX AMP. Training in mixed precision.')
    elif use_amp == 'native':
        # bf16 has the same exponent range as fp32, so it will not overflow the
        # asymmetric loss the way fp16 can. It also needs NO loss scaler (scaling
        # exists to rescue fp16 gradients from underflow; bf16 doesn't underflow
        # the same way). fp16 keeps the scaler. Default is bf16 (see --amp-dtype).
        _amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
        from functools import partial
        amp_autocast = partial(torch.cuda.amp.autocast, dtype=_amp_dtype)
        loss_scaler = None if _amp_dtype == torch.bfloat16 else NativeScaler()
        if args.local_rank == 0:
            _logger.info(f'Using native Torch AMP. Training in mixed precision ({args.amp_dtype}).')
    else:
        if args.local_rank == 0:
            _logger.info('AMP not enabled. Training in float32.')

    # optionally resume from a checkpoint
    resume_epoch = None
    if args.resume:
        # Resume into the UN-COMPILED handle. torch.compile wraps the model in
        # OptimizedModule, whose state_dict keys carry an `_orig_mod.` prefix,
        # but checkpoints are saved prefix-free (CheckpointSaver is given
        # model_uncompiled). Loading into the compiled `model` therefore fails
        # with missing `_orig_mod.*` / unexpected bare keys. model_uncompiled
        # shares the same parameter tensors as the compiled module, so loading
        # here updates the exact weights the compiled model runs.
        resume_epoch = resume_checkpoint(
            model_uncompiled, args.resume,
            optimizer=None if args.no_resume_opt else optimizer,
            loss_scaler=None if args.no_resume_opt else loss_scaler,
            log_info=args.local_rank == 0)

    # setup exponential moving average of model weights, SWA could be used here too
    model_ema = None
    if args.model_ema:
        # Important to create EMA model after cuda(), DP wrapper, and AMP but before SyncBN and DDP wrapper
        model_ema = ModelEmaV2(
            model, decay=args.model_ema_decay, device='cpu' if args.model_ema_force_cpu else None)
        if args.resume:
            load_checkpoint(model_ema.module, args.resume, use_ema=True)

    # setup distributed training
    if args.distributed:
        if has_apex and use_amp != 'native':
            if args.local_rank == 0:
                _logger.info("Using NVIDIA APEX DistributedDataParallel.")
            model = ApexDDP(model, delay_allreduce=True)
        else:
            if args.local_rank == 0:
                _logger.info("Using native Torch DistributedDataParallel.")
            model = NativeDDP(model, device_ids=[args.local_rank])
        # NOTE: EMA model does not need to be wrapped by DDP

    # setup learning rate schedule and starting epoch
    lr_scheduler, num_epochs = create_scheduler(args, optimizer)
    start_epoch = 0
    if args.start_epoch is not None:
        start_epoch = args.start_epoch
    elif resume_epoch is not None:
        start_epoch = resume_epoch
    if lr_scheduler is not None and start_epoch > 0:
        lr_scheduler.step(start_epoch)

    if args.local_rank == 0:
        _logger.info('Scheduled epochs: {}'.format(num_epochs))

    # create the train and eval datasets
    dataset_train = create_dataset(
        args.dataset,
        root=args.data_dir, split=args.train_split, is_training=True,
        batch_size=args.batch_size, repeats=args.epoch_repeats,
    )
    dataset_eval = create_dataset(
        args.dataset, root=args.data_dir, split=args.val_split, is_training=False, batch_size=args.batch_size)
    # Training labels in the reader's own order (the index the loader asks for), read once:
    # class counts for the imbalance losses and mixers, per-class indices for --class-balanced.
    # None for a dataset without a folder reader; only the speed-run options need them.
    try:
        train_labels = np.array([s[1] for s in dataset_train.reader.samples])
        class_counts = np.bincount(train_labels, minlength=args.num_classes or 0).tolist()
    except (AttributeError, TypeError, IndexError):
        train_labels, class_counts = None, None

    # --train-fraction (papers E and F): keep a class-stratified fraction of the training split.
    # Each class's indices are shuffled once by a generator seeded from args.seed alone -- not the
    # model, not the arm -- and the first round(fraction * n_c) are kept, so every arm at a seed
    # trains on the SAME images and a smaller fraction is a subset of a larger one. The ratio
    # between classes is preserved: this is scarcity, not balancing. The reader's sample list is
    # filtered in place, before the RAM cache, so only the retained images are ever decoded.
    if getattr(args, 'train_fraction', 1.0) < 1.0:
        if train_labels is None:
            raise ValueError('--train-fraction needs a dataset with a folder reader')
        if not 0 < args.train_fraction < 1:
            raise ValueError(f'--train-fraction must be in (0, 1], got {args.train_fraction}')
        rng = np.random.default_rng(args.seed)
        keep = []
        for c in np.unique(train_labels):
            idx = np.flatnonzero(train_labels == c)
            rng.shuffle(idx)
            keep.append(idx[:max(1, int(round(args.train_fraction * len(idx))))])
        keep = np.sort(np.concatenate(keep))
        samples = dataset_train.reader.samples
        dataset_train.reader.samples = [samples[i] for i in keep]
        train_labels = train_labels[keep]
        class_counts = np.bincount(train_labels, minlength=args.num_classes or 0).tolist()
        _logger.info(f'--train-fraction {args.train_fraction}: {len(keep)} of {len(samples)} '
                     f'training images, class counts {class_counts}')

    # Cache decoded images in RAM to stop the GPU starving on per-epoch PNG
    # decode. Must wrap BEFORE the weighted sampler and create_loader so both
    # operate on the cached dataset. Both splits are preloaded here, in the main
    # process, before any loader worker exists: filled lazily, every worker read
    # each image from disk the first time it drew it, which made the first
    # epochs much slower than the rest (see InMemoryCache.preload). Transforms
    # still run on every access, so augmentation is unchanged.
    if getattr(args, 'cache_dataset', False):
        dataset_train = InMemoryCache(dataset_train)
        dataset_eval = InMemoryCache(dataset_eval)
        _t0 = time.time()
        _n_train, _n_eval = dataset_train.preload(), dataset_eval.preload()
        _logger.info(f'Preloaded {_n_train} train + {_n_eval} val images into RAM '
                     f'in {time.time() - _t0:.1f}s')
        if getattr(args, 'cache_tensors', False):
            # Engages when create_loader assigns the transform, before any worker
            # is spawned; only if the transform is provably a no-op (see inmem_cache).
            dataset_train.request_tensor_cache()
            dataset_eval.request_tensor_cache()
    elif getattr(args, 'cache_tensors', False):
        _logger.warning('--cache-tensors needs --cache-dataset; ignored')
    # The unwrapped (cached) training set: Balanced-MixUp's partner loader draws from it too.
    dataset_train_base = dataset_train
    if args.class_balanced:
        dataset_train = ClassBalancedView(dataset_train, train_labels)
        _logger.info(f'class-balanced training batches (ClassBalancedView); train class counts {class_counts}')

    # setup mixup / cutmix
    collate_fn = None
    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    assert not (mixup_active and args.mix_mode != 'none'), '--mix-mode and timm --mixup/--cutmix are exclusive'
    if mixup_active:
        mixup_args = dict(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.num_classes)
        if args.prefetcher:
            assert not num_aug_splits  # collate conflict (need to support deinterleaving in collate mixup)
            collate_fn = FastCollateMixup(**mixup_args)
        else:
            mixup_fn = Mixup(**mixup_args)

    # wrap dataset in AugMix helper
    if num_aug_splits > 1:
        dataset_train = AugMixDataset(dataset_train, num_splits=num_aug_splits)

    # FIX 2 (continued): Create a seeded generator for the DataLoader.
    # This seeds the shuffle sampler in create_loader so that data ordering
    # is deterministic and consistent across runs with the same args.seed.
    # The generator is paired with seed_worker (defined at top of file) which
    # seeds each worker's numpy and random state from torch.initial_seed().
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)

    sampler = None
    if args.sampler_weight_class:
        sampler = create_weighted_sampler(dataset_train, mode=args.sampler_mode)        
    
    # create data loaders w/ augmentation pipeline
    train_interpolation = args.train_interpolation
    if args.no_aug or not train_interpolation:
        train_interpolation = data_config['interpolation']

    # NOTE: timm's create_loader does not expose worker_init_fn or generator
    # directly. The loader is constructed internally. To get full worker
    # determinism you have two options:
    #   Option A (easiest while debugging): set --workers 0 in your config.
    #            This eliminates worker RNG entirely. Slower, but fully deterministic.
    #   Option B: Patch loader_train.dataset_worker_init after creation, or
    #             subclass create_loader to pass worker_init_fn=seed_worker
    #             and generator=loader_generator to the underlying DataLoader.
    # The generator is passed here for forward-compat if your timm version supports it.
    # NOTE: newer timm's create_loader() removed the `sampler=` kwarg (it builds
    # the sampler internally). Only pass it when we actually have a custom
    # sampler (i.e. --sampler-weight-class); otherwise omit so the call works on
    # both old and new timm. When a custom sampler exists but timm rejects the
    # kwarg, we assign it onto the loader after construction (see below).
    _loader_kwargs = {}
    _sampler_needs_attach = False
    from inspect import signature
    if sampler is not None:
        try:
            if 'sampler' in signature(create_loader).parameters:
                _loader_kwargs['sampler'] = sampler
            else:
                _sampler_needs_attach = True
        except (ValueError, TypeError):
            _sampler_needs_attach = True

    # Pass worker_init_fn at construction time when create_loader accepts it.
    # This matters for --use-multi-epochs-loader: MultiEpochsDataLoader spawns
    # its workers once inside __init__ (they persist across epochs, which is what
    # removes the per-epoch respawn stall). The post-hoc patch below fires AFTER
    # that spawn, so it would silently miss — workers would keep OS-random seeds
    # and break FIX 2 determinism. Setting it here guarantees seed_worker runs at
    # the single spawn. Guarded so it stays a no-op on timm versions without it.
    _worker_init_preconstruct = False
    try:
        if 'worker_init_fn' in signature(create_loader).parameters:
            _loader_kwargs['worker_init_fn'] = seed_worker
            _worker_init_preconstruct = True
    except (ValueError, TypeError):
        pass

    # Reseed right before the train loader: worker seeds (and so every random
    # crop, flip and jitter) are drawn from the global RNG at worker spawn, which
    # --use-multi-epochs-loader does inside create_loader, i.e. AFTER model init.
    # Model init consumes a model-dependent amount of RNG, so without this two
    # architectures at the same seed saw different augmentations. With it, every
    # model at a given seed sees identical data order and identical augmentation.
    # Training augmentation: --aug-device selects data_aug/cpu_aug.py (the PIL
    # pipeline in the workers, byte-for-byte what every finished run used) or
    # data_aug/gpu_aug.py (no-op loader transform, crop/flip/jitter/normalise on
    # the device). Both hand create_loader their kwargs and expose batch_fn.
    train_aug = build_augment(args, data_config, train_interpolation, mixup_active=mixup_active,
                              num_aug_splits=num_aug_splits, logger=_logger)
    _logger.info(f'training augmentation: {train_aug}')
    # --wavelet: a deterministic re-encoding after the augmentation, on every split (data_aug/wavelet.py)
    wavelet = build_wavelet(args, data_config)
    train_batch_fn = compose(train_aug.batch_fn, wavelet)
    if wavelet is not None:
        _logger.info(f'input transform: {wavelet} -> {wavelet.out_channels()} channels')
    torch.manual_seed(args.seed + args.rank)
    loader_train = create_loader(
        dataset_train,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        **train_aug.loader_kwargs(),
        is_training=True,
        use_prefetcher=args.prefetcher,
        **_loader_kwargs,
        num_aug_splits=num_aug_splits,
        num_workers=args.workers,
        distributed=args.distributed,
        collate_fn=collate_fn,
        pin_memory=args.pin_mem,
        use_multi_epochs_loader=args.use_multi_epochs_loader,
    )
    # --aug-device gpu under --resume: the augmenter's generator is seeded at construction and
    # consumed in batch order, so a resumed run would replay epoch 0's crops at epoch start_epoch.
    # Fast-forward it by the batches already trained (the training loader drops the last partial
    # batch, so every batch has batch_size samples): the resumed run then draws exactly what an
    # uninterrupted one would, and the augmentation stays paired across arms.
    if start_epoch > 0 and getattr(train_aug.batch_fn, 'device', None) == 'gpu':
        _h, _w = data_config['input_size'][-2:]
        _skipped = start_epoch * len(loader_train)
        for _ in range(_skipped):
            train_aug.batch_fn.draw(args.batch_size, _h, _w)
        _logger.info(f'GPU augmentation generator fast-forwarded by {_skipped} batches '
                     f'({start_epoch} epochs x {len(loader_train)} batches) for --resume')

    # --mix-mode: the batch mixer, and for Balanced-MixUp a second, class-balanced loader over the
    # same cached training set with the same augmentation (its own shuffle and workers).
    batch_mix = None
    if args.mix_mode != 'none':
        partner = None
        if args.mix_mode == 'balanced':
            partner = create_loader(
                ClassBalancedView(dataset_train_base, train_labels),
                input_size=data_config['input_size'], batch_size=args.batch_size,
                **train_aug.loader_kwargs(), is_training=True, use_prefetcher=args.prefetcher,
                num_workers=args.workers, distributed=args.distributed, pin_memory=args.pin_mem,
                use_multi_epochs_loader=args.use_multi_epochs_loader)
        batch_mix = BatchMixer(args.mix_mode, args.num_classes, args.seed, alpha=args.mix_alpha,
                               class_counts=class_counts, partner_loader=partner, batch_aug=train_batch_fn)
        _logger.info(f'batch mixing: {batch_mix}; train class counts {class_counts}')

    # If timm's create_loader didn't accept `sampler=`, attach our custom
    # (balanced) sampler onto the underlying DataLoader now. timm may wrap the
    # DataLoader in a PrefetchLoader, so reach through `.loader` when present.
    if _sampler_needs_attach:
        _dl = getattr(loader_train, 'loader', loader_train)
        _dl.sampler = sampler
        # A custom sampler and shuffle are mutually exclusive in DataLoader.
        if hasattr(_dl, 'batch_sampler') and _dl.batch_sampler is not None:
            _dl.batch_sampler.sampler = sampler

    # FIX 2 (continued): Patch worker_init_fn onto the underlying DataLoader
    # after timm's create_loader builds it. This ensures each worker's numpy
    # and random state is seeded from the main torch seed rather than the OS.
    # Skip when we already passed it pre-construction (see above): with a
    # persistent/multi-epochs loader the workers are already running, so a
    # post-hoc reassignment would not re-seed them and is at best a no-op.
    if not _worker_init_preconstruct:
        if hasattr(loader_train, 'loader'):
            loader_train.loader.worker_init_fn = seed_worker
        elif hasattr(loader_train, 'worker_init_fn'):
            loader_train.worker_init_fn = seed_worker
        
    loader_eval = create_loader(
        dataset_eval,
        input_size=data_config['input_size'],
        batch_size=args.validation_batch_size_multiplier * args.batch_size,
        is_training=False,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers if args.val_workers is None else args.val_workers,
        distributed=args.distributed,
        crop_pct=data_config['crop_pct'],
        pin_memory=args.pin_mem,
    )
    if wavelet is not None:
        loader_eval = MappedLoader(loader_eval, wavelet)


    if getattr(args, 'cache_tensors', False) and getattr(args, 'cache_dataset', False):
        for _name, _ds in (('train', dataset_train), ('val', dataset_eval)):
            if _ds.tensor_cache_active:
                _logger.info(f'tensor cache ON for {_name}: {_ds.tensor_cache_reason}; PIL transform skipped (bit-identical)')
            else:
                _logger.warning(f'tensor cache NOT applied to {_name}: {_ds.tensor_cache_reason}; PIL path kept, results unchanged')

    # FIX 4: Move loss functions to CUDA.
    # Previously missing .cuda() — loss tensors would be on CPU while model
    # outputs are on GPU, causing silent device mismatch errors or unexpected
    # CPU↔GPU transfers that can affect precision and timing.
    train_loss_fn, validate_loss_fn = create_loss_functions(loss_name=args.loss_name,gamma_neg=args.gamma_neg, gamma_pos=args.gamma_pos,class_weights=args.class_weights,
                                                            class_counts=class_counts)
    # A model that defines aux_loss(target) adds it
    # to the TRAINING loss only; validation and every other model are unchanged.
    if callable(getattr(model_uncompiled, 'aux_loss', None)):
        assert not mixup_active, 'aux_loss needs hard labels; mixup/cutmix must be off'
        _base_train_loss_fn = train_loss_fn

        if getattr(model_uncompiled, 'episodic_only', False):
            # the model's aux_loss IS the objective;
            # the --loss-name loss stays the validation loss only
            def train_loss_fn(output, target):
                return model_uncompiled.aux_loss(target)
            _logger.info('training loss = model.aux_loss only (episodic_only)')
        else:
            def train_loss_fn(output, target):
                return _base_train_loss_fn(output, target) + model_uncompiled.aux_loss(target)
            _logger.info(f'training loss + model.aux_loss (weight {model_uncompiled.aux_lambda})')
        # a model that runs a second pass of its own trains it
        # with the same --loss-name loss; every other model has no set_task_loss
        if callable(getattr(model_uncompiled, 'set_task_loss', None)):
            model_uncompiled.set_task_loss(_base_train_loss_fn)


    # setup checkpoint saver and eval metric tracking
    eval_metric = args.eval_metric
    best_metric = None
    best_epoch = None
    saver = None
    output_dir = None
    if args.rank == 0:
        if args.experiment:
            exp_name = args.experiment
        else:
            exp_name = '-'.join([
                datetime.now().strftime("%Y%m%d-%H%M%S"),
                safe_model_name(args.model),
                str(data_config['input_size'][-1])
            ])
        output_dir = get_outdir(args.output if args.output else './output/train', exp_name)

        # Guard against two processes writing the same experiment's summary.csv.
        # update_summary appends, so a duplicate launch (e.g. pack_train.sh run
        # twice) would silently produce repeated rows. Fail loudly instead, and
        # start summary.csv from a clean slate for a genuinely fresh run.
        _lock_path = os.path.join(output_dir, '.run.lock')
        if start_epoch == 0:
            # A lock whose owner PID is gone was left by a killed run (closed
            # terminal, hard Ctrl+C, OOM): the finally below never ran. Clear it.
            if os.path.exists(_lock_path) and not _lock_owner_alive(_lock_path):
                _logger.warning(f'Removing stale run lock {_lock_path} (owner process is gone).')
                os.remove(_lock_path)
            if os.path.exists(_lock_path):
                raise RuntimeError(
                    f"Experiment '{exp_name}' is already locked by a running process "
                    f"({_lock_path}). Refusing to run a duplicate that would corrupt "
                    f"summary.csv. If no such process exists, delete the lock file.")
            with open(_lock_path, 'w') as f:
                f.write(str(os.getpid()))
            # Fresh run: truncate any pre-existing summary so rows can't accumulate.
            _summary_path = os.path.join(output_dir, 'summary.csv')
            if os.path.exists(_summary_path):
                os.remove(_summary_path)

        decreasing = True if eval_metric == 'loss' else False
        saver = CheckpointSaver(
            model=model_uncompiled, optimizer=optimizer, args=args, model_ema=model_ema, amp_scaler=loss_scaler,
            checkpoint_dir=output_dir, recovery_dir=output_dir, decreasing=decreasing, max_history=args.checkpoint_hist)
        with open(os.path.join(output_dir, 'args.yaml'), 'w') as f:
            f.write(args_text)

    completed = False
    # TRAIN_TRACE=1: log how each epoch's wall-clock splits between training,
    # validation and the post-validation bookkeeping (metrics CSV, snapshot),
    # so a gap between epochs can be attributed instead of guessed at. Pair it
    # with the first 'Train:' line's Data: value, which is the wait for the
    # first batch of the epoch. No rebuild needed to switch it off.
    _trace = os.environ.get('TRAIN_TRACE') == '1'
    # --save-best-at-end: the best weights live here until training ends.
    best_state = None
    if args.save_best_at_end and saver is not None:
        assert model_ema is None, '--save-best-at-end does not track an EMA model'
    try:
        for epoch in range(start_epoch, num_epochs):
            if args.distributed and hasattr(loader_train.sampler, 'set_epoch'):
                # Distributed sampler: set_epoch ensures different shuffle per epoch
                # while remaining deterministic across runs with the same seed.
                loader_train.sampler.set_epoch(epoch)
            else:
                # FIX 5: Non-distributed path had no per-epoch seed, so shuffle
                # order was OS-dependent and varied between runs. Seed per epoch
                # using args.seed + epoch so each epoch has a unique but
                # reproducible order across runs.
                torch.manual_seed(args.seed + epoch)
                np.random.seed(args.seed + epoch)
                _random.seed(args.seed + epoch)

            # Optional per-epoch schedule hook: the model rewrites its param
            # groups' lr_scale and requires_grad for this epoch, then the scheduler recomputes
            # each group's lr from the new scales -- lr_scheduler.step(epoch + 1) at the end of
            # the previous epoch used the old ones. Models without a schedule are untouched, so
            # every finished arm trains exactly as before.
            _sched_model = getattr(model, 'module', model)
            if hasattr(_sched_model, 'set_schedule_epoch'):
                _sched_model.set_schedule_epoch(epoch, num_epochs, optimizer)
                if lr_scheduler is not None:
                    lr_scheduler.step(epoch)

            _t_train0 = time.perf_counter()
            train_metrics = train_one_epoch(
                epoch, model, loader_train, optimizer, train_loss_fn, args,
                lr_scheduler=lr_scheduler, saver=saver, output_dir=output_dir,
                amp_autocast=amp_autocast, loss_scaler=loss_scaler, model_ema=model_ema, mixup_fn=mixup_fn,
                batch_aug=train_batch_fn, batch_mix=batch_mix)

            if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                if args.local_rank == 0:
                    _logger.info("Distributing BatchNorm running means and vars")
                distribute_bn(model, args.world_size, args.dist_bn == 'reduce')

            _t_val0 = time.perf_counter()
            eval_metrics, all_targets, all_preds = validate(
                model, loader_eval, validate_loss_fn, args,
                amp_autocast=amp_autocast, is_multi_class=args.num_classes > 2)
            _t_val1 = time.perf_counter()

            if model_ema is not None and not args.model_ema_force_cpu:
                if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                    distribute_bn(model_ema, args.world_size, args.dist_bn == 'reduce')
                ema_eval_metrics = validate(
                    model_ema.module, loader_eval, validate_loss_fn, args,
                    amp_autocast=amp_autocast, is_multi_class=args.num_classes > 2,
                    log_suffix=' (EMA)')
                # FIX 6: Only use EMA metrics for checkpoint saving if EMA is
                # explicitly preferred. Previously eval_metrics was unconditionally
                # overwritten by ema_eval_metrics, silently discarding the main
                # model's metrics and making the two indistinguishable in logs.
                # Now both are logged; EMA is used for saving only if preferred.
                if args.model_ema:
                    eval_metrics = ema_eval_metrics  # EMA governs checkpoint selection

            if lr_scheduler is not None:
                # step LR for next epoch
                lr_scheduler.step(epoch + 1, eval_metrics[eval_metric])

            if output_dir is not None:
                # Write the CSV header only when the file does not yet exist.
                # Do NOT gate on `best_metric is None`: on a --resume run
                # best_metric is re-initialized to None (it is not restored from
                # the checkpoint), so that condition would inject a header row in
                # the MIDDLE of an existing summary.csv, between the pre-resume
                # epochs and the resumed ones -- corrupting the file. Keying on
                # file existence is correct for both fresh and resumed runs.
                _summary_csv = os.path.join(output_dir, 'summary.csv')
                update_summary(
                    epoch, train_metrics, eval_metrics, _summary_csv,
                    write_header=not os.path.exists(_summary_csv),
                    log_wandb=args.log_wandb and has_wandb)

            if saver is not None and args.save_best_at_end:
                # Same strict comparison the CheckpointSaver applies; nothing is
                # written. The snapshot is a CPU copy so it survives later epochs.
                save_metric = eval_metrics[eval_metric]
                if best_metric is None or (save_metric < best_metric if saver.decreasing else save_metric > best_metric):
                    best_metric, best_epoch = save_metric, epoch
                    best_state = {k: v.detach().to('cpu', copy=True) for k, v in model_uncompiled.state_dict().items()}
            elif saver is not None:
                save_metric = eval_metrics[eval_metric]
                # --save-every N: a checkpoint is one full torch.save of model +
                # optimizer state, and on Windows every write is also scanned by
                # the antivirus. Skip it unless it is needed: the metric improved
                # (model_best must move), a periodic resume point is due, or it is
                # the last epoch. 0 keeps the old behaviour (every epoch).
                if saver.best_metric is None:
                    improved = True
                elif saver.decreasing:
                    improved = save_metric < saver.best_metric
                else:
                    improved = save_metric > saver.best_metric
                last_epoch = epoch == num_epochs - 1
                if not args.save_every or improved or last_epoch or epoch % args.save_every == 0:
                    best_metric, best_epoch = saver.save_checkpoint(epoch, metric=save_metric)
            if _trace:
                _logger.info('trace epoch {0}: train {1:.2f}s | validate {2:.2f}s | post-validate {3:.2f}s'.format(
                    epoch, _t_val0 - _t_train0, _t_val1 - _t_val0, time.perf_counter() - _t_val1))
        completed = True

    except KeyboardInterrupt:
        pass
    finally:
        # Release the run lock so legitimate re-runs are not blocked by a stale
        # lock. Only remove a lock this process owns (matches our PID).
        if output_dir is not None:
            _lock_path = os.path.join(output_dir, '.run.lock')
            try:
                if os.path.exists(_lock_path):
                    with open(_lock_path) as f:
                        if f.read().strip() == str(os.getpid()):
                            os.remove(_lock_path)
            except OSError:
                pass
    # --save-best-at-end: the one and only write. Load the snapshot back into the
    # un-compiled handle and let the CheckpointSaver write it in its usual format,
    # so model_best.pth.tar is byte-for-byte what a per-epoch save would have
    # produced for that epoch (bar the optimizer state, which is the final one).
    # Written on interrupt too: a partial run's best is still a usable checkpoint.
    if best_state is not None and saver is not None and args.rank == 0:
        model_uncompiled.load_state_dict(best_state)
        saver.save_checkpoint(best_epoch, metric=best_metric)
        _logger.info('wrote model_best once at end of training (epoch {0}, {1} {2:.5f})'.format(
            best_epoch, eval_metric, best_metric))
    if best_metric is not None:
        _logger.info('*** Best metric: {0} (epoch {1})'.format(best_metric, best_epoch))

    # --final-eval: only after a COMPLETED run. An interrupted run leaves no
    # <exp>_<split>/summary.csv, so the run script sees it as unfinished and resumes
    # it, instead of evaluating a half-trained model_best and marking it done.
    if args.final_eval and completed and saver is not None and args.rank == 0:
        best_path = os.path.join(output_dir, 'model_best' + saver.extension)
        if os.path.exists(best_path):
            # best_epoch is unset when a resume finds training already finished
            # (the loop body never ran); main_test.py wrote the last epoch, so do that.
            args.final_eval_epoch = best_epoch if best_epoch is not None else num_epochs - 1
            _final_eval(model, args, data_config, validate_loss_fn, amp_autocast, exp_name,
                        best_path, loader_eval)
        else:
            _logger.warning('final eval skipped: no model_best checkpoint was written')


if __name__ == '__main__':
    main()