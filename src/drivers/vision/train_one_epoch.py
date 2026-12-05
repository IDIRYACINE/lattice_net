
import time
from contextlib import suppress
from timm.utils import *
import torch
from timm.models import  model_parameters
import torchvision.utils
from collections import OrderedDict
import os
import logging

from utility.nan_checks import where_is_the_nans

_logger = logging.getLogger('train')

def train_one_epoch(
        epoch, model, loader, optimizer, loss_fn, args,
        lr_scheduler=None, saver=None, output_dir=None, amp_autocast=suppress,
        loss_scaler=None, model_ema=None, mixup_fn=None, batch_aug=None, batch_mix=None):
    if args.mixup_off_epoch and epoch >= args.mixup_off_epoch:
        if args.prefetcher and loader.mixup_enabled:
            loader.mixup_enabled = False
        elif mixup_fn is not None:
            mixup_fn.mixup_enabled = False

    second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    losses_m = AverageMeter()

    #used to avoid weird erros when capturing elapsed time
    epsilon = 1e-8

    # No torch.autograd.set_detect_anomaly here. It wrapped every epoch and is a
    # debugging mode: it records a Python stack trace for every forward op and
    # checks every backward output, which made each step several times slower
    # (~100 ms per batch of 32 for a truncated MobileNetV2 on an RTX 4060 Ti,
    # with the loader idle). It never changes a computed value, so removing it
    # does not change results. The one protection it gave -- stopping on a NaN
    # -- is kept below at no per-step cost.
    #
    # The loss is accumulated ON THE GPU and read back only when a line is
    # logged (loss.item() on every step made the CPU wait for the forward pass
    # before it could even queue the backward).
    #
    # Prefetcher memory safety. timm's PrefetchLoader copies the next batch on a
    # side CUDA stream and never calls record_stream() on it, so once the CPU
    # drops its reference to this step's input, the caching allocator may hand
    # that memory to the next prefetch while the GPU is still reading it. An
    # end-of-step torch.cuda.synchronize() hid this (the CPU never ran ahead);
    # removing it without the fix below produced a non-finite loss within two
    # epochs (2026-09-25). The fix: record_stream() on every batch received,
    # which tells the allocator the main stream uses it too, so its memory is
    # not reused until the main stream's queued work on it has finished. The CPU
    # can then queue the next step while the GPU runs this one.
    #
    # STEP_SYNC=1 restores the old per-step synchronize (no rebuild needed).
    step_sync = os.environ.get("STEP_SYNC") == "1"
    loss_sum = torch.zeros((), device='cuda')
    loss_n = 0
    nonfinite = torch.zeros((), dtype=torch.int32, device='cuda')

    model.train()

    end = time.time()
    last_idx = len(loader) - 1
    num_updates = epoch * len(loader)
    for batch_idx, (input, target) in enumerate(loader):
        last_batch = batch_idx == last_idx
        data_time_m.update(time.time() - end)
        if not args.prefetcher:
            input, target = input.cuda(non_blocking=True), target.cuda(non_blocking=True)
            if mixup_fn is not None:
                input, target = mixup_fn(input, target)
        if input.is_cuda:
            # See "Prefetcher memory safety" above.
            input.record_stream(torch.cuda.current_stream())
            target.record_stream(torch.cuda.current_stream())
        if batch_aug is not None:
            # --aug-device gpu: the batch arrives as float in [0, 1]; crop, flip,
            # jitter and normalise here (see data_aug/gpu_aug.py).
            input = batch_aug(input)
        if batch_mix is not None:
            # --mix-mode: mixed images, soft targets (data_aug/imbalance_mix.py)
            input, target = batch_mix(input, target)
        if args.channels_last:
            input = input.contiguous(memory_format=torch.channels_last)

        if args.amp:
            autocast_context = torch.amp.autocast(device_type='cuda')
        else:
            autocast_context = suppress()

        with autocast_context:
            output = model(input)
            loss = loss_fn(output, target)

            if not args.distributed:
                loss_sum += loss.detach() * input.size(0)
                loss_n += input.size(0)
                nonfinite += (~torch.isfinite(loss.detach())).int()

                optimizer.zero_grad()
            if loss_scaler is not None:
                loss_scaler(
                        loss, optimizer,
                        clip_grad=args.clip_grad, clip_mode=args.clip_mode,
                        parameters=model_parameters(model, exclude_head='agc' in args.clip_mode),
                        create_graph=second_order)
                # where_is_the_nans(model)
            else:
                loss.backward(create_graph=second_order)
                # where_is_the_nans(model)
                if args.clip_grad is not None:
                        dispatch_clip_grad(
                            model_parameters(model, exclude_head='agc' in args.clip_mode),
                            value=args.clip_grad, mode=args.clip_mode)
                optimizer.step()        

        if model_ema is not None:
            model_ema.update(model)

        num_updates += 1
        log_now = last_batch or batch_idx % args.log_interval == 0
        if step_sync or log_now:
            # log_now: exact logged time/loss, and a NaN surfaces within at most
            # log_interval steps. step_sync: the old behaviour, on request.
            torch.cuda.synchronize()
        if log_now:
            if nonfinite.item():
                raise RuntimeError(f"non-finite loss at epoch {epoch}, batch {batch_idx}")
            if not args.distributed:
                losses_m.update(loss.item(), input.size(0))
                losses_m.avg = (loss_sum / max(loss_n, 1)).item()
        batch_time_m.update(time.time() - end)
        if log_now:
            lrl = [param_group['lr'] for param_group in optimizer.param_groups]
            lr = sum(lrl) / len(lrl)

            if args.distributed:
                reduced_loss = reduce_tensor(loss.data, args.world_size)
                losses_m.update(reduced_loss.item(), input.size(0))

            if args.local_rank == 0:
                _logger.info(
                    'Train: {} [{:>4d}/{} ({:>3.0f}%)]  '
                    'Loss: {loss.val:>9.6f} ({loss.avg:>6.4f})  '
                    'Time: {batch_time.val:.3f}s, {rate:>7.2f}/s  '
                    '({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s)  '
                    'LR: {lr:.3e}  '
                    'Data: {data_time.val:.3f} ({data_time.avg:.3f})'.format(
                        epoch,
                        batch_idx, len(loader),
                        100. * batch_idx / last_idx,
                        loss=losses_m,
                        batch_time=batch_time_m,
                        rate = input.size(0) * args.world_size / max(batch_time_m.val, epsilon),
                        rate_avg = input.size(0) * args.world_size / max(batch_time_m.avg, epsilon),
                        lr=lr,
                        data_time=data_time_m))

                if args.save_images and output_dir:
                    torchvision.utils.save_image(
                        input,
                        os.path.join(output_dir, 'train-batch-%d.jpg' % batch_idx),
                        padding=0,
                        normalize=True)

        if saver is not None and args.recovery_interval and (
                last_batch or (batch_idx + 1) % args.recovery_interval == 0):
            saver.save_recovery(epoch, batch_idx=batch_idx)

        if lr_scheduler is not None:
            # metric is only read by plateau-style schedulers, which step per
            # epoch; the per-update step of cosine/step ignores it.
            lr_scheduler.step_update(num_updates=num_updates, metric=losses_m.avg)

        end = time.time()
        # end for

    if hasattr(optimizer, 'sync_lookahead'):
        optimizer.sync_lookahead()

    epoch_loss = (loss_sum / max(loss_n, 1)).item() if loss_n else losses_m.avg
    return OrderedDict([('loss', epoch_loss)])
