from collections import OrderedDict
import time
from contextlib import suppress
import torch
from timm.utils import *
import numpy as np 
import logging
from sklearn.metrics import precision_score, recall_score, average_precision_score,f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import label_binarize


_logger = logging.getLogger('train')

def validate(model, loader, loss_fn, args, amp_autocast=suppress, log_suffix='',
             is_multi_class=False, return_probs=False):
    """Evaluate `model` over `loader`.

    Returns `(metrics, all_targets, all_preds)`, or `(metrics, all_targets,
    all_preds, all_probs)` when `return_probs` is True.

    `return_probs` defaults to False so the four existing callers (main.py,
    main_fold.py, train.py and main_test.py's EMA branch) keep working
    unchanged. Only callers that need to sweep a decision threshold after the
    fact should ask for the probabilities: `all_preds` is already argmax'd, so
    a hard-prediction dump cannot answer "what would sensitivity have been at
    a different operating point", which under an asymmetric loss is the only
    question worth asking.
    """
    batch_time_m = AverageMeter()
    losses_m = AverageMeter()
    top1_m = AverageMeter()
    top5_m = AverageMeter()

    model.eval()

    all_preds = []
    all_targets = []
    all_probs = []

    end = time.time()
    last_idx = len(loader) - 1
    with torch.no_grad():
        for batch_idx, (input, target) in enumerate(loader):
            last_batch = batch_idx == last_idx
            if not args.prefetcher:
                input = input.cuda()
                target = target.cuda()
            if args.channels_last:
                input = input.contiguous(memory_format=torch.channels_last)


            if args.amp:
                autocast_context = torch.amp.autocast(device_type='cuda')
            else:
                autocast_context = suppress()

            #with torch.autograd.detect_anomaly():
            with autocast_context:
                output = model(input)
                loss = loss_fn(output, target)
                if isinstance(output, (tuple, list)):
                    output = output[0]

            reduce_factor = args.tta
            if reduce_factor > 1:
                output = output.unfold(0, reduce_factor, reduce_factor).mean(dim=2)
                target = target[0:target.size(0):reduce_factor]

            loss = loss_fn(output, target)
            acc1, acc5 = accuracy(output, target, topk=(1, 5))

            if args.distributed:
                reduced_loss = reduce_tensor(loss.data, args.world_size)
                acc1 = reduce_tensor(acc1, args.world_size)
                acc5 = reduce_tensor(acc5, args.world_size)
            else:
                reduced_loss = loss.data

            torch.cuda.synchronize()

            losses_m.update(reduced_loss.item(), input.size(0))
            top1_m.update(acc1.item(), output.size(0))
            top5_m.update(acc5.item(), output.size(0))

            preds = torch.argmax(output, dim=1)
            # Cast to fp32 before softmax: under bf16 AMP the probabilities
            # otherwise carry bf16 (7-bit mantissa) rounding, and per-row sums
            # drift beyond sklearn's tolerance -> roc_auc_score rejects them
            # ("scores need to be probabilities ... sum up to 1.0").
            probs = torch.softmax(output.float(), dim=1)
            
            all_preds.append(preds.cpu())
            all_targets.append(target.cpu())
            all_probs.append(probs.cpu())


            batch_time_m.update(time.time() - end)
            end = time.time()
            if args.local_rank == 0 and (last_batch or batch_idx % args.log_interval == 0):
                log_name = 'Test' + log_suffix
                _logger.info(
                    '{0}: [{1:>4d}/{2}]  '
                    'Time: {batch_time.val:.3f} ({batch_time.avg:.3f})  '
                    'Loss: {loss.val:>7.4f} ({loss.avg:>6.4f})  '
                    'Acc@1: {top1.val:>7.4f} ({top1.avg:>7.4f})  '
                    'Acc@5: {top5.val:>7.4f} ({top5.avg:>7.4f})'.format(
                        log_name, batch_idx, last_idx, batch_time=batch_time_m,
                        loss=losses_m, top1=top1_m, top5=top5_m))

    all_preds = torch.cat(all_preds).numpy()  # class predictions
    all_targets = torch.cat(all_targets).numpy()  # true labels
    all_probs = torch.cat(all_probs).numpy()

    # Standard metrics
    precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    cm = confusion_matrix(all_targets, all_preds)

#    all_probs: shape (N, C), all_targets: shape (N,)
    if is_multi_class:
        auc_roc = roc_auc_score(all_targets, all_probs, multi_class='ovr')
        auc_pr = average_precision_score(all_targets, all_probs, average='macro')
    else:
        # all_probs: shape (N, 2), take only the probability of the positive class
        all_probs_pos = all_probs[:, 1]
        auc_roc = roc_auc_score(all_targets, all_probs_pos)
        auc_pr = average_precision_score(all_targets, all_probs_pos)

    # Specificity & Sensitivity
    def compute_specificity_sensitivity(cm):
        specificity_list = []
        sensitivity_list = []
        num_classes = cm.shape[0]
        for i in range(num_classes):
            TP = cm[i, i]
            FN = cm[i, :].sum() - TP
            FP = cm[:, i].sum() - TP
            TN = cm.sum() - (TP + FP + FN)
            sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
            sensitivity_list.append(sensitivity)
            specificity_list.append(specificity)
        return sum(specificity_list) / num_classes, sum(sensitivity_list) / num_classes

    specificity, sensitivity = compute_specificity_sensitivity(cm)


    metrics = OrderedDict([
        ('loss', losses_m.avg),
        ('top1', top1_m.avg),
        ('specificity', specificity),
        ('sensitivity', sensitivity),
        ('auc_roc', auc_roc),
        ('f1_score', f1),
        ('auc_pr', auc_pr),
        ('precision', precision),
        ('recall', recall),
    ])

    if return_probs:
        return metrics, all_targets, all_preds, all_probs
    return metrics, all_targets, all_preds
